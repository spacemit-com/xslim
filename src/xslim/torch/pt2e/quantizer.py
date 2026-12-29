"""XSlim static signed W8A8, W4A8 and W4A4 policies for TorchAO PT2E."""

import ast
from collections.abc import Iterable
from operator import attrgetter
from typing import Optional

import torch
from torch.fx import GraphModule, Node
from torchao.quantization.pt2e.fake_quantize import FusedMovingAvgObsFakeQuantize
from torchao.quantization.pt2e.observer import (
    ObserverBase,
    HistogramObserver,
    MovingAveragePerChannelMinMaxObserver,
    PerChannelMinMaxObserver,
)
from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, QuantizationSpec, Quantizer

_ANNOTATION = "quantization_annotation"
_PTQ_FOR_QAT = "xslim_ptq_for_qat"
_WEIGHT_RANK = {torch.ops.aten.conv2d.default: 4, torch.ops.aten.conv2d.padding: 4, torch.ops.aten.linear.default: 2}


def _specs(is_qat, weight_bits, activation_bits):
    # PT2E stores codes in int8 even when the logical range is four bits.
    a_bound = 1 << (activation_bits - 1)
    w_bound = 1 << (weight_bits - 1)
    activation = FusedMovingAvgObsFakeQuantize if is_qat else HistogramObserver
    weight = (
        FusedMovingAvgObsFakeQuantize.with_args(observer=MovingAveragePerChannelMinMaxObserver, eps=2**-12)
        if is_qat
        else PerChannelMinMaxObserver.with_args(eps=2**-12)
    )
    return (
        QuantizationSpec(
            dtype=torch.int8,
            observer_or_fake_quant_ctr=activation.with_args(eps=2**-12),
            quant_min=-a_bound,
            quant_max=a_bound - 1,
            qscheme=torch.per_tensor_affine,
        ),
        QuantizationSpec(
            dtype=torch.int8,
            observer_or_fake_quant_ctr=weight,
            quant_min=-w_bound,
            quant_max=w_bound - 1,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
        ),
    )


def _wrapped_path(expr):
    # Strict export of a root container can leave getattr(L['fn'], '0')
    # instead of an FQN. Only decode attribute/index access, never evaluate FX metadata.
    if isinstance(expr, ast.Attribute):
        prefix = _wrapped_path(expr.value)
        return prefix if expr.attr == "_modules" else [*prefix, expr.attr]
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Constant):
        if isinstance(expr.value, ast.Name) and expr.value.id == "L" and expr.slice.value == "fn":
            return []
        return [*_wrapped_path(expr.value), str(expr.slice.value)]
    if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "getattr"
            and len(expr.args) == 2 and isinstance(expr.args[1], ast.Constant)):
        return [*_wrapped_path(expr.args[0]), str(expr.args[1].value)]
    raise ValueError("Unrecognized strict export module path")


def _module_path(node: Node) -> str:
    # Tied layers can share a single get_attr. The call site still identifies each layer.
    stack = node.meta.get("nn_module_stack", {})
    if stack:
        path = next(reversed(stack.values()))[0]
        if "L['fn']" in path:
            return ".".join(_wrapped_path(ast.parse(path, mode="eval").body))
        if path:
            return path
    weight = node.args[1]
    if weight.op == "get_attr" and weight.target.endswith(".weight"):
        return weight.target.removesuffix(".weight")
    return ""


def _check_qat_batch_norm(node: Node) -> None:
    # TorchAO 0.13 rewrites Conv-BN with fixed literals during both prepare
    # and convert. Detect incompatible training graphs before that rewrite.
    conv = node.args[0]
    # The training fusion pattern only matches the numeric-padding overload.
    if conv.target == torch.ops.aten.conv2d.padding:
        raise ValueError(
            f"{node.name}: Conv-BN QAT with string padding requires xslim.torch.prepare(..., freeze_bn=True)"
        )
    if conv.target != torch.ops.aten.conv2d.default:
        return
    if len(conv.users) != 1 or any(isinstance(v, Node) and len(v.users) != 1 for v in conv.args[1:3]):
        raise ValueError(f"{node.name}: cannot fold Conv-BN with shared convolution output, weight or bias")
    if node.args[5:8] != (True, 0.1, 1e-5):
        raise ValueError(
            f"{node.name}: TorchAO Conv-BN QAT requires training=True, momentum=0.1, eps=1e-5. "
            "For frozen statistics use xslim.torch.prepare(..., freeze_bn=True)."
        )


def _boundary(node: Node, weight_bits: int):
    # Low-bit grids apply to the inputs of compute nodes. Additional output
    # quantization before a bounded activation can eliminate its entire
    # gradient interval (e.g. a step larger than 6 before ReLU6).
    if weight_bits == 4:
        return None
    # PTQ already folded Conv-BN. In QAT the observer must follow BN so
    # FakeQuant never breaks TorchAO's later Conv-BN folding pattern.
    if len(node.users) != 1:
        return None
    user = next(iter(node.users))
    if node.target == torch.ops.aten.conv2d.default and user.target == torch.ops.aten.batch_norm.default:
        node = user
        if len(node.users) != 1:
            return None
        user = next(iter(node.users))
    # Quantize before these activations to expose a complete input/weight/output
    # QDQ pattern to runtimes. Leave residual/broadcast joins in floating point.
    if user.op == "output" or user.target in {
        torch.ops.aten.relu.default,
        torch.ops.aten.relu_.default,
        torch.ops.aten.hardtanh.default,
        torch.ops.aten.hardtanh_.default,
        torch.ops.aten.silu.default,
        torch.ops.aten.silu_.default,
    }:
        return node
    return None


class XSlimQuantizer(Quantizer):
    """Annotate Conv2d and Linear input edges for W8A8, W4A8 or W4A4.

    Bias, graph boundaries, residual arithmetic and unselected users stay floating
    point. Exclusions use module paths (including descendants) from torch.export.
    With is_qat=True, the default is moving-average QAT. For qparam_init="ptq",
    first calibrate the prepared graph, then call initialize_qat before creating
    the optimizer. Set qparam_update="lsq" to learn scales instead of freezing them.
    Low-bit QAT requires PTQ initialization. The four-bit modes use signed
    [-8, 7] codes in INT8 storage in PyTorch. Use export_onnx for packed ONNX INT4.
    The decisions list describes the last annotated graph before PT2E conversion.
    """

    def __init__(
        self,
        *,
        is_qat: bool = False,
        weight_bits: int = 8,
        activation_bits: int = 8,
        exclude_modules: Iterable[str] = (),
        qparam_init: Optional[str] = None,
        qparam_update: Optional[str] = None,
    ):
        if not isinstance(is_qat, bool):
            raise TypeError("is_qat must be a bool")
        if type(weight_bits) is not int or type(activation_bits) is not int:
            raise TypeError("weight_bits and activation_bits must be integers")
        if (weight_bits, activation_bits) not in ((8, 8), (4, 8), (4, 4)):
            raise ValueError("Supported weight_bits/activation_bits pairs are W8A8, W4A8 and W4A4")
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        self.precision = "int8" if weight_bits == 8 else f"w4a{activation_bits}"
        if isinstance(exclude_modules, str):
            raise TypeError("exclude_modules must be a collection of module paths")
        self.exclude_modules = frozenset(exclude_modules)
        if not all(isinstance(path, str) and path for path in self.exclude_modules):
            raise ValueError("Expected non-empty module paths in exclude_modules")
        if not is_qat and (qparam_init is not None or qparam_update is not None):
            raise ValueError("qparam_init and qparam_update require is_qat=True")
        if is_qat:
            if qparam_init is None:
                qparam_init = "ema"
            if weight_bits == 4 and qparam_init != "ptq":
                raise ValueError("W4 QAT requires qparam_init='ptq' with frozen or lsq scale updates")
            if qparam_update is None:
                qparam_update = "frozen" if qparam_init == "ptq" else "ema"
            if (qparam_init, qparam_update) not in (("ema", "ema"), ("ptq", "frozen"), ("ptq", "lsq")):
                raise ValueError("Expected qparam_init/qparam_update: ema/ema, ptq/frozen or ptq/lsq")
        self.is_qat = is_qat
        self.qparam_init = qparam_init
        self.qparam_update = qparam_update
        self.activation_spec, self.weight_spec = _specs(is_qat and qparam_init == "ema", weight_bits, activation_bits)
        self.decisions = []

    @property
    def _calibration_key(self):
        # Only the update strategy can differ after PTQ calibration.
        return self.exclude_modules, self.weight_bits, self.activation_bits

    def prepare_obs_or_fq_callback(self, model, edge_or_node_to_obs_or_fq):
        # TorchAO 0.13 defaults to 256 bins based on the storage dtype, even
        # for a narrowed range. Histogram counts remain reusable across modes.
        if self.activation_bits == 4:
            for observer in edge_or_node_to_obs_or_fq.values():
                if isinstance(observer, HistogramObserver):
                    observer.dst_nbins = observer.quant_max - observer.quant_min + 1

    def initialize_qat(self, prepared: GraphModule) -> GraphModule:
        """Switch a PTQ-calibrated graph to QAT in place, preserving shared observation sites."""
        from .lsq import ScaleFakeQuantize

        if self.qparam_init != "ptq" or prepared.meta.get(_PTQ_FOR_QAT) != self._calibration_key:
            raise ValueError("Expected a calibrated XSlim graph prepared for qparam_init='ptq'")
        # Populate the entire replacement table before mutating the graph. An
        # uncalibrated or unsupported observer must not leave a half-converted model.
        replacements = {}
        by_observer = {}
        for node in prepared.graph.nodes:
            if node.op != "call_module":
                continue
            observer = prepared.get_submodule(node.target)
            if not isinstance(observer, ObserverBase):
                continue
            if observer not in by_observer:
                spec = self.activation_spec if isinstance(observer, HistogramObserver) else self.weight_spec
                if (observer.quant_min, observer.quant_max) != (spec.quant_min, spec.quant_max):
                    raise ValueError(f"{node.name}: observer range does not match {self.precision}")
                by_observer[observer] = ScaleFakeQuantize(observer, learnable=self.qparam_update == "lsq")
            replacements[node.target] = by_observer[observer]
        if not replacements:
            raise ValueError("Missing PTQ observers")
        for target, replacement in replacements.items():
            prepared.set_submodule(target, replacement)
        del prepared.meta[_PTQ_FOR_QAT]
        return prepared

    def _exclusions(self, path):
        return {p for p in self.exclude_modules if path == p or path.startswith(p + ".")}

    def annotate(self, model: GraphModule) -> GraphModule:
        self.decisions = []
        if self.qparam_init == "ptq" and model.meta.get(_PTQ_FOR_QAT) != self._calibration_key:
            raise ValueError("PTQ-initialized QAT requires xslim.torch.prepare and initialize_qat")
        matched = set()
        selected = []
        for node in model.graph.nodes:
            if _ANNOTATION in node.meta or str(node.target).startswith(("quantized_decomposed.", "aten.fake_quantize")):
                raise ValueError(f"Already annotated or quantized graph at {node.name}")
            if self.is_qat and node.target == torch.ops.aten.batch_norm.default:
                _check_qat_batch_norm(node)
            if node.op != "call_function" or node.target not in _WEIGHT_RANK:
                continue
            path = _module_path(node)
            excluded = self._exclusions(path)
            matched.update(excluded)
            boundary = None if excluded else _boundary(node, self.weight_bits)
            self.decisions.append(
                dict(
                    node=node.name,
                    module=path,
                    op=str(node.target),
                    precision="fp32" if excluded else self.precision,
                    output_observer=boundary.name if boundary else None,
                )
            )
            if not excluded:
                selected.append((node, boundary))
        if self.exclude_modules - matched:
            raise ValueError(f"No Conv2d/Linear matched exclusions {sorted(self.exclude_modules - matched)}")
        if not selected:
            raise ValueError("No eligible Conv2d or Linear for XSlim quantization")

        for node, boundary in selected:
            x, weight = node.args[:2]
            node.meta[_ANNOTATION] = QuantizationAnnotation(
                input_qspec_map={x: self.activation_spec, weight: self.weight_spec}, _annotated=True
            )
            if boundary is not None:
                if boundary is not node:
                    boundary.meta[_ANNOTATION] = QuantizationAnnotation(_annotated=True)
                boundary.meta[_ANNOTATION].output_qspec = self.activation_spec
        return model

    def validate(self, model: GraphModule) -> None:
        for node in model.graph.nodes:
            if node.op != "call_function" or node.target not in _WEIGHT_RANK:
                continue
            path = _module_path(node)
            where = f"{path or '<root>'} ({node.name})"
            annotation = node.meta.get(_ANNOTATION)
            if self._exclusions(path):
                if annotation is not None:
                    raise ValueError(f"{where}: excluded module cannot have a quantization annotation")
                continue
            x, weight = node.args[:2]
            if weight.op != "get_attr":
                raise ValueError(f"{where}: quantization requires a constant weight")
            tensor = attrgetter(weight.target)(model)
            if tensor.dtype != torch.float32 or tensor.dim() != _WEIGHT_RANK[node.target]:
                raise ValueError(f"{where}: expected a rank-{_WEIGHT_RANK[node.target]} FP32 weight")
            if x.meta.get("val") is not None and x.meta["val"].dtype != torch.float32:
                raise ValueError(f"{where}: expected FP32 activation")
            boundary = _boundary(node, self.weight_bits)
            if boundary is not None:
                output = boundary.meta.get(_ANNOTATION)
                if output is None or output.output_qspec != self.activation_spec:
                    raise ValueError(f"{where}: invalid quantized output boundary")
            if (
                annotation is None
                or (boundary is not node and annotation.output_qspec is not None)
                or annotation.input_qspec_map != {x: self.activation_spec, weight: self.weight_spec}
            ):
                raise ValueError(f"{where}: invalid XSlim edge specifications")
