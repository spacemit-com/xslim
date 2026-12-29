"""Guard the TorchAO 0.13 Conv-BN rewrite before it edits the exported graph."""

from collections import Counter
from copy import deepcopy
from operator import attrgetter

import torch
from torchao.quantization.pt2e import FakeQuantizeBase, ObserverBase
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, prepare_qat_pt2e
from torchao.quantization.pt2e.utils import _fuse_conv_bn_, _is_bn_node, _is_conv_or_conv_transpose_node

from .export import _DYNAMIC_SHAPES
from .quantizer import _PTQ_FOR_QAT, XSlimQuantizer


def _validate_folding(graph, frozen):
    # TorchAO folds before calling Quantizer.annotate in PTQ. Folding at a
    # fork or overwriting shared weights would also change the other branch.
    uses = Counter()
    for node in graph.graph.nodes:
        if node.op == "get_attr":
            uses[id(attrgetter(node.target)(graph))] += len(node.users)
    for bn in graph.graph.nodes:
        if not _is_bn_node(bn):
            continue
        conv = bn.args[0]
        if not _is_conv_or_conv_transpose_node(conv):
            continue
        if frozen and bn.target == torch.ops.aten.batch_norm.default and bn.args[5]:
            raise ValueError(f"{bn.name}: folding requires frozen BatchNorm running statistics")
        if len(conv.users) != 1:
            raise ValueError(f"{conv.name}: cannot fold BatchNorm into a convolution with multiple users")
        for arg in conv.args[1:3]:
            if arg is not None and (arg.op != "get_attr" or uses[id(attrgetter(arg.target)(graph))] != 1):
                raise ValueError(f"{conv.name}: folding requires unshared weight and bias parameters")
        if len(conv.args) < 3 or conv.args[2] is None:
            # TorchAO 0.13 registers the fused bias at <weight_target>_bias.
            target = conv.args[1].target + "_bias"
            owner, _, field = target.rpartition(".")
            if hasattr(graph.get_submodule(owner), field):
                raise ValueError(f"{conv.name}: folding would overwrite existing attribute {target}")


def prepare_model(model, example_inputs, quantizer, freeze_bn, dynamic_shapes):
    if not isinstance(quantizer, XSlimQuantizer):
        raise TypeError("Expected xslim.torch.pt2e.XSlimQuantizer")
    if not isinstance(freeze_bn, bool):
        raise TypeError("freeze_bn must be a bool")
    observed = (
        FakeQuantizeBase,
        ObserverBase,
        torch.ao.quantization.FakeQuantizeBase,
        torch.ao.quantization.ObserverBase,
    )
    if any(isinstance(m, observed) for m in model.modules()):
        raise ValueError("Expected an unquantized FP32 module")
    if model.training != quantizer.is_qat:
        raise ValueError("Capture model.eval() for PTQ or model.train() for QAT")
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if any(not m.track_running_stats for m in bns):
        raise ValueError("BatchNorm without running statistics cannot be folded")
    if quantizer.qparam_init == "ptq" and any(m.training for m in bns) and not freeze_bn:
        raise ValueError("PTQ-initialized QAT requires frozen BatchNorm. Use freeze_bn=True.")
    restore = [m for m in bns if freeze_bn and m.training]
    try:
        for m in restore:
            m.eval()
        graph = torch.export.export(model, example_inputs, dynamic_shapes=dynamic_shapes, strict=True).module()
    finally:
        for m in restore:
            m.train()
    _validate_folding(graph, frozen=freeze_bn or not quantizer.is_qat or quantizer.qparam_init == "ptq")
    if dynamic_shapes is not None:
        # TorchAO propagates graph metadata through preparation and conversion.
        graph.meta[_DYNAMIC_SHAPES] = deepcopy(dynamic_shapes)
    if quantizer.qparam_init == "ptq":
        # Prepare just one observer graph. initialize_qat will reuse its exact
        # edge identities and folded weights, without matching ONNX node names.
        graph.meta[_PTQ_FOR_QAT] = quantizer._calibration_key
    if not quantizer.is_qat or quantizer.qparam_init == "ptq":
        return prepare_pt2e(graph, quantizer)
    if freeze_bn:
        # The training fusion in 0.13 substitutes a fixed epsilon. Reuse the
        # PTQ rewrite instead, which takes eps from each captured BatchNorm.
        _fuse_conv_bn_(graph)
    return prepare_qat_pt2e(graph, quantizer)
