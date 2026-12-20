# Copyright (c) 2026 SpacemiT. All rights reserved.
"""PPQ internals for a single, already selected static region."""

import torch

from .optimizer.observer import TorchXSlimObserver
from .ppq_decorator import (
    BaseTensorObserver,
    GraphFormatter,
    OnnxParser,
    ONNXRUNTIMExporter,
    QuantizationOptimizationPass,
    QuantizationOptimizationPipeline,
    QuantizationPolicy,
    QuantizationProperty,
    QuantizationStates,
    QuantizeFusionPass,
    QuantizeSimplifyPass,
    TorchExecutor,
    ppq_observer,
)
from .quantizer import XSlimQuantizer


class _RegionObserver(TorchXSlimObserver):
    """Use the two-pass blockwise observer lifecycle with a bounded XSlim collector."""

    def __init__(self, watch_on, quant_cfg):
        from .calibration_v2 import ActivationCollector

        BaseTensorObserver.__init__(self, watch_on, quant_cfg)
        self.collector = ActivationCollector(quant_cfg.detail["activation"])
        self.second = False

    def observe(self, value):
        self.device = value.device
        self.collector.observe(value.detach().cpu().numpy())

    def render_quantization_config(self):
        if not self.second:
            self.collector.begin_histogram()
            self.second = True
            return
        result = self.collector.select()
        config = self._quant_cfg
        config.detail["selection"] = result
        config.scale = torch.tensor(result["scale"], dtype=torch.float32, device=self.device)
        config.offset = torch.tensor(result["zero_point"], dtype=torch.float32, device=self.device)
        config.state = QuantizationStates.ACTIVATED


ppq_observer.OBSERVER_TABLE["xslim_v2"] = _RegionObserver


class _ApplyProfiles(QuantizationOptimizationPass):
    """Resolve shared-domain requirements once PPQ has linked adjacent port configs."""

    def __init__(self, profiles):
        super().__init__("Region activation profiles")
        self.profiles = profiles

    def optimize(self, graph, **kwargs):
        requested = {}
        for name, op in graph.operations.items():
            activation = self.profiles[name].get("activation", {})
            for config, var in op.config_with_variable:
                if var.is_parameter or config.state == QuantizationStates.FP32:
                    continue
                root = config.dominated_by
                if activation:
                    existing = requested.setdefault(root, {})
                    for key, value in activation.items():
                        if existing.setdefault(key, value) != value:
                            raise ValueError(f"Conflicting activation {key} in shared domain at {var.name}")
        for root, profile in requested.items():
            if profile.get("symmetric"):
                root.policy = QuantizationPolicy(
                    QuantizationProperty.SYMMETRICAL + QuantizationProperty.PER_TENSOR + QuantizationProperty.LINEAR)
            if profile.get("dtype") == "uint8":
                root.quant_min, root.quant_max = 0, 255
            profile.setdefault("calibration", "default" if root.observer_algorithm == "xslim" else root.observer_algorithm)
            root.detail["activation"] = profile
            root.observer_algorithm = "xslim_v2"


class _RegionQuantizer(XSlimQuantizer):
    def __init__(self, graph, profiles):
        super().__init__(graph)
        self.profiles = profiles
        # An intermediate graph output may also feed an op outside this region.
        self.exposed = any(output.dest_ops for output in graph.outputs.values())

    def init_quantize_config(self, operation):
        profile = self.profiles[operation.name]
        self._bias_to_fp32 = profile.get("bias", {}).get("dtype", "fp32") == "fp32"
        config = super().init_quantize_config(operation)
        # The legacy quantizer only applies its FP32 bias switch to initializers.
        if (self._bias_to_fp32 and operation.type in {"Conv", "ConvTranspose", "Gemm"}
                and operation.num_of_input == 3):
            config.input_quantization_config[2].state = QuantizationStates.FP32
        granularity = profile.get("weight", {}).get("granularity")
        if granularity:
            weight = config.input_quantization_config[1]
            if granularity == "per_channel":
                weight.policy = self._op_type_to_policy["Conv"]
                if operation.type == "MatMul":
                    weight.channel_axis = operation.inputs[1].value.ndim - 1
                elif operation.type == "Gemm":
                    weight.channel_axis = 0 if operation.attributes.get("transB", 0) else 1
                else:
                    weight.channel_axis = 1 if operation.type == "ConvTranspose" else 0
            else:
                weight.policy = self._op_type_to_policy["Gemm"]
            if not self._bias_to_fp32:
                bias = config.input_quantization_config[2]
                bias.policy = weight.policy
                if granularity == "per_channel":
                    bias.channel_axis = 0
        return config

    def build_prequant_pipeline(self, setting, executor):
        # Equalizing across an observable intermediate changes the float side branch.
        if self.exposed:
            return QuantizationOptimizationPipeline([])
        return super().build_prequant_pipeline(setting, executor)

    def build_quant_pipeline(self, setting):
        passes = []
        for stage in super().build_quant_pipeline(setting):
            if self.exposed and isinstance(stage, QuantizeFusionPass):
                continue
            passes.append(stage)
            if isinstance(stage, QuantizeSimplifyPass):
                passes.append(_ApplyProfiles(self.profiles))
        return QuantizationOptimizationPipeline(passes)


def quantize_region(fragment, profiles, batches, settings):
    """Run only the selected data operators. Keep the caller's original graph untouched."""
    graph = OnnxParser().build(fragment)
    # Generic whole-graph legalization would fold across protected ports or lose profile names.
    GraphFormatter(graph).format_parameter()
    for node in graph.operations.values():
        if node.type == "ConvTranspose":
            # The PPQ executor unpacks padding into spatial pairs, even for ONNX's default zero pads.
            node.attributes.setdefault("pads", [0] * (2 * (node.inputs[1].value.ndim - 2)))
    quantizer = _RegionQuantizer(graph, profiles)
    device = settings.calibration_parameters.calibration_device
    executor = TorchExecutor(graph=graph, device=device)

    def collect(batch):
        return {key: torch.as_tensor(value, device=device) for key, value in batch.items()}

    quantizer.quantize(inputs=collect(batches[0]), calib_dataloader=batches, executor=executor,
                       xslim_setting=settings, calib_steps=settings.calibration_parameters.calibration_step,
                       collate_fn=collect)
    choices = [{"node": op.name, "tensor": var.name, **config.detail["selection"]}
               for op in graph.operations.values() for config, var in op.config_with_variable
               if "selection" in config.detail]
    return ONNXRUNTIMExporter().export(graph, remove_activation=False), choices
