"""XSlim public API. Keep legacy symbols available without loading PPQ for inspection."""
from importlib import import_module as _import_module

from ._version import __version__
from .precision import inspect_model, plan_model
from .precision_v3 import make_onnx_model


def quantize_onnx_model(path_or_config, input_onnx_model_or_path=None, output_path=None):
    """Convert a versioned precision policy or dispatch an unchanged legacy configuration."""
    from .policy import load_json
    from pathlib import Path

    cfg = load_json(path_or_config) if isinstance(path_or_config, (str, Path)) else path_or_config
    if isinstance(cfg, dict) and ("schema_version" in cfg or "precision_policy" in cfg):
        from .mixed import convert_model
        return convert_model(path_or_config, input_onnx_model_or_path, output_path)[0]
    from .xslim_pipeline import quantize_onnx_model as legacy
    return legacy(cfg, input_onnx_model_or_path, output_path)


# The previous wildcard imports also exposed submodules and names from defs.
_EXPORTS = {
    "defs": """AutoFinetuneLevel BIAS_CORRECTION_INTERST_TYPE COMPUTING_OP Enum GLOBAL_FUNCTIONS_MAPPING
        MIN_ONNX_OPSET_VERSION OBSERVER_FLOATING_MSE_FETCHES OBSERVER_MAX_BIAS_VAL OBSERVER_MAX_SCALE_THRESHOLD
        OBSERVER_MIN_SCALE_THRESHOLD OBSERVER_PERCENTILE OBSERVER_SIGMOID_MAX_VALUE Optional PASSIVE_OPERATIONS
        PrecisionLevel XQUANT_CONFIG XQUANT_GLOBAL_CONFIGURATION get_default_onnx_opset_version
        is_ai_onnx_operator_supported logging onnx os resolve_operator_domain xslim_debug xslim_error
        xslim_info xslim_trace xslim_warning""",
    "optimizer": """ActivationClipRefine AsymmetricaUnsignlAlignSign ComputingFusionPass FlattenGemmFusionPass
        FormatBatchNormalizationPass GraphLegalized HardSwishFusionPass LSQDelegatorDecorator
        LearnedStepSizePassDecorator PassiveParameterBakingPass QuantizeConfigRefinePass QuantizeFusionPass
        RuntimeBlockWiseCalibrationPass SwishFusionPass TorchXSlimKLObserver TorchXSlimMSEObserver
        TorchXSlimObserver XSlimLayerwiseEqualizationPass calibration equalization fusion legalized observer refine training""",
    "quantizer": """XSlimQuantizer convert_to_fp16 convert_to_fp16_onnx_model dynamic_quantize_onnx_model
        dynamic_quantizer fp16_legalize xslim""",
    "calibration_helper": "CalibrationCollect XSlimDataset",
    "analyse": "statistical_analyse",
}
_LAZY = {name: module for module, names in _EXPORTS.items() for name in names.split()}
_MODULES = [*_EXPORTS, "logger", "onnx_graph_helper", "onnxslim_pass", "ppq_decorator", "xslim_pipeline", "xslim_setting"]
__all__ = ["make_onnx_model", "quantize_onnx_model", "inspect_model", "plan_model", *_LAZY, *_MODULES]


def __getattr__(name):
    if name in _MODULES:
        return _import_module("." + name, __name__)
    if name in _LAZY:
        value = getattr(_import_module("." + _LAZY[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
