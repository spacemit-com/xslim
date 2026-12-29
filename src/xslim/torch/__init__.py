"""Native PyTorch integration. ONNX commands keep TorchAO imports lazy."""


__all__ = ["prepare", "convert", "export_onnx", "XSlimQuantizer", "capabilities"]


def __getattr__(name):
    if name in {"XSlimQuantizer", "export_onnx"}:
        from . import pt2e

        return getattr(pt2e, name)
    raise AttributeError(name)


def convert(prepared):
    """Convert a calibrated PTQ or trained QAT graph to eval-mode PT2E Q/DQ."""
    import torch
    from torchao.quantization.pt2e import ObserverBase, move_exported_model_to_eval
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e

    from .pt2e.quantizer import _PTQ_FOR_QAT

    if not isinstance(prepared, torch.fx.GraphModule):
        raise TypeError("Expected a prepared PT2E graph")
    if _PTQ_FOR_QAT in prepared.meta:
        raise ValueError("Call quantizer.initialize_qat before training and conversion")
    # TorchAO otherwise emits default scales when the observer has not seen data.
    observers = [m for m in prepared.modules() if isinstance(m, ObserverBase)]
    if not observers:
        raise ValueError("Expected a prepared graph with observers")
    for observer in observers:
        lo, hi = observer.min_val, observer.max_val
        if not lo.numel() or not (torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all():
            raise ValueError("Run calibration or training before conversion")
    return convert_pt2e(move_exported_model_to_eval(prepared))


def prepare(model, example_inputs, *, quantizer, freeze_bn=False, dynamic_shapes=None):
    """Capture an FP32 module and prepare it for XSlim PTQ or QAT.

    Use eval mode for PTQ and train mode for QAT. With freeze_bn=True, QAT
    folds Conv-BN in eval mode before preparing fake quantization. Configure
    other stochastic layers at the call site. The exported graph can share
    parameters with the input module. With qparam_init="ptq", calibrate this
    graph and call quantizer.initialize_qat(prepared) before creating the optimizer.
    """
    from .pt2e.prepare import prepare_model

    return prepare_model(model, example_inputs, quantizer, freeze_bn, dynamic_shapes)


def capabilities():
    """Probe the native frontend only on request. No model or device is tested."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for package in ("torch", "torchvision", "torchao", "onnxscript"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    result = {"frontend": "torch", "versions": versions, "available": False, "workflows": [],
              "onnx_export_available": False}
    try:
        from .pt2e import XSlimQuantizer
        from .pt2e.prepare import prepare_model
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e

        XSlimQuantizer()
        XSlimQuantizer(is_qat=True)
        from .pt2e.lsq import ScaleFakeQuantize

        for bits in (4, 8):
            XSlimQuantizer(weight_bits=4, activation_bits=bits)
            XSlimQuantizer(weight_bits=4, activation_bits=bits, is_qat=True, qparam_init="ptq")
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        result.update(reason=str(exc), install="xslim")
        return result
    # Preparing and training PT2E graphs does not require the Dynamo exporter.
    try:
        import onnxscript
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        result.update(onnx_export_reason=str(exc), install="xslim")
    else:
        result["onnx_export_available"] = True
    result.update(
        available=True,
        workflows=["int8_ptq", "int8_qat"],
        operators=["Conv2d", "Linear"],
        precisions={
            "w8a8": ["ptq", "ema", "frozen", "lsq"],
            "w4a8": ["ptq", "frozen", "lsq"],
            "w4a4": ["ptq", "frozen", "lsq"],
        },
        qat_qparams={"ema": ["ema"], "ptq": ["frozen", "lsq"]},
    )
    return result
