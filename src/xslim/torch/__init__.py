"""Optional native PyTorch integration. The ONNX frontend does not depend on TorchAO."""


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
    """Probe the optional frontend only on request. No model or device is tested."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for package in ("torch", "torchao", "onnxscript"):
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
        result.update(reason=str(exc), install="xslim[torchao]")
        return result
    # Preparing and training PT2E graphs does not require the Dynamo exporter.
    try:
        import onnxscript
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        result.update(onnx_export_reason=str(exc), install="xslim[torchao]")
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
