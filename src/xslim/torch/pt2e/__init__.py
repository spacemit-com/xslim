"""Native PyTorch 2 Export quantization, separate from the ONNX/PPQ quantizer."""

try:
    from .quantizer import XSlimQuantizer
    from .export import export_onnx
except ImportError as exc:
    raise ImportError("XSlim PT2E requires a compatible TorchAO installation. Reinstall XSlim with its default dependencies.") from exc

__all__ = ["XSlimQuantizer", "export_onnx"]
