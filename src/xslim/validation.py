"""Read-only deployment checks for an exported ONNX model, independent of a tuning workspace."""
from pathlib import Path

import numpy as np
import onnx
from google.protobuf.message import Message

from .evaluator import _open_runner, _profile_shapes, _sha256, load_sample


def _has_external_data(message):
    # Include tensors inside sparse values, Constant attributes, functions and nested graphs.
    if isinstance(message, onnx.TensorProto):
        return onnx.external_data_helper.uses_external_data(message)
    for field, value in message.ListFields():
        if field.message_type is not None:
            children = (value,) if isinstance(value, Message) else value
            if any(_has_external_data(child) for child in children):
                return True
    return False


def _check_graph(path):
    # Keep the protobuf out of scope during inference. The digest covers the ONNX file only.
    onnx.checker.check_model(str(path), full_check=True)
    model = onnx.load(path, load_external_data=False)
    return {"model_sha256": _sha256(path), "external_data": _has_external_data(model),
            "ir_version": model.ir_version, "opsets": {o.domain: o.version for o in model.opset_import}}


def _ports(values):
    return [{"name": value.name, "type": value.type, "shape": value.shape} for value in values]


def validate_model(path, samples=(), *, ep_lib=None, cpu_fallback="report", optimization_level="all"):
    """Check graph and session support, then run any supplied preprocessed inputs."""
    path = Path(path)
    samples = [Path(sample) for sample in samples]
    if ep_lib is not None and not samples:
        raise ValueError("MISSING_INPUTS: --ep-lib requires --sample to verify actual provider assignment")
    if ep_lib is None and cpu_fallback == "forbid":
        raise ValueError("--cpu-fallback forbid requires --ep-lib")
    try:
        graph = _check_graph(path)
    except Exception as exc:
        raise ValueError(f"ONNX_CHECK: {path.name}: {exc}") from exc

    target = {"cpu_fallback": cpu_fallback, "optimization_level": optimization_level}
    try:
        runner, device, evidence = _open_runner(path, target, ep_lib)
    except Exception as exc:
        raise RuntimeError(f"SESSION: {path.name}: {exc}") from exc

    inputs, outputs = _ports(runner.get_inputs()), _ports(runner.get_outputs())
    names = [port["name"] for port in inputs]
    cases, buckets = [], {}
    for sample in samples:
        try:
            feed = load_sample(sample, names, None)
        except Exception as exc:
            raise ValueError(f"SAMPLE: {sample.name}: {exc}") from exc
        shape = tuple((n, tuple(v.shape)) for n, v in sorted(feed.items()))
        buckets.setdefault(shape, []).append(sample)
        output_shapes = {}
        try:
            values = runner.run(None, feed)
            for port, value in zip(outputs, values, strict=True):
                if not isinstance(value, np.ndarray):
                    raise ValueError(f"Expected tensor output {port['name']}")
                if value.dtype.kind in "fc" and not np.isfinite(value).all():
                    raise ValueError(f"Nonfinite output {port['name']}")
                output_shapes[port["name"]] = list(value.shape)
        except Exception as exc:
            raise RuntimeError(f"INFERENCE: {sample.name}: {exc}") from exc
        cases.append({"input_shapes": dict(shape), "output_shapes": output_shapes})

    try:
        evidence.update(_profile_shapes(path, target, device, names, buckets))
    except Exception as exc:
        raise RuntimeError(f"EP_PROFILE: {path.name}: {exc}") from exc
    return {**graph, **evidence, "onnx_version": onnx.__version__, "onnx_check": "passed", "session": "loaded",
            "inputs": inputs, "outputs": outputs, "inference": "passed" if cases else "not_run",
            "sample_count": len(cases), "cases": cases, "cpu_fallback": cpu_fallback,
            "task_accuracy": "unverified", "runtime_precision": "unverified"}
