# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Compare aligned float and candidate regions and isolate local perturbations."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .numerics import fake_quantize, output_loss
from .replay import expose, load_inputs, run, session, validate_request


def error_attribution(y_ff, y_qf, y_qq, y_fq=None):
    """Common FP reference energy for the three differences and their signed interaction."""
    upstream = output_loss(y_ff, y_qf)["nmse"]
    total = output_loss(y_ff, y_qq)["nmse"]
    local = output_loss(y_qf, y_qq, normalization=y_ff)["nmse"]
    return {"upstream_nmse": upstream, "local_nmse": local, "total_nmse": total,
            "cross_term": total - upstream - local,
            "isolation_nmse": None if y_fq is None else output_loss(y_ff, y_fq)["nmse"]}


def sensitivity(baseline, restored, *, direction="minimize"):
    """Rank independent interventions against the same parent plan, preserving negative gains."""
    if direction not in ("minimize", "maximize") or not restored:
        raise ValueError("Provide restored metrics and a valid direction")
    if any(type(n) not in (int, float) or not np.isfinite(n) for n in (baseline, *restored.values())):
        raise ValueError("Expected finite metric values")
    return sorted(({"id": key, "metric": score,
                    "gain": (score - baseline) if direction == "maximize" else (baseline - score)}
                   for key, score in restored.items()), key=lambda row: -row["gain"])


def _quantizer(spec):
    if spec is None:
        return lambda x: x
    if isinstance(spec, dict) and spec.get("dynamic") is True and len(spec) == 1:
        # Use the actual ONNX dynamic U8 activation contract for each unmodified batch.
        graph = helper.make_graph([
            helper.make_node("DynamicQuantizeLinear", ["X"], ["q", "scale", "zp"]),
            helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["Y"]),
        ], "dynamic", [helper.make_tensor_value_info("X", TensorProto.FLOAT, None)],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)])
        runner = session(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8))
        return lambda x: runner.run(None, {"X": x})[0]
    if not isinstance(spec, dict) or not {"scale", "zero_point"} <= spec.keys() <= {"scale", "zero_point", "dtype", "axis"}:
        raise ValueError("Expected explicit Q/DQ parameters or dynamic activation")
    return lambda x: fake_quantize(x, spec)


def _weight_activation(request, root, inputs):
    model = onnx.load(str(root / request["reference"]))
    graph = model.graph
    if (len(graph.node) != 1 or graph.node[0].op_type not in ("Conv", "ConvTranspose", "MatMul", "Gemm")
            or graph.node[0].domain not in ("", "ai.onnx")):
        raise ValueError("Attribution requires one Conv, ConvTranspose, MatMul or Gemm")
    node = graph.node[0]
    name, weight = node.input[:2]
    value = next((t for t in graph.initializer if t.name == weight), None)
    if value is None or any(weight in feed or name not in feed for feed in inputs):
        raise ValueError("Weight attribution requires a constant second input and an activation input")
    if not isinstance(request.get("weight"), dict):
        raise ValueError("Weight attribution requires explicit weight Q/DQ parameters")
    if "dynamic" in request["weight"] or "dynamic" in (request.get("output") or {}):
        raise ValueError("Dynamic quantization is supported only on input activations")
    quantize = _quantizer(request.get("activation"))
    actual = [{**batch, name: quantize(batch[name])} for batch in inputs]
    reference = session(model)
    fp = [run(reference, b) for b in inputs]
    qweight = _quantizer(request["weight"])(numpy_helper.to_array(value))
    value.CopyFrom(numpy_helper.from_array(qweight, name=weight))
    weighted = session(model)
    lw = output_loss(fp, (run(weighted, b) for b in inputs))["nmse"]
    both = [run(weighted, b) for b in actual]
    activation = request.get("activation") is not None
    la = output_loss(fp, (run(reference, b) for b in actual))["nmse"] if activation else None
    lwa = output_loss(fp, both)["nmse"]
    output = _quantizer(request.get("output"))
    final = [{k: output(v) for k, v in y.items()} for y in both]
    result = {"weight_nmse": lw, "input_activation_nmse": la, "combined_nmse": lwa,
              "activation_status": "measured" if activation else "not_applicable",
              "output_activation_nmse": output_loss(both, final)["nmse"] if request.get("output") else None,
              "weight_recovery_gain": lwa - la if activation else lw,
              "activation_recovery_gain": lwa - lw if activation else None,
              "interaction": lwa - la - lw if activation else None}
    if "candidate" in request:
        deployed = session(root / request["candidate"])
        result["replay_nmse"] = output_loss(final, (run(deployed, b) for b in inputs))["nmse"]
    return result


def run_analysis(request, *, base_dir=None):
    """Run a self-contained experiment. All paths are resolved relative to base_dir."""
    modes = {
        "graphwise": set(),
        "local": {"actual_inputs"},
        "isolation": {"actual_inputs"},
        "attribution": {"weight", "activation", "output"},
        "sensitivity": {"restored"},
    }
    if not isinstance(request, dict):
        raise ValueError("Expected an analysis request object")
    mode = request.get("mode")
    if not isinstance(mode, str) or mode not in modes:
        raise ValueError(f"Unknown analysis mode {mode!r}")
    fields = {"mode", "reference", "candidate", "inputs"} | modes[mode]
    if mode != "attribution":
        fields.add("outputs")
    validate_request(request, fields)
    for name in ("reference", "candidate"):
        if name == "candidate" and mode == "attribution" and name not in request:
            continue
        if not isinstance(request.get(name), str) or not request[name]:
            raise ValueError(f"Expected {name} ONNX path")
    if mode == "sensitivity" and (not isinstance(request.get("restored"), dict) or
                                  not all(isinstance(path, str) for path in request["restored"].values())):
        raise ValueError("Sensitivity requires a mapping of restored IDs to model paths")
    root = Path(base_dir or ".")
    inputs = load_inputs(root, request.get("inputs"))
    info = {"mode": mode, "batches": len(inputs), "scope": "local_ort_cpu"}
    if mode == "attribution":
        return {**info, **_weight_activation(request, root, inputs)}
    outputs = request.get("outputs")
    if outputs is not None and (not isinstance(outputs, list) or not outputs or len(set(outputs)) != len(outputs)):
        raise ValueError("Expected distinct output names")

    def executor(path):
        return expose(onnx.load(str(root / path)), outputs) if outputs else session(root / path)

    ref, current = executor(request["reference"]), executor(request["candidate"])
    y_ff = [run(ref, b, outputs) for b in inputs]
    if mode in ("local", "isolation"):
        actual = load_inputs(root, request.get("actual_inputs"))
        if len(actual) != len(inputs):
            raise ValueError("Match reference and actual input batches")
        y_qf = [run(ref, b, outputs) for b in actual]
        y_qq = [run(current, b, outputs) for b in actual]
        y_fq = [run(current, b, outputs) for b in inputs] if mode == "isolation" else None
        return {**info, **error_attribution(y_ff, y_qf, y_qq, y_fq)}
    baseline = output_loss(y_ff, (run(current, b, outputs) for b in inputs))
    if mode == "graphwise":
        return {**info, **baseline}
    restored = {}
    for key, path in request["restored"].items():
        variant = executor(path)
        restored[key] = output_loss(y_ff, (run(variant, b, outputs) for b in inputs))["nmse"]
    return {**info, "baseline_nmse": baseline["nmse"], "ranking": sensitivity(baseline["nmse"], restored)}
