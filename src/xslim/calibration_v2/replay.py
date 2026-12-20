# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Replay explicit ONNX regions and saved boundary samples in an isolated CPU session."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper


def validate_request(request, keys):
    if not isinstance(request, dict):
        raise ValueError("Expected a request object")
    if type(request.get("schema_version", 1)) is not int or request.get("schema_version", 1) != 1:
        raise ValueError("Unsupported request schema_version")
    extra = set(request) - set(keys) - {"schema_version"}
    if extra:
        raise ValueError(f"Unsupported request fields: {sorted(extra)}")


def load_inputs(root, samples):
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected a non-empty list of input maps")
    feeds = []
    for sample in samples:
        if not isinstance(sample, dict) or not sample or (feeds and sample.keys() != feeds[0].keys()):
            raise ValueError("Missing or inconsistent input map")
        batch = {}
        for key, path in sample.items():
            if not isinstance(path, str) or not path.endswith(".npy"):
                raise ValueError("Input paths must reference .npy files")
            values = np.load(Path(root) / path, allow_pickle=False, mmap_mode="r")
            if not values.size or (values.dtype.kind == "f" and not np.isfinite(values).all()):
                raise ValueError(f"Invalid sample in {key!r}")
            batch[key] = values
        feeds.append(batch)
    return feeds


def session(model):
    """Disable optimization to keep measurement boundaries observable."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if isinstance(model, onnx.ModelProto):
        model = model.SerializeToString()
    return ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])


def run(executor, feeds, outputs=None):
    names = outputs or [o.name for o in executor.get_outputs()]
    return dict(zip(names, executor.run(names, feeds)))


def expose(model, names):
    """Expose additional floating outputs on a temporary copy of an ONNX region."""
    observed = onnx.shape_inference.infer_shapes(model)
    graph = observed.graph
    known = {v.name: v for v in [*graph.input, *graph.output, *graph.value_info]}
    outputs = {o.name for o in graph.output}
    for name in names:
        if name not in known or known[name].type.tensor_type.elem_type != TensorProto.FLOAT:
            raise ValueError(f"Unresolved or non-FP32 observation {name!r}")
        if name not in outputs:
            graph.output.append(known[name])
    return session(observed)


def qdq_session(model, candidates):
    """Insert one shared Q/DQ per named activation with run-time scale and zero point feeds."""
    graph = model.graph
    if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for n in graph.node for a in n.attribute):
        raise ValueError("Extract a control-flow-free local graph before replay")
    inputs = {v.name for v in graph.input}
    outputs = {v.name for v in graph.output}
    constants = {v.name for v in graph.initializer}
    if inputs & outputs or constants.intersection(candidates):
        raise ValueError("Aliased graph I/O and initializer domains are unsupported")
    names = inputs | outputs | constants | {v for n in graph.node for v in n.output}
    prefix = "xslim_replay_"
    while any(name.startswith(prefix) for name in names):
        prefix += "_"
    feeds, substitutions, after = {}, {}, {}
    for i, (domain, options) in enumerate(candidates.items()):
        if domain not in names:
            raise ValueError(f"Unknown activation domain {domain!r}")
        key = f"{prefix}{i}"
        scale, zero = key + "_scale", key + "_zp"
        feeds[domain] = (scale, zero)
        dtype = TensorProto.INT8 if options[0]["dtype"] == "int8" else TensorProto.UINT8
        graph.input.extend([helper.make_tensor_value_info(scale, TensorProto.FLOAT, []),
                            helper.make_tensor_value_info(zero, dtype, [])])
        if domain in inputs:
            source, target = domain, key + "_restored"
            substitutions[domain] = target
        else:
            source, target = key + "_raw", domain
        after[domain] = [helper.make_node("QuantizeLinear", [source, scale, zero], [key]),
                         helper.make_node("DequantizeLinear", [key, scale, zero], [target])]

    rewritten = [op for name in substitutions for op in after[name]]
    for node in graph.node:
        for idx, name in enumerate(node.input):
            node.input[idx] = substitutions.get(name, name)
        rewritten.append(node)
        for idx, name in enumerate(node.output):
            if name in after:
                node.output[idx] = after[name][0].input[0]
                rewritten.extend(after[name])
    del graph.node[:]
    graph.node.extend(rewritten)
    return session(model), feeds
