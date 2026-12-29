# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Typed activation boundaries outside the dense PPQ quantizer."""

import numpy as np
from onnx import TensorProto as T, helper, numpy_helper

# Reordering, selecting and taking a maximum commute with scalar affine quantization.
# Concat additionally needs one common input domain. The other operators have FP32
# execution contracts: wrap data ports in QDQ, leaving all control/parameter ports alone.
INTEGER_DOMAIN_OPS = frozenset("""
    Identity MaxPool Reshape Flatten Transpose Squeeze Unsqueeze Gather GatherElements
    Slice Split Concat
""".split())
ACTIVATION_QDQ_OPS = frozenset("""
    AveragePool GlobalAveragePool GlobalMaxPool ReduceMean Clip Sigmoid HardSigmoid HardSwish
    PRelu LeakyRelu Gelu LRN LayerNormalization GroupNormalization InstanceNormalization Pad Resize
""".split())
DOMAIN_OPS = INTEGER_DOMAIN_OPS | ACTIVATION_QDQ_OPS


def _data_inputs(node):
    return node.input if node.op_type == "Concat" else node.input[:1]


def observation_names(node, *, inherit=False):
    """A common Concat range covers every input. Index/shape tensors are never observed."""
    if node.op_type == "Concat":
        return [node.output[0]]
    inputs = [] if inherit else [node.input[0]]
    return inputs if node.op_type in INTEGER_DOMAIN_OPS else [*inputs, node.output[0]]


def calibrate_domain(node, profile, batches, config):
    from .calibration_v2 import ActivationCollector, select_activation

    activation = {"calibration": config["calibration_parameters"].get("calibration_type", "default"),
                  **profile.get("activation", {})}

    def fit(values):
        if activation["calibration"] != "minmax":
            return select_activation(values, activation)
        # A single minmax choice needs the full range but no randomized scoring sample.
        # Reuse the common scale/zero-point calculation on exact per-batch extrema.
        extrema = np.asarray([(x.min(), x.max()) for x in values])
        collector = ActivationCollector(activation)
        collector.observe(extrema)
        choice, = collector.parameters()
        return {**choice, "method": "minmax", "selection": "tensor",
                "statistics": {"elements": sum(x.size for x in values), "batches": len(values),
                               "min": extrema.min().item(), "max": extrema.max().item()}}

    return [dict(node=node.name, tensor=x, **fit([batch[x] for batch in batches])) for x in batches[0]]


def lower_domains(graph, records, profiles, fresh):
    """Share codes inside a byte-preserving island. Keep FP32 side branches independently addressable."""
    params = {t.name: t for t in graph.initializer}
    producers = {y: n for n in graph.node for y in n.output if y}
    nodes, domains, encoded = [], {}, {}

    def parameters(choice):
        key = (choice["dtype"], choice["scale"], choice["zero_point"])
        if key not in domains:
            scale, zero = fresh("scale"), fresh("zero_point")
            for name, value in ((scale, np.float32(choice["scale"])),
                                (zero, np.asarray(choice["zero_point"], dtype=choice["dtype"]))):
                tensor = numpy_helper.from_array(value, name=name)
                params[name] = tensor
                graph.initializer.append(tensor)
            domains[key] = scale, zero
        return domains[key]

    def quantize(x, pair, record):
        key = (x, pair)
        if key not in encoded:
            code = fresh("code")
            q = helper.make_node("QuantizeLinear", [x, *pair], [code], name=fresh("quantize"))
            nodes.append(q)
            encoded[key] = code
            s, z = (numpy_helper.to_array(params[n]) for n in pair)
            record["domains"].append({"node": q.name, "tensor": x, "dtype": str(z.dtype),
                                      "axis": None, "scale": s.item(), "zero_point": z.item()})
        return encoded[key]

    def decode(code, pair, dest):
        dq = helper.make_node("DequantizeLinear", [code, *pair], [dest], name=fresh("dequantize"))
        nodes.append(dq)
        producers[dest] = dq

    def inherited(x, profile):
        dq = producers.get(x)
        if dq is None or dq.op_type != "DequantizeLinear" or len(dq.input) != 3:
            return None
        code, scale, zero = dq.input
        origin = producers.get(code)
        if origin is not None and origin.op_type == "QuantizeLinear":
            origin = producers.get(origin.input[0])
        if origin is None or origin.name not in profiles or profiles[origin.name].get("activation", {}) != profile:
            return None
        if scale not in params or zero not in params or params[scale].dims or params[zero].dims:
            return None
        dtype = T.UINT8 if profile.get("dtype") == "uint8" else T.INT8
        if params[zero].data_type != dtype:
            return None
        return code, (scale, zero)

    for node in graph.node:
        if node.name not in records:
            nodes.append(node)
            continue
        report = records[node.name]
        profile = profiles[node.name].get("activation", {})
        selections = report["selections"]
        integer = node.op_type in INTEGER_DOMAIN_OPS
        if node.op_type == "Concat":
            choice = selections[0]
            parents = [inherited(x, profile) for x in node.input]
            for slot, parent in enumerate(parents):
                if parent is not None:
                    scale, zero = (numpy_helper.to_array(params[k]).item() for k in parent[1])
                    if (scale, zero) != (choice["scale"], choice["zero_point"]):
                        parents[slot] = None
            pair = next((p[1] for p in parents if p is not None), None) or parameters(choice)
            for slot, parent in enumerate(parents):
                x = node.input[slot]
                node.input[slot] = parent[0] if parent is not None else quantize(x, pair, report)
        else:
            x = node.input[0]
            parent = inherited(x, profile)
            if parent is not None:
                code, pair = parent
                report["inherited_from"] = x
                # A PPQ output grid is only known after export.
                if selections and selections[0]["tensor"] == x:
                    del selections[0]
                if integer:
                    node.input[0] = code
            else:
                if not selections or selections[0]["tensor"] != x:
                    raise ValueError(f"Missing inherited activation domain at {node.name}")
                pair = parameters(selections[0])
                code = quantize(x, pair, report)
                if integer:
                    node.input[0] = code
                else:
                    node.input[0] = fresh("input")
                    decode(code, pair, node.input[0])
        nodes.append(node)
        for slot, y in enumerate(node.output):
            if not y:
                continue
            node.output[slot] = raw = fresh("result")
            producers[raw] = node
            if integer:
                code = raw
            else:
                pair = parameters(selections[-1])
                code = quantize(raw, pair, report)
                producers[code] = nodes[-1]
            decode(code, pair, y)
    # Only private dead DQs disappear. Public or unconverted consumers still see FP32.
    used = {x for n in nodes for x in n.input} | {v.name for v in graph.output}
    dead = {n.output[0] for n in nodes if n.op_type == "DequantizeLinear" and n.output[0] not in used}
    del graph.node[:]
    graph.node.extend(n for n in nodes if n.op_type != "DequantizeLinear" or n.output[0] not in dead)
    if dead:
        keep = [v for v in graph.value_info if v.name not in dead]
        del graph.value_info[:]
        graph.value_info.extend(keep)


def _affine(node, weights, dtype):
    """PPQ may assign different initializer names to two copies of the same scalar."""
    if len(node.input) != 3 or any(k not in weights or weights[k].dims for k in node.input[1:]):
        raise ValueError(f"Missing scalar quantization parameters at {node.name}")
    scale, zero = (numpy_helper.to_array(weights[k]) for k in node.input[1:])
    if (scale.dtype != np.float32 or not np.isfinite(scale) or scale <= 0 or zero.dtype.name != dtype):
        raise ValueError(f"Invalid {dtype} activation domain at {node.name}")
    return scale.item(), zero.item()


def check_domain_node(src, node, profile, item, producers, static, weights):
    """Verify quantized data ports and unchanged typed auxiliary inputs after all rewrites."""
    if src.op_type not in DOMAIN_OPS:
        return False
    integer = src.op_type in INTEGER_DOMAIN_OPS
    dtype = profile.get("activation", {}).get("dtype", "int8")
    if (node.op_type != src.op_type or len(node.input) != len(src.input) or len(node.output) != len(src.output) or
            (node.op_type != "Concat" and list(node.input[1:]) != list(src.input[1:]))):
        raise ValueError(f"Changed static operator or auxiliary inputs at {node.name}")
    pairs = set()
    for value in _data_inputs(node):
        p = producers.get(value)
        if not integer:
            if p is None or p.op_type != "DequantizeLinear":
                raise ValueError(f"Missing static activation DQ at {node.name}")
            item["nodes"].append(p.name)
            pairs.add(_affine(p, weights, dtype))
            p = producers.get(p.input[0])
        # Each previous byte operator was checked independently. Follow its first
        # data port back to the grid, including a Concat with a common range.
        while p is not None and p.op_type in INTEGER_DOMAIN_OPS and p.name in static:
            p = producers.get(p.input[0])
        if p is None or p.op_type != "QuantizeLinear":
            raise ValueError(f"Missing static activation codes at {node.name}")
        item["nodes"].append(p.name)
        pairs.add(_affine(p, weights, dtype))
        if integer:
            item.update(activation_scale=p.input[1], activation_zero_point=p.input[2])
    for index, value in enumerate(src.output):
        dq = producers.get(value)
        # A private output can feed the next byte operator directly.
        if dq is None:
            continue
        if dq.op_type != "DequantizeLinear":
            raise ValueError(f"Missing static output DQ at {node.name}")
        code = dq.input[0]
        pair = _affine(dq, weights, dtype)
        if integer:
            pairs.add(pair)
        else:
            q = producers.get(code)
            if q is None or q.op_type != "QuantizeLinear" or _affine(q, weights, dtype) != pair:
                raise ValueError(f"Invalid static output QDQ at {node.name}")
            item["nodes"].append(q.name)
            code = q.input[0]
        if code != node.output[index]:
            raise ValueError(f"Incorrect output port at {node.name}")
        item["nodes"].append(dq.name)
    if len(pairs) != 1:
        raise ValueError(f"Inconsistent INT8 input and output domains at {node.name}")
    item["representation"] = "integer_domain" if integer else "activation_qdq"
    return True
