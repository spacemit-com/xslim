# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Propagate calibrated activation grids across private static ONNX boundaries."""
from collections import defaultdict

import numpy as np
from onnx import TensorProto as T, numpy_helper as nh

from .static_domains import INTEGER_DOMAIN_OPS

DOMAIN_KINDS = ("relu", "relu6", "residual")


def enabled_domains(value):
    """Normalize the boolean shorthand or a nonempty set of rewrite names."""
    if isinstance(value, bool):
        return DOMAIN_KINDS if value else ()
    if (not isinstance(value, list) or not value or any(k not in DOMAIN_KINDS for k in value)
            or len(set(value)) != len(value)):
        raise ValueError("propagate_domains must be a boolean or a nonempty list of unique relu, relu6, residual")
    return tuple(k for k in DOMAIN_KINDS if k in value)


def _grid(node, params, dtype):
    """Only the ordinary affine per-tensor Q/DQ contract is eligible."""
    if (node is None or node.domain not in ("", "ai.onnx") or len(node.input) != 3 or
            node.op_type not in ("QuantizeLinear", "DequantizeLinear") or node.attribute):
        return None
    s, z = (params.get(k) for k in node.input[1:])
    if (s is None or z is None or s.dims or z.dims or s.data_type != T.FLOAT or
            z.data_type not in (T.INT8, T.UINT8)):
        return None
    scale, zero = nh.to_array(s), nh.to_array(z)
    if zero.dtype.name != dtype or not np.isfinite(scale) or scale <= 0:
        return None
    return scale.item(), zero.item()


def saturates(grid, dtype, relu6):
    """Check that Q alone clamps negative values and, for ReLU6, all values above six."""
    if not grid or grid[1] != np.iinfo(dtype).min:
        return False
    # Keep the largest reconstructed float32 value within the source upper bound.
    return not relu6 or grid[0] <= float(np.float32(6.0 / 255))


def _relu6(node, params):
    if len(node.input) != 3:
        return False
    for name, bound in zip(node.input[1:], (0, 6)):
        value = params.get(name)
        if value is None or value.dims or value.data_type != T.FLOAT or nh.to_array(value).item() != bound:
            return False
    return True


def propagate(graph, groups, current, *, kinds=DOMAIN_KINDS):
    """Retain the producer grid on a residual edge or absorb a single-use rectifier into Q.

    groups contains only unlocked static source nodes. current limits progressive
    conversion to the newly spliced regions. Earlier regions may supply grids.
    """
    public = {v.name for v in (*graph.input, *graph.output)}
    public.update(a.tensor_name for a in graph.quantization_annotation)
    public.update(p.value for a in graph.quantization_annotation for p in a.quant_parameter_tensor_names)
    params = {v.name: v for v in graph.initializer if v.name not in public}
    producer = {x: n for n in graph.node for x in n.output if x}
    uses = defaultdict(list)
    for n in graph.node:
        for x in n.input:
            if x:
                uses[x].append(n)
    actions, remove, rename = [], set(), {}

    def private(x):
        return x not in public and len(uses[x]) == 1

    def pair(x, dtype):
        dq = producer.get(x)
        if dq is None or dq.op_type != "DequantizeLinear":
            return None
        grid = _grid(dq, params, dtype)
        if not grid:
            return None
        q = producer.get(dq.input[0])
        if q is None or q.op_type != "QuantizeLinear" or _grid(q, params, dtype) != grid:
            return None
        return q, dq

    def inherited_grid(x, node, dtype):
        # Byte-preserving producers have no adjacent Q. The realization verifier
        # checks their entire upstream domain, including all inputs of Concat.
        dq = producer.get(x)
        if dq is None or dq.op_type != "DequantizeLinear" or not _grid(dq, params, dtype):
            return False
        source = producer.get(dq.input[0])
        if source is not None and source.op_type in INTEGER_DOMAIN_OPS and source.domain in ("", "ai.onnx"):
            return groups.get(source.name) == groups[node.name]
        upstream = pair(x, dtype)
        return upstream is not None and compatible(producer.get(upstream[0].input[0]), node)

    def compatible(src, node):
        return (src is not None and src.domain in ("", "ai.onnx")
                and src.op_type in ("Conv", "Gemm", "MatMul", "Add", "Relu", "ConvTranspose")
                and groups.get(src.name) == groups[node.name])

    for node in graph.node:
        if node.name not in current or node.name not in groups or node.domain not in ("", "ai.onnx"):
            continue
        dtype = groups[node.name][1]
        if node.op_type == "Add":
            if "residual" not in kinds:
                continue
            for slot, x in enumerate(node.input):
                downstream = pair(x, dtype)
                if not downstream or not private(x):
                    continue
                q, dq = downstream
                inherited = q.input[0]
                if not private(q.output[0]) or not inherited_grid(inherited, node, dtype):
                    continue
                # A skip connection may feed a second branch. Redirect only this input.
                node.input[slot] = inherited
                remove.update((q.name, dq.name))
                actions.append(dict(kind="residual", node=node.name, slot=slot, inherited_from=inherited,
                                    removed=[q.name, dq.name]))
            continue

        clip = node.op_type == "Clip"
        if not ((node.op_type == "Relu" and "relu" in kinds) or (clip and "relu6" in kinds and _relu6(node, params))):
            continue
        x, y = node.input[0], node.output[0]
        if not private(x) or not private(y):
            continue
        q = uses[y][0]
        if q.op_type != "QuantizeLinear" or not saturates(_grid(q, params, dtype), dtype, clip):
            continue
        src = producer.get(x)
        old = []
        if clip:
            prior = pair(x, dtype)
            # A previous folded activation owns its Q identity. A second
            # rectifier must not erase it, including across progressive passes.
            if (not prior or prior[0].name in groups or prior[0].name in rename
                    or not private(prior[0].output[0])):
                continue
            x = prior[0].input[0]
            src = producer.get(x)
            old = [op.name for op in prior]
        if not private(x) or not compatible(src, node):
            continue
        # Keep the source activation's stable identity on the surviving quantizer.
        # Leave its calibrated output parameters and every downstream port intact.
        name = node.name
        remove.update(old)
        remove.add(name)
        actions.append(dict(kind="relu6" if clip else "relu", node=name, producer=src.name,
                            removed=old, quantizer=q.name, input=x))
        q.input[0] = x
        rename[q.name] = name

    if actions:
        deleted = [n for n in graph.node if n.name in remove]
        dead = {x for n in deleted for x in n.output}
        touched = {x for n in deleted for x in n.input}
        kept = [n for n in graph.node if n.name not in remove]
        for n in kept:
            if n.name in rename:
                n.name = rename[n.name]
        del graph.node[:]
        graph.node.extend(kept)
        for i in reversed(range(len(graph.value_info))):
            if graph.value_info[i].name in dead:
                del graph.value_info[i]
        live = public | {x for n in graph.node for x in n.input}
        obsolete = touched - live
        for i in reversed(range(len(graph.initializer))):
            if graph.initializer[i].name in obsolete:
                del graph.initializer[i]
    return actions


def record_actions(summary, regions):
    """Distinguish calibration observations from surviving boundaries in the realized graph."""
    removed = set()
    renamed = {}
    for action in summary["actions"]:
        summary[action["kind"]] += 1
        removed.update(action["removed"])
        if "quantizer" in action:
            renamed[action["quantizer"]] = action
    for region in regions:
        for boundary in region["domains"]:
            if boundary["node"] in removed:
                boundary["removed"] = True
            if boundary["node"] in renamed:
                action = renamed[boundary["node"]]
                boundary.update(node=action["node"], tensor=action["input"], calibrated_tensor=boundary["tensor"])


def verify_saturation(action, src, node, item, profile, producers, weights):
    """Recheck the surviving activation grid after any subsequent graph passes."""
    dtype = profile.get("activation", {}).get("dtype", "int8")
    clip = action["kind"] == "relu6"
    parent = producers.get(node.input[0])
    if (node.op_type != "QuantizeLinear" or src.op_type != ("Clip" if clip else "Relu")
            or parent is None or parent.name != action["producer"]
            or not saturates(_grid(node, weights, dtype), dtype, clip)):
        raise ValueError(f"Invalid saturation boundary at {node.name}")
    dq = producers.get(src.output[0])
    if dq is not None:
        if (dq.op_type != "DequantizeLinear" or dq.input[0] != node.output[0]
                or _grid(dq, weights, dtype) != _grid(node, weights, dtype)):
            raise ValueError(f"Invalid saturation output at {node.name}")
        item["nodes"].append(dq.name)
    item.update(representation=action["kind"] + "_saturation", activation_scale=node.input[1],
                activation_zero_point=node.input[2])
