"""Apply a versioned precision plan to an isolated model. Preserve user-visible ONNX ports."""
import copy
import json
import os
import tempfile
from contextlib import nullcontext
from collections import Counter
from math import prod
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

from .model_io import external_weights, guard_calibration, guard_outputs, read_header, save_model
from .policy import read_config
from .precision import fixed_weights, plan_model, value_types


class _Names:
    def __init__(self, graph):
        self.used = {name for n in graph.node for name in (*n.input, *n.output, n.name)}
        self.used.update(x.name for x in (*graph.input, *graph.output, *graph.initializer))
        self.counter = 0

    def __call__(self, stem):
        while True:
            self.counter += 1
            name = f"__xs_{self.counter}_{stem}"
            if name not in self.used:
                self.used.add(name)
                return name


def _prune(graph, changed):
    used = {v for n in graph.node for v in n.input}
    used.update(v.name for v in (*graph.input, *graph.output))
    keep = [v for v in graph.initializer if v.name not in changed or v.name in used]
    del graph.initializer[:]
    graph.initializer.extend(keep)


def _weight_axis(node, profile):
    """Output-channel axis in the stored layout. A scalar scale has no axis."""
    if profile.get("weight", {}).get("granularity", "per_channel") == "per_tensor":
        return None
    if node.op_type == "Conv":
        return 0
    if node.op_type == "Gemm" and profile.get("mode") != "dynamic_int8":
        return 0 if any(a.name == "transB" and a.i for a in node.attribute) else 1
    return 1  # Logical B[K,N] for dynamic Gemm/MatMul or ungrouped ConvTranspose W[C_in,C_out,...]


def _encode_weight(weight, axis, transpose, name, external):
    array = external.array(weight) if external is not None else numpy_helper.to_array(weight)
    if transpose:
        array = array.T
    if array.dtype != np.float32 or not array.size:
        raise ValueError(f"Invalid INT8 weight: {weight.name}")

    # Use the same two passes for resident and mapped weights. Each block selects a
    # contiguous range in the logical output layout, including transposed Gemm B.
    def blocks():
        if external is None:
            yield (slice(None),) * array.ndim
        else:
            yield from external.blocks(array)

    reduce_axes = tuple(i for i in range(array.ndim) if i != axis)
    maximum = np.zeros(() if axis is None else array.shape[axis], np.float32)
    for key in blocks():
        target = maximum if axis is None else maximum[key[axis]]
        np.maximum(target, np.max(np.abs(array[key]), axis=reduce_axes), out=target)
    if not np.isfinite(maximum).all():
        raise ValueError(f"Invalid INT8 weight: {weight.name}")
    scale = np.where(maximum == 0, 1, maximum / np.float32(127)).astype(np.float32)
    if np.any(scale <= 0):
        raise ValueError(f"Unrepresentable INT8 weight scale: {weight.name}")

    def codes():
        layout = [-1 if i == axis else 1 for i in range(array.ndim)]
        for key in blocks():
            step = scale if axis is None else scale[key[axis]].reshape(layout)
            yield np.clip(np.rint(array[key] / step), -127, 127).astype(np.int8)

    if external is not None:
        integer = external.store_codes(name, array.shape, (block.tobytes() for block in codes()))
    else:
        integer = numpy_helper.from_array(next(codes()), name)
    return integer, scale


def _lower_weights(graph, dynamic, weight_only, opset, *, v3=False, external=None):
    """Share codes by physical layout and quantization axis across compatible consumers."""
    fresh = _Names(graph)
    weights = fixed_weights(graph, include_literals=v3)
    rewritten = []
    cached_weights = {}
    dequantized = {}
    activations = {}
    transposes = {}
    token = None
    for node in graph.node:
        if node.name not in dynamic and node.name not in weight_only:
            rewritten.append(node)
            continue
        x, w = node.input[:2]
        profile = dynamic[node.name] if node.name in dynamic else weight_only[node.name]
        gemm = node.name in dynamic and node.op_type == "Gemm"
        transpose = gemm and any(a.name == "transB" and a.i for a in node.attribute)
        axis = _weight_axis(node, profile)
        key = (w, axis, transpose)
        if key not in cached_weights:
            wi, ws = fresh("weight"), fresh("scale")
            integer, scale = _encode_weight(weights[w], axis, transpose, wi, external)
            graph.initializer.extend([integer, numpy_helper.from_array(scale, ws)])
            cached_weights[key] = (wi, ws, scale.shape)
        wi, ws, shape = cached_weights[key]
        if node.name in weight_only:
            if key not in dequantized:
                wz, output = fresh("zero_point"), fresh("dequantized")
                graph.initializer.append(numpy_helper.from_array(np.zeros(shape, dtype=np.int8), wz))
                attrs = {} if axis is None else {"axis": axis}
                rewritten.append(helper.make_node("DequantizeLinear", [wi, ws, wz], [output],
                                                  name=fresh("weight_only"), **attrs))
                dequantized[key] = output
            node.input[1] = dequantized[key]
            rewritten.append(node)
            continue
        y, tail = node.output[0], []
        if gemm:
            from .dynamic_gemm import prepare_gemm

            x, y, tail = prepare_gemm(node, fresh, rewritten, graph.initializer, transposes)
        if profile.get("activation", {}).get("granularity", "per_tensor") == "per_token":
            if token is None:
                from .dynamic_token import TokenQuantizer

                token = TokenQuantizer(fresh, rewritten, graph.initializer, opset, external=external)
            token.emit(node, x, wi, ws, y)
        else:
            safe = profile.get("activation", {}).get("safe_range", False)
            if (x, safe) not in activations:
                xi, xs, xz = (fresh(label) for label in ("activation", "scale", "zero_point"))
                data = x
                if safe:
                    # A finite FP32 hi-lo can overflow in DQL. Scale by an exact power of two first.
                    data, half, two = fresh("reduced"), fresh("half"), fresh("two")
                    graph.initializer.extend(numpy_helper.from_array(np.float32(v), k)
                                             for v, k in ((.5, half), (2., two)))
                    rewritten.append(helper.make_node("Mul", [x, half], [data], name=fresh("halve")))
                rewritten.append(helper.make_node("DynamicQuantizeLinear", [data], [xi, xs, xz], name=fresh("dynamic")))
                if safe:
                    restored = fresh("scale")
                    rewritten.append(helper.make_node("Mul", [xs, two], [restored], name=fresh("restore")))
                    xs = restored
                activations[x, safe] = (xi, xs, xz)
            xi, xs, xz = activations[x, safe]
            acc, value, factor = (fresh(label) for label in ("acc", "float", "factor"))
            rewritten.extend([
                helper.make_node("MatMulInteger", [xi, wi, xz], [acc], name=node.name),
                helper.make_node("Cast", [acc], [value], to=T.FLOAT, name=fresh("cast")),
                helper.make_node("Mul", [xs, ws], [factor], name=fresh("scale_product")),
                helper.make_node("Mul", [value, factor], [y], name=fresh("rescale")),
            ])
        rewritten.extend(tail)
    del graph.node[:]
    graph.node.extend(rewritten)
    _prune(graph, {w for w, _, _ in cached_weights})


def _check_half_range(value, name):
    if np.any(np.isfinite(value) & (np.abs(value) > np.finfo(np.float16).max)):
        raise ValueError(f"FP16 constant outside representable range: {name}")


def _half(model, selected, *, fold_literals=True):
    """Share FP16 edges inside an island. Cast only at typed island boundaries."""
    graph = model.graph
    types = value_types(onnx.shape_inference.infer_shapes(model, check_type=True))
    weights = {w.name: w for w in graph.initializer if w.name not in {v.name for v in graph.input}}
    public = {v.name for v in graph.output}
    full = public | {v for n in graph.node if n.name not in selected for v in n.input}
    fresh = _Names(graph)
    half = {}
    rewritten = []
    converted = set()
    half_inputs = {v for n in graph.node if n.name in selected for v in n.input}
    for n in graph.node:
        # V3 preserves Constant and casts its FP16 edges. Runtime promotion can mask
        # overflow in such a Cast, so inspect the literal even when FP32 users share it.
        if (not fold_literals and n.op_type == "Constant" and n.output[0] in half_inputs
                and types.get(n.output[0]) == T.FLOAT):
            for attr in n.attribute:
                if attr.name == "value":
                    _check_half_range(numpy_helper.to_array(attr.t), n.output[0])
                elif attr.name in ("value_float", "value_floats"):
                    _check_half_range(np.asarray(helper.get_attribute_value(attr), dtype=np.float32), n.output[0])
        # A private literal such as a Clip bound can be stored in its only
        # consumer dtype. Retain public, shared and rounded constants verbatim.
        if (fold_literals and n.op_type == "Constant" and n.domain in ("", "ai.onnx") and len(n.output) == 1
                and n.output[0] in half_inputs and n.output[0] not in full and len(n.attribute) == 1
                and n.attribute[0].name == "value" and n.attribute[0].t.data_type == T.FLOAT):
            tensor = n.attribute[0].t
            value = numpy_helper.to_array(tensor)
            if value.size == 1 and np.isfinite(value).all() and abs(value.item()) <= np.finfo(np.float16).max:
                reduced = value.astype(np.float16)
                if np.array_equal(reduced, value):
                    tensor.CopyFrom(numpy_helper.from_array(reduced, name=tensor.name))
                    half[n.output[0]] = n.output[0]
        if n.name not in selected:
            rewritten.append(n)
            continue
        for i, x in enumerate(n.input):
            if types.get(x) != T.FLOAT:
                continue
            if x not in half:
                dest = half[x] = fresh("half")
                if x in weights:
                    src = numpy_helper.to_array(weights[x])
                    _check_half_range(src, x)
                    graph.initializer.append(numpy_helper.from_array(src.astype(np.float16), dest))
                    converted.add(x)
                else:
                    rewritten.append(helper.make_node("Cast", [x], [dest], name=fresh("to_half"), to=T.FLOAT16))
            n.input[i] = half[x]
        rewritten.append(n)
        for i, y in enumerate(n.output):
            if types.get(y) != T.FLOAT:
                continue
            half[y] = n.output[i] = fresh("half")
            if y in full:
                rewritten.append(helper.make_node("Cast", [half[y]], [y], name=fresh("to_float"), to=T.FLOAT))
    del graph.node[:]
    graph.node.extend(rewritten)
    _prune(graph, converted)
    # Remove only value_info referring to values replaced on every outgoing edge.
    remaining = [v for v in graph.value_info if v.name not in half or v.name in full]
    del graph.value_info[:]
    graph.value_info.extend(remaining)


def _restore_annotations(source, target):
    """Restore metadata only after node identity has been checked. Never replace tensor types or shapes."""
    def restore(src, dest):
        if src.HasField('doc_string'):
            dest.doc_string = src.doc_string
        else:
            dest.ClearField('doc_string')
        if hasattr(src, "metadata_props"):
            del dest.metadata_props[:]
            dest.metadata_props.extend(src.metadata_props)

    restore(source, target)
    for src, dest in zip(source.node, target.node):
        restore(src, dest)
    for field in ("input", "output", "value_info", "initializer"):
        previous = {v.name: v for v in getattr(source, field)}
        for item in getattr(target, field):
            if item.name in previous:
                restore(previous[item.name], item)


def _normalized(source, plan, target):
    model = copy.deepcopy(source)
    fresh = _Names(model.graph)
    counts = Counter(n.name for n in model.graph.node)
    for node in model.graph.node:
        if not node.name or counts[node.name] > 1:
            node.name = fresh("node")
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    if plan.get("schema_version") == 3:
        from .precision_v3 import target_opset

        target = target_opset(opset, target, plan["modes"])
    else:
        minimum = 13 if plan["int8_mode"] != "none" else 1
        if opset is None or (target is not None and target < minimum):
            raise ValueError(f"Invalid default domain or target opset, need opset >= {minimum}")
        target = target or max(opset, minimum)
    if target != opset:
        converted = onnx.version_converter.convert_version(model, target)
        if model.functions != converted.functions:
            raise ValueError("UNSUPPORTED_REGION: opset conversion changed FunctionProto definitions")
        if model.metadata_props != converted.metadata_props:
            raise ValueError("UNSUPPORTED_REGION: opset conversion changed metadata")
        # The converter can move attributes (e.g. Split sizes) to fresh
        # Constant inputs. Lift only new literal tensors into initializers so
        # original node indices stay valid. Reject every other change of identity.
        original = {n.name for n in model.graph.node}
        reserved = {v.name for v in (*model.graph.input, *model.graph.initializer, *converted.graph.initializer)}
        reserved.update(y for n in model.graph.node for y in n.output if y)
        kept = []
        for node in converted.graph.node:
            if (node.name not in original and node.domain in ("", "ai.onnx") and node.op_type == "Constant"
                    and not node.input and len(node.output) == 1 and node.output[0] not in reserved
                    and len(node.attribute) == 1 and node.attribute[0].name == "value"
                    and node.attribute[0].type == onnx.AttributeProto.TENSOR):
                weight = converted.graph.initializer.add()
                weight.CopyFrom(node.attribute[0].t)
                weight.name = node.output[0]
                reserved.add(weight.name)
            else:
                kept.append(node)
        if [(n.name, n.domain, n.op_type, list(n.output)) for n in model.graph.node] != [
                (n.name, n.domain, n.op_type, list(n.output)) for n in kept]:
            raise ValueError("UNSUPPORTED_REGION: opset conversion changed node identities. Convert opset first")
        del converted.graph.node[:]
        converted.graph.node.extend(kept)
        _restore_annotations(model.graph, converted.graph)
        model = converted
    return model


def _materialize(model, names, plan, cfg, report, region_cache, external=None):
    decisions = plan["nodes"]
    v3 = plan.get("schema_version") == 3
    static_regions = plan["static_regions"]
    static = {}
    dynamic = {}
    weight_only = {}
    halves = set()
    for i, (name, decision) in enumerate(zip(names, decisions, strict=True)):
        mode = decision["precision"]
        if not v3 and mode == "int8":
            mode = plan["int8_mode"] + "_int8"
        if mode == "static_int8":
            static[i] = dict(decision["profile"], mode="int8")
        elif mode == "dynamic_int8":
            dynamic[name] = decision["profile"]
        elif mode == "weight_only_int8":
            weight_only[name] = decision["profile"]
        elif mode == "fp16":
            halves.add(name)
    if (halves or dynamic or weight_only or static) and any(
            a.type in (a.GRAPH, a.GRAPHS) for n in model.graph.node for a in n.attribute):
        raise ValueError("UNSUPPORTED_REGION: nested graph captures require explicit boundary analysis")

    def lower_nonstatic(graph_model):
        if dynamic or weight_only:
            opset = next(o.version for o in graph_model.opset_import if o.domain in ("", "ai.onnx"))
            _lower_weights(graph_model.graph, dynamic, weight_only, opset, v3=v3, external=external)
        if halves:
            _half(graph_model, halves, fold_literals=not v3)

    propagation = None
    if v3 and cfg.get("quantization_parameters", {}).get("propagate_domains"):
        propagation = {names[i]: (decisions[i]["use"], profile.get("activation", {}).get("dtype", "int8"))
                       for i, profile in static.items() if not decisions[i]["locked"]}
        report["domain_propagation"] = {"relu6": 0, "relu": 0, "residual": 0, "actions": []}
    if not static_regions:
        lower_nonstatic(model)
        return model

    from .static_region import convert_static_regions, progressive_regions

    report["calibration_source"] = cfg.get("calibration_parameters", {}).get("source", "reference")
    if report["calibration_source"] == "progressive":
        # Preserve FP32 interfaces on every edge into PPQ. Prefix extraction then sees
        # already-realized dynamic and FP16 predecessors as well as converted static groups.
        lower_nonstatic(model)
        groups = [{names[i]: i for i in region} for region in static_regions]
        return progressive_regions(model, groups, {names[i]: p for i, p in static.items()}, cfg, report,
                                   region_cache=region_cache, propagation=propagation)
    model = convert_static_regions(model, static_regions, static, cfg, report=report, region_cache=region_cache,
                                   propagation=propagation)
    lower_nonstatic(model)
    return model


def apply_plan(source, plan, cfg, *, region_cache=None, external=None):
    v3 = plan.get("schema_version") == 3
    target = plan["target_opset"] if v3 else cfg.get("model_parameters", {}).get("opset")
    model = _normalized(source, plan, target)
    names = [n.name for n in model.graph.node]
    decisions = plan["nodes"]
    report = {"plan_digest": plan["digest"], "regions": [], "planned_coverage": plan["coverage"],
              "runtime_precision": "unverified"}
    if v3:
        report.update(schema_version=3, modes=plan["modes"], target_opset=target)
    else:
        report["int8_mode"] = plan["int8_mode"]
    if cfg.get("quantization_parameters", {}).get("analysis_enable"):
        report["analysis"] = {"state": "pending", "reason": "Run xslim analyze with explicit evaluation inputs"}
    model = _materialize(model, names, plan, cfg, report, region_cache if v3 else None, external)
    if "domain_propagation" in report:
        from .domain_propagation import record_actions

        record_actions(report["domain_propagation"], report["regions"])
    by_name = {n.name: n for n in model.graph.node}
    if v3:
        from .precision_v3 import source_opset

        preserve = cfg.get("model_parameters", {}).get("domain_policy") == "preserve"
        if source_opset(model, preserve=preserve) != target:
            raise ValueError("Unexpected output opset")
        # Standard nodes have been verified. Drop unused imports from source exporters.
        for i in reversed(range(len(model.opset_import))):
            if not preserve and model.opset_import[i].domain not in ("", "ai.onnx"):
                del model.opset_import[i]
        report["calibration_used"] = bool(plan["static_regions"])
    if v3 or plan.get("int8_mode") == "dynamic":
        # The original name identifies the integer dot, not its possibly shared activation producer.
        for src, name in zip(source.graph.node, names, strict=True):
            node = by_name[name]
            if src.HasField("doc_string"):
                node.doc_string = src.doc_string
            del node.metadata_props[:]
            node.metadata_props.extend(src.metadata_props)
    if model.graph.input != source.graph.input or model.graph.output != source.graph.output:
        raise ValueError("Conversion changed public I/O")
    if external is None:
        onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    types = value_types(inferred)
    for name, decision in zip(names, decisions):
        if decision["precision"] == "fp16" and not any(types.get(x) == T.FLOAT16 for x in by_name[name].input):
            raise ValueError(f"FP16 plan was not realized for {name}")
    report["realized"] = [{"id": d["id"], "node": name, "op_type": by_name[name].op_type,
                           "inputs": [T.DataType.Name(types.get(x, 0)) for x in by_name[name].input],
                           "outputs": [T.DataType.Name(types.get(x, 0)) for x in by_name[name].output]}
                          for name, d in zip(names, decisions)]
    report["op_counts"] = dict(Counter(n.op_type for n in model.graph.node))
    if v3:
        _verify_realization(source, model, decisions, report, types, by_name, external=external)
        # A Constant may also be a public output or feed an untouched consumer.
        used = {v for n in model.graph.node for v in n.input} | {v.name for v in model.graph.output}
        replaced = {src.input[1] for src, item in zip(source.graph.node, report["realized"]) if "codes" in item}
        dead = {n.output[0] for n in model.graph.node if n.op_type == "Constant" and n.domain in ("", "ai.onnx")
                and n.output[0] in replaced and n.output[0] not in used}
        if dead:
            for item in report["realized"]:
                if set(item["output_values"]) & dead:
                    item.update(nodes=[], folded=True)
            for i in reversed(range(len(model.graph.node))):
                if any(v in dead for v in model.graph.node[i].output):
                    del model.graph.node[i]
            for i in reversed(range(len(model.graph.value_info))):
                if model.graph.value_info[i].name in dead:
                    del model.graph.value_info[i]
            report["op_counts"] = dict(Counter(n.op_type for n in model.graph.node))
            report["model_bytes"] = model.ByteSize()
            if external is None:
                onnx.checker.check_model(model, full_check=True)
    return model, report


def _static_evidence(src, node, profile, item, producers, static, weights, source_weights):
    """The PPQ view has been spliced and redundant pairs removed. Check every remaining consumer."""
    from .precision_v3 import WEIGHT_OPS

    from .static_region import check_domain_node, INTEGER_DOMAIN_OPS

    if check_domain_node(src, node, profile, item, producers, static, weights):
        return
    dense = node.op_type in WEIGHT_OPS
    integer_bias = profile.get("bias", {}).get("dtype") == "int32"
    if integer_bias and (len(node.input) < 3 or not node.input[2]):
        raise ValueError(f"Missing static INT32 bias at {node.name}")
    for slot, value in enumerate(node.input):
        if not value or (dense and slot == 2 and not integer_bias):
            continue
        dq = producers.get(value)
        if dq is not None and dq.name in static and (not dense or slot == 0):
            # For example a MatMul + Relu fusion can place its Q/DQ after the activation.
            continue
        if dq is None or dq.op_type != "DequantizeLinear":
            raise ValueError(f"Missing static Q/DQ at {node.name} input {slot}")
        item["nodes"].append(dq.name)
        if dense and slot == 1:
            if dq.input[0] not in weights or weights[dq.input[0]].data_type != T.INT8:
                raise ValueError(f"Missing static INT8 weight at {node.name}")
            if src.op_type == "Gemm" and src.input[1] in source_weights:
                def logical_shape(op, tensor):
                    dims = list(tensor.dims)
                    return dims[::-1] if any(a.name == "transB" and a.i for a in op.attribute) else dims

                if logical_shape(src, source_weights[src.input[1]]) != logical_shape(node, weights[dq.input[0]]):
                    raise ValueError(f"Static Gemm logical dimensions changed at {node.name}")
            scale = weights[dq.input[1]]
            axis = next((a.i for a in dq.attribute if a.name == "axis"), 1) if scale.dims else None
            granularity = profile.get("weight", {}).get("granularity")
            if granularity is not None:
                # PPQ can normalize Gemm B[K,N] to B[N,K] with transB=1.
                expected = _weight_axis(node, profile)
                if expected is not None and src.op_type == "MatMul":
                    expected = len(weights[dq.input[0]].dims) - 1
                if axis != expected:
                    raise ValueError(f"Incorrect static weight axis at {node.name}: expected {expected}, got {axis}")
            item.update(codes=dq.input[0], scale=dq.input[1], axis=axis)
        elif dense and slot == 2:
            if (dq.input[0] not in weights or weights[dq.input[0]].data_type != T.INT32 or
                    len(dq.input) != 3 or dq.input[2] not in weights or weights[dq.input[2]].data_type != T.INT32 or
                    np.any(numpy_helper.to_array(weights[dq.input[2]]) != 0)):
                raise ValueError(f"Invalid static INT32 bias encoding at {node.name}")
            item.update(bias_codes=dq.input[0], bias_scale=dq.input[1])
        elif dq.input[0] not in weights:
            q = producers.get(dq.input[0])
            if q is None or not (q.op_type == "QuantizeLinear" or (q.op_type in INTEGER_DOMAIN_OPS and q.name in static)):
                raise ValueError(f"Missing static activation at {node.name} input {slot}")
            item["nodes"].append(q.name)
    for value in src.output:
        dq = producers.get(value)
        if dq is not None and dq.op_type == "DequantizeLinear":
            item["nodes"].extend([producers[dq.input[0]].name, dq.name])


def _verify_tensor(node, x, y, producers, weights, types, uses, *, safe=False):
    """Check the per-tensor DQL chain and sole consumers required for fusion."""
    if node.op_type != "MatMulInteger" or len(node.input) != 3:
        raise ValueError(f"Missing MatMulInteger for {node.name}")
    dql = producers.get(node.input[0])
    scaled = producers.get(y)
    if dql is None or dql.op_type != "DynamicQuantizeLinear" or scaled is None or scaled.op_type != "Mul":
        raise ValueError(f"Missing dynamic activation or rescaling at {node.name}")
    cast, product = (producers.get(value) for value in scaled.input)
    scale, extra = dql.output[1], []
    if safe:
        half = producers.get(dql.input[0])
        twice = producers.get(product.input[0]) if product else None
        for op, operand, constant in ((half, x, .5), (twice, scale, 2.)):
            if (op is None or op.op_type != "Mul" or op.input[0] != operand or op.input[1] not in weights or
                    not np.array_equal(numpy_helper.to_array(weights[op.input[1]]), np.float32(constant))):
                raise ValueError(f"Missing safe range scaling for {node.name}")
            extra.append(op.name)
        x, scale = half.output[0], twice.output[0]
    if (dql.input[0] != x or list(node.input[::2]) != list(dql.output[::2]) or types[node.output[0]] != T.INT32 or
            cast is None or cast.op_type != "Cast" or cast.input[0] != node.output[0] or types[cast.output[0]] != T.FLOAT or
            product is None or product.op_type != "Mul" or product.input[0] != scale or
            node.input[1] not in weights or product.input[1] not in weights or
            uses[node.output[0]] != 1 or uses[cast.output[0]] != 1):
        raise ValueError(f"Dynamic INT8 plan was not realized for {node.name}")
    return {"nodes": extra + [op.name for op in (dql, node, cast, product, scaled)],
            "codes": node.input[1], "scale": product.input[1], "activation_scale": scale,
            "activation_zero_point": dql.output[2]}


def _verify_realization(source, model, decisions, report, types, by_name, *, external=None):
    producers = {x: n for n in model.graph.node for x in n.output if x}
    weights = {w.name: w for w in model.graph.initializer}
    uses = Counter(x for n in model.graph.node for x in n.input)
    uses.update(out.name for out in model.graph.output)
    source_names = {item["node"] for item in report["realized"]}
    source_weights = fixed_weights(source.graph, include_literals=True)
    source_shapes = {k: list(w.dims) for k, w in source_weights.items()}
    transposes = {n.input[0]: n for n in model.graph.node if n.op_type == "Transpose" and n.name not in source_names}
    static = {item["node"] for item, d in zip(report["realized"], decisions) if d["precision"] == "static_int8"}
    folds = {a["node"]: a for a in report.get("domain_propagation", {}).get("actions", []) if a["kind"] != "residual"}
    for src, decision, item in zip(source.graph.node, decisions, report["realized"], strict=True):
        n = by_name[item["node"]]
        mode = decision["precision"]
        profile = decision["profile"]
        item.update(precision=mode, source_op_type=src.op_type, use=decision["use"], input_values=list(n.input),
                    output_values=list(n.output), nodes=[n.name])
        if mode == "dynamic_int8":
            granularity = profile.get("activation", {}).get("granularity", "per_tensor")
            item["activation_granularity"] = granularity
            x, y, before, after = src.input[0], src.output[0], [], []
            if src.op_type == "Gemm":
                from .dynamic_gemm import verify_gemm

                x, y, before, after = verify_gemm(src, producers, weights, transposes)
            verify = _verify_tensor
            if granularity == "per_token":
                from .dynamic_token import verify_token

                verify = verify_token
            context = {"external": external} if external is not None and granularity == "per_token" else {}
            if profile.get("activation", {}).get("safe_range"):
                context["safe"] = item["safe_range"] = True
            item.update(verify(n, x, y, producers, weights, types, uses, **context))
            item["nodes"] = before + item["nodes"] + after
        elif mode == "weight_only_int8":
            dq = producers.get(n.input[1])
            if (dq is None or dq.op_type != "DequantizeLinear" or n.op_type != src.op_type or
                    types[n.input[0]] != T.FLOAT or n.input[0] != src.input[0] or
                    next((a.i for a in dq.attribute if a.name == "axis"), None) != _weight_axis(src, profile)):
                raise ValueError(f"Weight-only INT8 plan was not realized for {n.name}")
            item.update(nodes=[dq.name, n.name], codes=dq.input[0], scale=dq.input[1])
        elif mode == "static_int8":
            if n.name in folds:
                from .domain_propagation import verify_saturation

                verify_saturation(folds[n.name], src, n, item, profile, producers, weights)
            else:
                _static_evidence(src, n, profile, item, producers, static, weights, source_weights)
        elif mode == "fp16":
            if any(types.get(x) in (None, T.FLOAT) for x in (*n.input, *n.output) if x):
                raise ValueError(f"Unconverted FP16 data port at {n.name}")
            for value in (*n.input, *src.output):
                producer = producers.get(value)
                if producer is not None and producer.op_type == "Cast":
                    item["nodes"].append(producer.name)
        if mode in ("dynamic_int8", "weight_only_int8"):
            codes, scales = weights[item["codes"]], weights[item["scale"]]
            axis = _weight_axis(src, profile)
            expected = [] if axis is None else [codes.dims[axis]]
            logical_shape = source_shapes[src.input[1]]
            if mode == "dynamic_int8" and src.op_type == "Gemm" and any(a.name == "transB" and a.i for a in src.attribute):
                logical_shape = logical_shape[::-1]
            if list(codes.dims) != logical_shape:
                raise ValueError(f"Invalid stored weight shape at {n.name}")
            if codes.data_type != T.INT8 or scales.data_type != T.FLOAT or list(scales.dims) != expected:
                raise ValueError(f"Invalid weight encoding at {n.name}")
            item["axis"] = axis
        item["nodes"] = list(dict.fromkeys(item["nodes"]))
    # Storage is a physical count. Two projections may share both codes and scales.
    encoded = {item["codes"] for item in report["realized"] if "codes" in item}
    original = {src.input[1] for src, item in zip(source.graph.node, report["realized"]) if "codes" in item}
    elements = {k: prod(source_weights[k].dims) for k in original}
    report["storage"] = {"source_fp32_weight_bytes": 4 * sum(elements.values()),
                         "retained_fp32_weight_bytes": 4 * sum(size for name, size in elements.items() if name in weights),
                         "int8_code_bytes": sum(prod(weights[name].dims) for name in encoded),
                         "int8_code_tensors": len(encoded)}
    report["realized_coverage"] = dict(Counter(item["precision"] for item in report["realized"]))
    report["model_bytes"] = model.ByteSize()
    report["source_bytes"] = source.ByteSize()


def _paths(cfg, source, output):
    params = cfg["model_parameters"]
    root = Path(params.get("working_dir", Path(source).parent if isinstance(source, (str, Path)) else "."))
    stem = Path(source).stem if isinstance(source, (str, Path)) else "model"
    prefix = params.get("output_prefix", stem + ".q")
    if output is None:
        return root / (prefix + ".onnx")
    path = Path(output)
    return path / (prefix + ".onnx") if path.is_dir() or path.suffix != ".onnx" else path


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()


def write_json(path, data):
    atomic_write(path, json_bytes(data))


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _analysis(m, result, cfg, report):
    from itertools import islice
    from .graphwise import graphwise, render_markdown
    from .static_region import _backend_calibration, _source_batches
    from .xslim_setting import XSlimSettingFactory

    cal = cfg["calibration_parameters"]
    settings = XSlimSettingFactory.from_json({"calibration_parameters": _backend_calibration(cal)})
    feeds = _source_batches(m, settings, cal["input_parameters"], broadcast_single=cal.get("broadcast_single", False))
    metrics = graphwise(m, result, feeds=islice(feeds, 16), report=report)
    return metrics, render_markdown(metrics).encode()


def convert_model(config, source=None, output=None, *, opset=None, config_path=None):
    cfg = read_config(config, opset=opset)
    if source is None:
        source = cfg["model_parameters"].get("onnx_model")
    path = _paths(cfg, source, output)
    plan_file, report_file = (path.with_suffix(f".{kind}.json") for kind in ("plan", "report"))
    config_path = config_path or config
    guard_outputs(source, [path, plan_file, report_file], config=config_path)
    from .precision import _load_for_planning

    m, large = _load_for_planning(source)
    plan = plan_model(source if large else m, cfg)
    if plan["static_regions"]:
        guard_calibration(cfg, [path, plan_file, report_file, path.with_suffix(".analysis.md")])
    with external_weights(source, path) if large else nullcontext() as external:
        result, report = apply_plan(m, plan, cfg, external=external)
        attachments = {plan_file: json_bytes(plan)}
        if report.get("analysis") and report.get("calibration_used"):
            analysis_file = path.with_suffix(".analysis.md")
            metrics, attachments[analysis_file] = _analysis(m, result, cfg, report)
            report["analysis"] = {"state": "complete", "source": "calibration", "file": analysis_file.name,
                                  "metrics": metrics}
        if large:
            report["size_scope"] = "protobuf_only"
        attachments[report_file] = json_bytes(report)
        saved = save_model(result, path, source=source, config=config_path, attachments=attachments,
                           external_data=cfg["model_parameters"].get("external_data", "auto"), external=external)
    return read_header(path) if large else result, dict(saved, plan=str(plan_file), report=str(report_file),
                                                       digest=plan["digest"], runtime_precision="unverified")
