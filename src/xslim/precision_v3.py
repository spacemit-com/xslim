"""Consumer-level constraints for the standard ONNX backend. No runtime or PPQ import."""
from collections import Counter
from math import isfinite, prod

import onnx
from onnx import TensorProto as T

from .static_region import validate_static_profile

DEFAULT_OPSET = 26
MAX_TARGET_OPSET = 26
MIN_INT8_OPSET = 13
MIN_TOKEN_OPSET = 14  # Reshape.allowzero preserves empty dimensions at every rank.
QUANT_MODES = ("static_int8", "dynamic_int8", "weight_only_int8")
FLOAT_MODES = ("fp32", "fp16", "preserve")
WEIGHT_OPS = frozenset({"Conv", "ConvTranspose", "Gemm", "MatMul"})


def make_onnx_model(graph, *, opset=DEFAULT_OPSET, **kwargs):
    """Construct a new standard model without inheriting the ONNX package's preview opset."""
    if type(opset) is not int or not 1 <= opset <= MAX_TARGET_OPSET:
        raise ValueError("OPSET: unsupported target version")
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", opset)], **kwargs)


def source_opset(model, *, preserve=False):
    versions = [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]
    if len(versions) != 1 or versions[0] < 1:
        raise ValueError("OPSET: expected one valid source ai.onnx import")
    if not 0 < model.ir_version <= 13:
        raise ValueError(f"UNSUPPORTED_IR: {model.ir_version}")
    for node in model.graph.node:
        if not preserve and node.domain not in ("", "ai.onnx"):
            raise ValueError(f"UNSUPPORTED_DOMAIN: {node.domain}::{node.op_type} at {node.name}")
        if not preserve and any(a.type in (a.GRAPH, a.GRAPHS) for a in node.attribute):
            raise ValueError("UNSUPPORTED_REGION: nested graphs require capture analysis")
    if (model.functions and not preserve) or model.training_info or model.graph.sparse_initializer:
        raise ValueError("UNSUPPORTED_REGION: expand local functions, training graphs or sparse initializers first")
    return versions[0]


def target_opset(source, requested, modes, per_token=False):
    minimum = MIN_INT8_OPSET if set(modes).intersection(QUANT_MODES) else 1
    if per_token:
        minimum = MIN_TOKEN_OPSET
    target = max(source, minimum) if requested is None else requested
    if not minimum <= target <= MAX_TARGET_OPSET:
        raise ValueError(f"OPSET: requested {target}, supported range for this plan is {minimum}..{MAX_TARGET_OPSET}")
    return target


def dynamic_supported(node, types, shapes, constants, max_k):
    """Validate the logical M×K and K×N operands before generating integer storage."""
    if node.op_type not in ("MatMul", "Gemm") or len(node.input) < 2:
        return False
    a, b = node.input[:2]
    if b not in constants or any(types.get(x) != T.FLOAT for x in (*node.input, *node.output) if x):
        return False
    dims = constants[b].dims
    if len(dims) != 2 or min(dims) < 1:
        return False
    if node.op_type == "MatMul" and (node.attribute or len(node.input) != 2):
        return False
    if len(node.input) > 3 or len(node.output) != 1:
        return False
    kinds = {"alpha": onnx.AttributeProto.FLOAT, "beta": onnx.AttributeProto.FLOAT,
             "transA": onnx.AttributeProto.INT, "transB": onnx.AttributeProto.INT}
    attrs = {}
    for attr in node.attribute:
        if kinds.get(attr.name) != attr.type or attr.name in attrs:
            return False
        attrs[attr.name] = onnx.helper.get_attribute_value(attr)
    if any(attrs.get(key, 0) not in (0, 1) for key in ("transA", "transB")):
        return False
    if not all(isfinite(attrs.get(key, 1.)) for key in ("alpha", "beta")):
        return False
    k, n = reversed(dims) if attrs.get("transB") else dims
    if k > max_k:
        return False
    shape = shapes.get(a)
    if node.op_type == "Gemm":
        if shape is not None and len(shape) != 2:
            return False
        if shape and attrs.get("transA"):
            shape = shape[::-1]
        if len(node.input) == 3 and node.input[2]:
            # ONNX Gemm only permits unidirectional broadcasting from C into [M, N].
            bias = shapes.get(node.input[2])
            if bias is not None:
                target = [shape[0] if shape else None, n]
                if len(bias) > 2 or any(isinstance(d, int) and isinstance(t, int) and d not in (1, t)
                                        for d, t in zip(reversed(bias), reversed(target))):
                    return False
    return shape is None or bool(shape) and (not isinstance(shape[-1], int) or shape[-1] == k)


def _applicable(node, spec, choices, types, constants, overridable):
    mode = spec["mode"]
    if mode in FLOAT_MODES:
        if mode == "fp32" and any(types.get(x) in (T.FLOAT16, T.BFLOAT16, T.DOUBLE) for x in (*node.input, *node.output)):
            return False
        return mode == "preserve" or mode in choices["none"]
    if node.domain not in ("", "ai.onnx"):
        return False
    if mode == "static_int8":
        if "int8" not in choices["static"]:
            return False
        validate_static_profile(node, dict(spec, mode="int8"), constants, overridable, v3=True)
        return True
    if mode == "dynamic_int8":
        return choices["dynamic"]
    if node.op_type not in WEIGHT_OPS or len(node.input) < 2 or node.input[1] not in constants:
        return False
    if any(types.get(x) != T.FLOAT for x in (*node.input, *node.output) if x):
        return False
    weight = constants[node.input[1]]
    if node.op_type == "ConvTranspose" and any(a.name == "group" and a.i != 1 for a in node.attribute):
        return False
    rank = len(weight.dims)
    return prod(weight.dims) > 0 and (rank == 2 if node.op_type in ("MatMul", "Gemm") else rank >= 3)


def resolve(node, policy, matches, choices, types, constants, overridable):
    specs = {t: {"mode": t} for t in FLOAT_MODES}
    specs.update(policy.get("profiles", {}))
    allowed = set()
    reasons = {}
    for token, profile in specs.items():
        try:
            if _applicable(node, profile, choices, types, constants, overridable):
                allowed.add(token)
            else:
                reasons[token] = "operator, shape, dtype or constant requirement not met"
        except ValueError as exc:
            reasons[token] = str(exc)
    for _, rule in matches:
        if "allowed" in rule:
            allowed.intersection_update(rule["allowed"])
    locked = any(rule.get("locked") for _, rule in matches)
    fallback = None
    if matches:
        rank = max(p for p, _ in matches)
        winners = [r for p, r in matches if p == rank or r.get("locked")]
        token = winners[0]["use"]
        sources = sorted(r["id"] for r in winners)
        if any(specs[r["use"]] != specs[token] for r in winners):
            raise ValueError(f"LOCK_CONFLICT: {node.name} has conflicting rules {sources}")
        if token not in allowed:
            if token in reasons:
                raise ValueError(f"UNSUPPORTED: {node.name} {sources} {token}: {reasons[token]}")
            raise ValueError(f"LOCK_CONFLICT: {node.name} {sources}, allowed: {sorted(allowed)}")
    elif choices["none"] == ["preserve"] or node.domain not in ("", "ai.onnx"):
        token, sources, locked = "preserve", [], True
    else:
        sources = []
        scope = policy.get("static_scope")
        protected = ((scope == "dense" and node.op_type not in WEIGHT_OPS) or
                     (scope == "balanced" and node.op_type in {"Add", "Mul", "Sub", "Sigmoid"}
                      and not any(x in constants for x in node.input)))
        token = next((p for p in [policy["default"], *policy.get("fallback", [])]
                      if p in allowed and not (protected and specs[p]["mode"] == "static_int8")), None)
        if not token:
            raise ValueError(f"UNSUPPORTED: default for {node.name or node.op_type}, available: {sorted(allowed)}")
        if token != policy["default"]:
            fallback = policy["default"]
    return {"precision": specs[token]["mode"], "use": token, "profile": specs[token],
            "rules": sources, "locked": locked, "allowed": [token] if locked else sorted(allowed),
            "fallback_from": fallback, "rejected": reasons}


def describe_plan(decisions, regions, types, constants, source, cfg):
    counts = Counter(n["precision"] for n in decisions)
    modes = sorted(counts)
    by_index = {i: r for r, indices in enumerate(regions) for i in indices}
    producer = {x: i for i, n in enumerate(decisions) for x in n["outputs"] if x}
    dependencies = [set() for _ in regions]
    ancestry = []
    boundaries = []
    weights = {mode: set() for mode in QUANT_MODES}
    for i, node in enumerate(decisions):
        mode = node["precision"]
        region = by_index.get(i)
        incoming = set()
        for slot, name in enumerate(node["inputs"]):
            prev = producer.get(name)
            if prev is not None:
                incoming.update(ancestry[prev])
            if not name or types.get(name) != T.FLOAT:
                continue
            weight = slot == 1 and node["op_type"] in WEIGHT_OPS and name in constants
            if weight and mode in weights:
                weights[mode].add(name)
            if mode in ("fp32", "preserve") or (mode == "weight_only_int8" and not weight):
                continue
            if region is not None and by_index.get(prev) == region:
                continue
            boundaries.append({"tensor": name, "consumer": node["id"], "slot": slot, "use": node["use"],
                               "role": "weight" if weight else "data"})
        if region is not None:
            dependencies[region].update(incoming - {region})
            incoming = {region}
        ancestry.append(incoming)
    calibration = bool(regions)
    total = sum(n["conv_weight_elements"] for n in decisions)
    covered = sum(n["conv_weight_elements"] for n in decisions if n["precision"] == "static_int8")
    quantized = sum(counts[m] for m in QUANT_MODES)
    policy = cfg["precision_policy"]
    requested = {policy["default"], *policy.get("fallback", []), *(r["use"] for r in policy.get("rules", []))}
    empty = not quantized and requested.intersection(policy.get("profiles", {}))
    granularity = Counter(n["profile"]["activation"]["granularity"] for n in decisions
                          if n["precision"] == "dynamic_int8")
    return {
        "schema_version": 3, "modes": modes, "source_opset": source,
        "target_opset": target_opset(source, cfg["model_parameters"].get("opset"), modes, "per_token" in granularity),
        "dynamic_activations": dict(granularity),
        "static_regions": regions, "region_dependencies": [sorted(v) for v in dependencies],
        "calibration_required": calibration, "boundaries": boundaries,
        "coverage": {**{mode: counts[mode] for mode in (*QUANT_MODES, *FLOAT_MODES)},
                     "int8_nodes": quantized - counts["weight_only_int8"], "conv_weight_elements": total,
                     "int8_conv_weight_elements": covered, "conv_weight_fraction": covered / total if total else None,
                     "status": "no_int8_target" if empty else "planned",
                     "weight_elements": {m: sum(prod(constants[w].dims) for w in names)
                                         for m, names in weights.items()}},
    }
