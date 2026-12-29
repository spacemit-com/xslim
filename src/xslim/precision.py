"""Read-only inspection and deterministic planning on original ONNX node identities."""
import hashlib
import json
from math import prod
from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

import onnx
from onnx import TensorProto as T

from .policy import read_config
from .static_region import STATIC_OPS, validate_static_profile

# Only operators for which the exporter understands *all* floating data ports.
# Index/mask/shape ports keep their original types. Mixed float contracts (e.g.
# Resize and LayerNormalization with auxiliary outputs) need separate handling.
HALF_OPS = frozenset("""
    Abs Add AveragePool BatchNormalization Clip Concat Conv ConvTranspose Div Elu Erf Expand Flatten
    Gather GatherElements GatherND Gelu Gemm GlobalAveragePool GlobalMaxPool HardSigmoid HardSwish
    Identity InstanceNormalization LeakyRelu Log MatMul Max MaxPool Min Mul Neg Pad Pow PRelu
    ReduceMax ReduceMean ReduceMin ReduceSum Relu Reshape Sigmoid Slice Softmax Split Sqrt
    Squeeze Sub Tanh Tile Transpose Unsqueeze Where
""".split())
# A uint8 activation can be 255 away from its zero-point. The symmetric
# signed weight range is [-127, 127], and MatMulInteger accumulates in int32.
MAX_DYNAMIC_K = (2**31 - 1) // (255 * 127)
QUANTIZED = frozenset("QuantizeLinear DequantizeLinear DynamicQuantizeLinear MatMulInteger ConvInteger "
                      "DynamicQuantizeMatMul DynamicQuantizeLSTM QAttention".split())


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def policy_digest(cfg):
    """An explicit opset constrains future edits even when it equals today's source version."""
    settings = {k: v for k, v in cfg.items() if k != "model_parameters"}
    return digest([settings, cfg.get("model_parameters", {}).get("opset")])


def read_model(source):
    if isinstance(source, onnx.ModelProto):
        m = source
    elif isinstance(source, (str, Path)):
        m = onnx.load(str(source))
    else:
        raise ValueError("MISSING_INPUTS: supply an ONNX model")
    if m.ByteSize() >= 2_000_000_000:
        raise ValueError("UNSUPPORTED_MODEL: v2 in-memory planning requires a model below 2 GB")
    return m


def value_types(model):
    types = {t.name: t.type.tensor_type.elem_type for t in (
        *model.graph.input, *model.graph.value_info, *model.graph.output)}
    types.update({w.name: w.data_type for w in model.graph.initializer})
    return types


def _describe(t):
    tt = t.type.tensor_type
    shape = [getattr(d, d.WhichOneof("value")) if d.WhichOneof("value") else None for d in tt.shape.dim]
    return {"name": t.name, "dtype": T.DataType.Name(tt.elem_type).lower(),
            "shape": shape if tt.HasField("shape") else None}


def inspect_model(source):
    from .structure import inspect_structure

    m = read_model(source)
    identity = hashlib.sha256(m.SerializeToString(deterministic=True)).hexdigest()
    weights = {w.name for w in m.graph.initializer}
    inputs = {v.name for v in m.graph.input}
    fixed = {w.name: prod(w.dims) for w in m.graph.initializer
             if w.name not in inputs and w.data_type == T.FLOAT and len(w.dims) >= 3}
    return {
        "fingerprint": identity, "opsets": {o.domain: o.version for o in m.opset_import},
        "inputs": [_describe(t) for t in m.graph.input if t.name not in weights],
        "outputs": [_describe(t) for t in m.graph.output],
        "overridable_initializers": [t.name for t in m.graph.input if t.name in weights],
        "nodes": [{"id": f"n_{identity[:16]}_{i}", "name": n.name, "op_type": n.op_type,
                   "domain": n.domain, "inputs": list(n.input), "outputs": list(n.output),
                   "conv_weight_elements": fixed.get(n.input[1], 0)
                   if n.op_type == "Conv" and n.domain in ("", "ai.onnx") and len(n.input) >= 2 else 0}
                  for i, n in enumerate(m.graph.node)],
        "structure": inspect_structure(m),
    }


def _closure(seeds, edges):
    seen = set(seeds)
    queue = list(seen)
    while queue:
        for v in edges[queue.pop()]:
            if v not in seen:
                seen.add(v)
                queue.append(v)
    return seen


def _edges(nodes):
    parents = [set() for _ in nodes]
    children = [set() for _ in nodes]
    source = {name: i for i, n in enumerate(nodes) for name in n.output if name}
    for i, node in enumerate(nodes):
        for name in node.input:
            if name in source:
                j = source[name]
                if j >= i:
                    raise ValueError("ONNX nodes must be in topological order")
                parents[i].add(j)
                children[j].add(i)
    return parents, children


def _partition(indices, parents, children):
    """Contract connected static groups only if the quotient graph remains a DAG."""
    eligible = set(indices)
    groups = {i: [i] for i in indices}
    # Contraction of u -> v creates a cycle iff another path u -> ... -> v exists.
    # Keep non-static vertices in the reachability check, including residual arms.
    for u in indices:
        if u not in groups:
            continue
        while True:
            for v in sorted(children[u] & eligible):
                if len(parents[v]) > 1 and len(children[u]) > 1:
                    if v in _closure(children[u] - {v}, children):
                        continue
                groups[u].extend(groups.pop(v))
                eligible.remove(v)
                children[u].remove(v)
                parents[v].remove(u)
                for p in parents[v]:
                    children[p].remove(v)
                    children[p].add(u)
                for c in children[v]:
                    parents[c].remove(v)
                    parents[c].add(u)
                parents[u].update(parents[v])
                children[u].update(children[v])
                break
            else:
                break
    return [sorted(group) for group in groups.values()]


def _attribute(node, key):
    for attr in node.attribute:
        if attr.name == key:
            value = onnx.helper.get_attribute_value(attr)
            return value.decode("utf-8") if isinstance(value, bytes) else value
    return None


def _match(rule, nodes, ids, names, constants, parents, children):
    def find(name):
        if len(names[name]) > 1:
            raise ValueError(f"AMBIGUOUS: {name!r} has multiple nodes. Use node_id")
        if not names[name]:
            raise ValueError(f"UNMATCHED_RULE: missing node {name!r}")
        return names[name][0]

    m = rule["match"]
    if "node_id" in m:
        return 4, [ids[m["node_id"]]] if m["node_id"] in ids else []
    if "name" in m:
        return 4, [find(m["name"])]
    if "subgraph" in m:
        sg = m["subgraph"]
        starts = {find(n) for n in sg["from"]}
        ends = {find(n) for n in sg["to"]}
        hit = _closure(starts, children) & _closure(ends, parents)
        return 3, sorted(hit) if starts | ends <= hit else []
    kinds = m.get("op_types", [m["op_type"]] if "op_type" in m else [])
    hits = []
    for i, n in enumerate(nodes):
        if kinds and n.op_type not in kinds:
            continue
        if "name_glob" in m and not fnmatchcase(n.name, m["name_glob"]):
            continue
        if not all(j < len(n.input) and n.input[j] in constants for j in m.get("constant_inputs", [])):
            continue
        if not all(_attribute(n, key) == val for key, val in m.get("attributes", {}).items()):
            continue
        hits.append(i)
    return (2 if set(m) - {"op_type", "op_types"} else 1), hits


def _capability(node, types, constants, route):
    # Structural inputs (including Shape and index data) never inherit a float default.
    data_ports = list(node.input) + list(node.output)
    if node.op_type in {"Constant", "Shape", "Size", "Cast", "ConstantOfShape"} or not any(
            types.get(x) == T.FLOAT for x in node.output):
        return ["preserve"]
    choices = ["fp32"]
    if node.domain not in ("", "ai.onnx") or any(types.get(x) in (T.DOUBLE, T.FLOAT16, T.BFLOAT16)
                                                 for x in data_ports):
        return choices
    op = node.op_type
    if op in HALF_OPS and all(types.get(x) for x in data_ports if x):
        if op != "BatchNormalization" or len(node.output) == 1:
            choices.append("fp16")
    if route == "dynamic" and op == "MatMul" and node.input[1] in constants:
        w = constants[node.input[1]]
        if (len(w.dims) == 2 and w.data_type == T.FLOAT and types.get(node.input[0]) == T.FLOAT
                and 0 < w.dims[0] <= MAX_DYNAMIC_K and w.dims[1] > 0):
            choices.append("int8")
    if route == "static" and op in STATIC_OPS and all(types.get(x) == T.FLOAT for x in data_ports if x):
        if op in {"Add", "Mul", "Sub", "Relu"} or node.input[1] in constants:
            choices.append("int8")
    return choices


def _resolve(node, choices, policy, matches, constants, overridable):
    profiles = policy.get("profiles", {})

    def spec(token):
        return profiles.get(token, {"mode": token})

    def validate(candidate):
        if candidate["mode"] != "int8":
            return
        if policy["int8_mode"] == "static":
            validate_static_profile(node, candidate, constants, overridable)
        elif not candidate.get("weight", {}).get("symmetric", True):
            raise ValueError("UNSUPPORTED: dynamic MatMul requires symmetric int8 weights")

    allowed = set(choices)
    for _, rule in matches:
        if "allowed" in rule:
            allowed.intersection_update(rule["allowed"])
    locked = any(rule.get("locked") for _, rule in matches)
    if choices == ["preserve"]:
        return {"mode": "preserve"}, [], True, ["preserve"], None
    if matches:
        highest = max(priority for priority, _ in matches)
        winners = [rule for priority, rule in matches if priority == highest or rule.get("locked")]
        chosen = spec(winners[0]["use"])
        sources = sorted(r["id"] for r in winners)
        if any(spec(r["use"]) != chosen for r in winners):
            raise ValueError(f"LOCK_CONFLICT: {node.name} has conflicting rules {sources}")
        if chosen["mode"] not in allowed:
            code = "UNSUPPORTED" if chosen["mode"] not in choices else "LOCK_CONFLICT"
            raise ValueError(f"{code}: {node.name} {sources}, available: {sorted(allowed)}")
        validate(chosen)
        if locked:
            allowed = {chosen["mode"]}
        return chosen, sources, locked, sorted(allowed), None
    unsupported = None
    for idx, token in enumerate([policy["default"], *policy.get("fallback", [])]):
        chosen = spec(token)
        if chosen["mode"] not in allowed:
            continue
        try:
            validate(chosen)
        except ValueError as exc:
            unsupported = exc
            if token == "int8":
                allowed.remove("int8")
            continue
        return chosen, [], False, sorted(allowed), policy["default"] if idx else None
    if unsupported is not None:
        raise unsupported
    raise ValueError(f"UNSUPPORTED: default for {node.name or node.op_type}, available: {choices}")


def plan_model(source, config):
    """Return an executable decision per source node without running calibration."""
    cfg = read_config(config)
    policy = cfg["precision_policy"]
    v3 = cfg["schema_version"] == 3
    route = None if v3 else policy["int8_mode"]
    m = read_model(source)
    if v3:
        from .precision_v3 import describe_plan, dynamic_supported, resolve, source_opset
        version = source_opset(m)
    nodes = m.graph.node
    for node in nodes:
        if node.domain in ("", "ai.onnx", "com.microsoft") and (
                node.op_type in QUANTIZED or node.op_type.startswith("QLinear")):
            raise ValueError(f"ROUTE_CONFLICT: {node.op_type} requires a floating source")
    profile = inspect_model(m)
    parents, children = _edges(nodes)
    names = defaultdict(list)
    ids = {}
    for i, n in enumerate(nodes):
        names[n.name].append(i)
        ids[profile["nodes"][i]["id"]] = i
    graph_inputs = {x.name for x in m.graph.input}
    constants = {w.name: w for w in m.graph.initializer if w.name not in graph_inputs}
    overridable = graph_inputs.intersection(w.name for w in m.graph.initializer)
    inferred = onnx.shape_inference.infer_shapes(m, check_type=True)
    types = value_types(inferred)
    capabilities = [_capability(n, types, constants, route or "none") for n in nodes]
    if v3:
        shapes = {t.name: _describe(t)["shape"] for t in (*inferred.graph.input, *inferred.graph.value_info)}
        shapes.update({t.name: list(t.dims) for t in inferred.graph.initializer})
    matches = defaultdict(list)
    excluded = {}
    for rule in policy.get("rules", []):
        rank, hit = _match(rule, nodes, ids, names, constants, parents, children)
        if not hit:
            raise ValueError(f"UNMATCHED_RULE: {rule['id']}")
        preserved = [i for i in hit if capabilities[i] == ["preserve"]]
        if v3 and rule["use"] == "preserve":
            preserved = []
        if len(preserved) == len(hit):
            raise ValueError(f"UNSUPPORTED: {rule['id']} matched only protected structural or non-float ports")
        if preserved:
            excluded[rule["id"]] = [profile["nodes"][i]["id"] for i in preserved]
        protected = set(preserved)
        for i in hit:
            if i not in protected:
                matches[i].append((rank, rule))
    decisions = profile["nodes"]
    for i, n in enumerate(nodes):
        choices = capabilities[i]
        if v3:
            routes = {"static": _capability(n, types, constants, "static"),
                      "dynamic": dynamic_supported(n, types, shapes, constants, MAX_DYNAMIC_K)}
            decisions[i].update(resolve(n, policy, matches[i], dict(routes, none=choices), types,
                                        constants, overridable), group_id="g_" + decisions[i]["id"][2:])
            continue
        spec, rules, locked, allowed, fallback = _resolve(n, choices, policy, matches[i], constants, overridable)
        decisions[i].update(precision=spec["mode"], profile=spec, rules=rules, locked=locked,
                            allowed=allowed, fallback_from=fallback, group_id="g_" + decisions[i]["id"][2:])
    if v3:
        indices = [i for i, n in enumerate(decisions) if n["precision"] == "static_int8"]
        regions = _partition(indices, parents, children)
        plan = describe_plan(decisions, regions, types, constants, version, cfg)
        # File placement is not a numerical choice. Bind data and environment at build time.
        plan.update(fingerprint=profile["fingerprint"], nodes=decisions, excluded_structural_nodes=excluded,
                    config_digest=policy_digest(cfg))
        plan["digest"] = digest(plan)
        return plan
    indices = [i for i, n in enumerate(decisions) if route == "static" and n["precision"] == "int8"]
    plan = {"schema_version": 2, "fingerprint": profile["fingerprint"], "int8_mode": route, "nodes": decisions,
            "excluded_structural_nodes": excluded,
            "static_regions": _partition(indices, parents, children), "config_digest": digest(cfg)}
    selected = [n for n in decisions if n["precision"] == "int8"]
    total = sum(n["conv_weight_elements"] for n in decisions)
    covered = sum(n["conv_weight_elements"] for n in selected)
    plan["coverage"] = {
        "int8_nodes": len(selected), "conv_weight_elements": total, "int8_conv_weight_elements": covered,
        "conv_weight_fraction": covered / total if total else None,
        "status": "no_int8_target" if route != "none" and not selected else "planned",
    }
    plan["digest"] = digest(plan)
    return plan
