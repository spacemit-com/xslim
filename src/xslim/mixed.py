"""Apply a v2 plan to an isolated model. Preserve user-visible ONNX ports."""
import copy
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

from .policy import read_config
from .precision import plan_model, read_model, value_types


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


def _dynamic(graph, selected):
    """Explicit integer MatMul, never the legacy weight-only fallback."""
    fresh = _Names(graph)
    weights = {w.name: w for w in graph.initializer}
    rewritten = []
    cached_weights = {}
    activations = {}
    for node in graph.node:
        if node.name not in selected:
            rewritten.append(node)
            continue
        x, w = node.input
        spec = selected[node.name].get("weight", {})
        per_column = spec.get("granularity", "per_channel") == "per_channel"
        if (w, per_column) not in cached_weights:
            array = numpy_helper.to_array(weights[w])
            if not np.isfinite(array).all() or not array.size:
                raise ValueError(f"Invalid dynamic weight: {w}")
            maximum = np.max(np.abs(array), axis=0 if per_column else None)
            scale = np.where(maximum == 0, 1, maximum / np.float32(127)).astype(np.float32)
            if np.any(scale <= 0):
                raise ValueError(f"Unrepresentable dynamic weight scale: {w}")
            integer = np.clip(np.rint(array / scale), -127, 127).astype(np.int8)
            wi, ws = fresh("weight"), fresh("scale")
            graph.initializer.extend([numpy_helper.from_array(integer, wi), numpy_helper.from_array(scale, ws)])
            cached_weights[w, per_column] = (wi, ws)
        wi, ws = cached_weights[w, per_column]
        if x not in activations:
            xi, xs, xz = (fresh(label) for label in ("activation", "scale", "zero_point"))
            rewritten.append(helper.make_node("DynamicQuantizeLinear", [x], [xi, xs, xz], name=fresh("dynamic")))
            activations[x] = (xi, xs, xz)
        xi, xs, xz = activations[x]
        acc, value, factor = (fresh(label) for label in ("acc", "float", "factor"))
        rewritten.extend([
            helper.make_node("MatMulInteger", [xi, wi, xz], [acc], name=node.name),
            helper.make_node("Cast", [acc], [value], to=T.FLOAT, name=fresh("cast")),
            helper.make_node("Mul", [xs, ws], [factor], name=fresh("scale_product")),
            helper.make_node("Mul", [value, factor], list(node.output), name=fresh("rescale")),
        ])
    del graph.node[:]
    graph.node.extend(rewritten)
    _prune(graph, {w for w, _ in cached_weights})


def _half(model, selected):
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
        # A private literal such as a Clip bound can be stored in its only
        # consumer dtype. Retain public, shared and rounded constants verbatim.
        if (n.op_type == "Constant" and n.domain in ("", "ai.onnx") and len(n.output) == 1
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
                    if np.any(np.isfinite(src) & (np.abs(src) > np.finfo(np.float16).max)):
                        raise ValueError(f"FP16 constant outside representable range: {x}")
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


def apply_plan(source, plan, cfg):
    model = _normalized(source, plan, cfg.get("model_parameters", {}).get("opset"))
    names = [n.name for n in model.graph.node]
    decisions = plan["nodes"]
    halves = {names[i] for i, d in enumerate(decisions) if d["precision"] == "fp16"}
    profiles = {i: d["profile"] for i, d in enumerate(decisions) if d["precision"] == "int8"}
    report = {"plan_digest": plan["digest"], "int8_mode": plan["int8_mode"],
              "regions": [], "planned_coverage": plan["coverage"], "runtime_precision": "unverified"}
    if cfg.get("quantization_parameters", {}).get("analysis_enable"):
        report["analysis"] = {"state": "pending", "reason": "Run xslim analyze with explicit evaluation inputs"}
    if any(a.type in (a.GRAPH, a.GRAPHS) for n in model.graph.node for a in n.attribute) and (halves or profiles):
        raise ValueError("UNSUPPORTED_REGION: nested graph captures require explicit boundary analysis")
    if plan["static_regions"]:
        from .static_region import convert_static_regions, progressive_regions

        report["calibration_source"] = cfg.get("calibration_parameters", {}).get("source", "reference")
        if report["calibration_source"] == "progressive":
            if halves:
                _half(model, halves)
            groups = [{names[i]: i for i in region} for region in plan["static_regions"]]
            model = progressive_regions(model, groups, {names[i]: p for i, p in profiles.items()}, cfg, report)
        else:
            model = convert_static_regions(model, plan["static_regions"], profiles, cfg, report=report)
    elif profiles:
        _dynamic(model.graph, {names[i]: p for i, p in profiles.items()})
    if halves and report.get("calibration_source") != "progressive":
        _half(model, halves)
    if model.graph.input != source.graph.input or model.graph.output != source.graph.output:
        raise ValueError("Conversion changed public I/O")
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    types = value_types(inferred)
    by_name = {n.name: n for n in model.graph.node}
    for name in halves:
        if name not in by_name or not any(types.get(x) == T.FLOAT16 for x in by_name[name].input):
            raise ValueError(f"FP16 plan was not realized for {name}")
    report["realized"] = [{"id": d["id"], "node": name, "op_type": by_name[name].op_type,
                           "inputs": [T.DataType.Name(types.get(x, 0)) for x in by_name[name].input],
                           "outputs": [T.DataType.Name(types.get(x, 0)) for x in by_name[name].output]}
                          for name, d in zip(names, decisions)]
    report["op_counts"] = dict(Counter(n.op_type for n in model.graph.node))
    return model, report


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
    atomic_write(path, (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def convert_model(config, source=None, output=None):
    cfg = read_config(config)
    if source is None:
        source = cfg["model_parameters"].get("onnx_model")
    path = _paths(cfg, source, output)
    attachments = [path.with_suffix(f".{kind}.json") for kind in ("plan", "report")]
    protected = [Path(config)] if isinstance(config, (str, Path)) else []
    if isinstance(source, (str, Path)):
        protected.append(Path(source))
        header = onnx.load(str(source), load_external_data=False)
        for w in header.graph.initializer:
            protected.extend(Path(source).parent / v.value for v in w.external_data if v.key == "location")
    for dest in [path, *attachments]:
        if any(dest.resolve() == p.resolve() or (dest.exists() and p.exists() and dest.samefile(p))
               for p in protected):
            raise ValueError("Output aliases the input configuration, model or its weights")
    m = read_model(source)
    plan = plan_model(m, cfg)
    result, report = apply_plan(m, plan, cfg)
    write_json(attachments[0], plan)
    write_json(attachments[1], report)
    atomic_write(path, result.SerializeToString(deterministic=True))
    return result, {"model": str(path), "plan": str(attachments[0]), "report": str(attachments[1]),
                    "digest": plan["digest"], "runtime_precision": "unverified"}
