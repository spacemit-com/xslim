# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Collect FP32 reference boundaries, quantize and splice only selected ONNX regions."""

from collections import Counter
from copy import deepcopy
from graphlib import TopologicalSorter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .policy import calibration_options
from .static_domains import (DOMAIN_OPS, INTEGER_DOMAIN_OPS, calibrate_domain, check_domain_node,
                             lower_domains, observation_names)


_DENSE = frozenset({"Conv", "Gemm", "MatMul", "ConvTranspose"})
STATIC_OPS = _DENSE | {"Add", "Mul", "Sub", "Relu"}
V3_STATIC_OPS = STATIC_OPS | DOMAIN_OPS


def static_capable(node, types, constants, opset):
    """Only the data ports inherit INT8. Index/shape and normalization parameters remain typed."""
    op = node.op_type
    if (node.domain not in ("", "ai.onnx") or op not in V3_STATIC_OPS or not node.input or not node.output or
            types.get(node.input[0]) != TensorProto.FLOAT or
            any(types.get(x) != TensorProto.FLOAT for x in node.output if x)):
        return False
    # A constant-only layout node may be a weight alias. It has no activation
    # to calibrate. Leave it to constant folding before the user plans the graph.
    if all(x in constants for x in node.input if x):
        return False
    if op in STATIC_OPS:
        return (all(types.get(x) == TensorProto.FLOAT for x in node.input if x) and
                (op not in _DENSE or len(node.input) > 1 and node.input[1] in constants))
    # Extra MaxPool indices can change when quantization creates ties. Norm statistics
    # are observable outputs as well, so neither case can silently inherit static INT8.
    if op != "Split" and len(node.output) != 1:
        return False
    if not onnx.defs.has(op, opset):
        return False
    if op in ("Gather", "GatherElements", "Slice"):
        return all(types.get(x) in (TensorProto.INT32, TensorProto.INT64) for x in node.input[1:] if x)
    if op == "Pad":
        return all(types.get(x) == (TensorProto.FLOAT if i == 2 else TensorProto.INT64)
                   for i, x in enumerate(node.input) if i and x)
    if op == "Resize":
        return all(types.get(x) == (TensorProto.INT64 if i == 3 else TensorProto.FLOAT)
                   for i, x in enumerate(node.input) if i and x)
    controls = (op in INTEGER_DOMAIN_OPS and op != "Concat") or op == "ReduceMean"
    expected = TensorProto.INT64 if controls else TensorProto.FLOAT
    return all(types.get(x) == expected for x in node.input[1:] if x)


def split_static_regions(nodes, regions):
    """Keep PPQ blocks intact between typed ONNX boundaries, in source-topological order."""
    groups = []
    for region in regions:
        block = []
        for i in region:
            if nodes[i].op_type in DOMAIN_OPS:
                if block:
                    groups.append(block)
                    block = []
                groups.append([i])
            else:
                block.append(i)
        if block:
            groups.append(block)
    return groups


def validate_static_profile(node, profile, constants, overridable, *, v3=False):
    """Check backend constraints before loading PPQ or any calibration input."""
    if node.domain not in ("", "ai.onnx") or profile.get("mode", "int8") != "int8":
        raise ValueError(f"UNSUPPORTED_REGION: expected a static ONNX op at {node.name}")
    dense = node.op_type in _DENSE
    if node.op_type not in (V3_STATIC_OPS if v3 else STATIC_OPS):
        raise ValueError(f"UNSUPPORTED_REGION: static INT8 for {node.op_type} at {node.name}")
    if any(name in overridable for name in node.input):
        raise ValueError(f"UNSUPPORTED_REGION: cannot freeze an overridable initializer at {node.name}")
    weight = profile.get("weight", {})
    if weight and (not dense or weight.get("dtype", "int8") != "int8" or not weight.get("symmetric", True)):
        raise ValueError(f"UNSUPPORTED_REGION: weight requires a symmetric int8 constant at {node.name}")
    if node.op_type == "ConvTranspose":
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if weight.get("granularity") == "per_channel" and attrs.get("group", 1) != 1:
            raise ValueError(f"UNSUPPORTED_REGION: per-channel grouped ConvTranspose at {node.name}")
        if ("output_shape" in attrs or attrs.get("auto_pad", b"NOTSET") != b"NOTSET" or
                len(set(attrs.get("pads", []))) > 1):
            raise ValueError(f"UNSUPPORTED_REGION: ConvTranspose requires uniform explicit padding at {node.name}")
    bias = profile.get("bias", {}).get("dtype")
    if bias and (not dense or node.op_type == "MatMul" or
                 (bias == "int32" and (len(node.input) < 3 or not node.input[2]))):
        raise ValueError(f"UNSUPPORTED_REGION: no compatible Bias at {node.name}")
    if bias == "int32" and node.input[2] not in constants:
        raise ValueError(f"UNSUPPORTED_REGION: INT32 Bias must be constant at {node.name}")
    activation = profile.get("activation", {})
    if activation.get("selection", "tensor") != "tensor":
        raise ValueError(f"UNSUPPORTED_REGION: {node.name} requires separate tuning data. "
                         "Run search-local first and specify the selected calibration method.")
    if activation.get("symmetric") and activation.get("dtype") == "uint8":
        raise ValueError(f"UNSUPPORTED_REGION: symmetric uint8 activation at {node.name}")


def _backend_calibration(calibration):
    # V2 decodes named archives itself. The legacy settings only see ready tensor inputs.
    inputs = calibration["input_parameters"]
    if not any(item.get("file_type") == "npz" for item in inputs):
        return calibration
    if (any(item.get("file_type") != "npz" or item.get("preprocess_file") for item in inputs)
            or len({item["data_list_path"] for item in inputs}) != 1):
        raise ValueError("Named NPZ inputs require one shared calibration list and preprocessed tensors")
    return {**calibration, "input_parameters": [dict(item, file_type="npy") for item in inputs]}


def _source_batches(model, settings, input_configs, *, broadcast_single=False):
    from .calibration_helper import CalibrationCollect
    from .evaluator import load_sample

    calibration = settings.calibration_parameters
    parameters = calibration.input_parameters
    graph = model.graph
    constants = {x.name for x in graph.initializer}
    inputs = [x for x in graph.input if x.name not in constants]
    if len(inputs) != len(parameters):
        raise ValueError("Each model input requires one calibration input_parameters entry")
    by_name = {v.name: v.type.tensor_type for v in inputs}
    sources = {}
    for param, source, request in zip(parameters, inputs, input_configs):
        name = param.input_name = param.input_name or source.name
        if name not in by_name or name in sources:
            raise ValueError(f"Unknown or duplicate calibration input {name}")
        if not param.data_list_path:
            raise ValueError(f"Missing real calibration data_list_path for input {name}")
        listing = Path(param.data_list_path)
        sources[name] = [str(listing.parent / line.strip()) for line in listing.read_text().splitlines() if line.strip()]
        dtype = by_name[name]
        param.dtype = helper.tensor_dtype_to_np_dtype(dtype.elem_type).name
        if request.get("dtype", param.dtype) != param.dtype:
            raise ValueError(f"Calibration dtype mismatch for {name}, expected {param.dtype}")
        if not param.input_shape:
            param.input_shape = [d.dim_value if d.HasField("dim_value") else None for d in dtype.shape.dim]
    lengths = {len(rows) for rows in sources.values()}
    single = set()
    if broadcast_single and len(lengths) > 1 and 1 in lengths:
        count = max(lengths)
        single = {k for k, v in sources.items() if len(v) == 1}
        sources = {k: v * count if k in single else v for k, v in sources.items()}
        lengths.discard(1)
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("Calibration lists must have the same nonzero sample count")
    batch_size = calibration.calibration_batch_size
    count = min(lengths.pop(), calibration.calibration_step * batch_size)
    if count % batch_size:
        raise ValueError("Incomplete final calibration batch")
    named = input_configs[0].get("file_type") == "npz"
    preprocess = CalibrationCollect(parameters, calibration_device="cpu")
    for offset in range(0, count, batch_size):
        items = {name: rows[offset:offset + batch_size] for name, rows in sources.items()}
        files = {p.input_name: items[p.input_name] for p in parameters if p.preprocess_file or p.file_type != "npy"}
        batch = preprocess(files)
        archives = [load_sample(Path(path), by_name, "npz") for path in next(iter(items.values()))] if named else []
        result = {}
        for param in parameters:
            name = param.input_name
            dims = by_name[name].shape.dim
            if name in batch:
                arr = batch[name].detach().cpu().numpy()
                if param.file_type == "raw" and not param.preprocess_file:
                    if None in param.input_shape[1:]:
                        raise ValueError(f"Specify a concrete input_shape for raw calibration input {name}")
                    arr = arr.reshape([batch_size, *param.input_shape[1:]])
            else:
                if named:
                    values = [case[name] for case in archives]
                    if any(x.ndim != len(dims) for x in values):
                        raise ValueError(f"Expected the full input shape in NPZ for {name}")
                else:
                    values = [np.load(path, allow_pickle=False) for path in items[name]]
                if any(x.dtype.name != param.dtype for x in values):
                    raise ValueError(f"Expected {param.dtype} calibration data for {name}")
                if values[0].ndim == len(dims) - 1:
                    arr = np.stack(values)
                elif (name in single and len(dims) == values[0].ndim and
                      all(d.HasField("dim_value") and d.dim_value == size for d, size in zip(dims, values[0].shape))):
                    # An unbatched fixed-size input, such as a public Reshape shape, stays one tensor.
                    arr = values[0]
                else:
                    arr = values[0] if len(values) == 1 else np.concatenate(values, axis=0)
            if len(dims) != arr.ndim or any(d.HasField("dim_value") and d.dim_value != s
                                            for d, s in zip(dims, arr.shape)):
                raise ValueError(f"Calibration shape mismatch for {name}: {arr.shape}")
            if not arr.size or not np.isfinite(arr).all():
                raise ValueError(f"Empty or nonfinite calibration input {name}")
            result[name] = arr
        yield result


def _boundary_batches(model, feeds, requests):
    """Run the union of the requested FP32 prefixes once and replay one region at a time."""
    inputs = [v.name for v in model.graph.input]
    required = dict.fromkeys(name for names in requests for name in names)
    fixed = {w.name: numpy_helper.to_array(w) for w in model.graph.initializer
             if w.name in required and w.name not in inputs}
    targets = [name for name in required if name not in inputs and name not in fixed]
    if targets:
        from .calibration_v2.replay import session
        reference = session(onnx.utils.Extractor(model).extract_model(inputs, targets))
    # Multi-region calibration would otherwise retain all activations from all batches simultaneously.
    with TemporaryFile() as store:
        batches = []
        for feed in feeds:
            if targets:
                feed.update(zip(targets, reference.run(targets, feed)))
                if not all(feed[t].size and np.isfinite(feed[t]).all() for t in targets):
                    raise ValueError("Empty or nonfinite region input")
            feed.update(fixed)
            if len(requests) == 1:
                batches.append({name: feed[name] for name in required})
            else:
                offsets = {}
                for name in required:
                    offsets[name] = store.tell()
                    np.save(store, feed[name], allow_pickle=False)
                batches.append(offsets)
        if targets:
            del reference
        if len(requests) == 1:
            yield batches
            return

        def load(offset):
            store.seek(offset)
            return np.load(store, allow_pickle=False)

        for names in requests:
            yield [{name: load(row[name]) for name in names} for row in batches]


def _ports(model, indices, params, infos, users):
    nodes = [model.graph.node[i] for i in indices]
    members = set(indices)
    used = dict.fromkeys(v for n in nodes for v in n.input if v)
    produced = [v for n in nodes for v in n.output if v]
    outside = used.keys() - set(produced)
    inputs = [v for v in used if v in outside and v not in params]
    outputs = [v for v in produced if users[v] - members]
    weights = [params[v] for v in used if v in params]
    if not inputs or not outputs:
        raise ValueError(f"Static region {indices} needs observable inputs and outputs")
    for name in inputs + outputs:
        if name not in infos or infos[name].type.tensor_type.elem_type != TensorProto.FLOAT:
            raise ValueError(f"Expected FP32 boundary with known type: {name}")
    return inputs, outputs, weights


def _fragment(model, indices, infos, inputs, outputs, weights):
    graph = helper.make_graph([model.graph.node[i] for i in indices], "static",
                              [infos[v] for v in inputs], [infos[v] for v in outputs], weights)
    # Drop empty optional Bias slots in the PPQ view. PPQ would try reading a tensor named "".
    for node in graph.node:
        if len(node.input) == 3 and not node.input[2]:
            del node.input[-1]
    return helper.make_model(graph, ir_version=model.ir_version, opset_imports=model.opset_import)


def _domains(fragment, profiles):
    by_name = {p.name: p for p in fragment.graph.initializer}
    producers = {v: n for n in fragment.graph.node for v in n.output}
    domains = []
    for node in fragment.graph.node:
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            if node.op_type in _DENSE:
                dq = producers.get(node.input[1])
                if dq is None or dq.op_type != "DequantizeLinear" or dq.input[0] not in by_name:
                    raise ValueError(f"Missing static weight at {node.name}")
                if profiles[node.name].get("bias", {}).get("dtype") == "int32":
                    bias = producers.get(node.input[2])
                    if bias is None or by_name[bias.input[0]].data_type != TensorProto.INT32:
                        raise ValueError(f"PPQ did not honor the INT32 bias at {node.name}")
            continue
        data, s, z = node.input
        scale = numpy_helper.to_array(by_name[s])
        zero = numpy_helper.to_array(by_name[z])
        if (not scale.size or scale.ndim > 1 or scale.shape != zero.shape or
                not np.isfinite(scale).all() or np.any(scale <= 0) or zero.dtype not in (np.int8, np.uint8, np.int32)):
            raise ValueError(f"Invalid quantization parameters at {node.name}")
        if node.op_type == "DequantizeLinear" and data not in by_name:
            q = producers[data]
            if (q.op_type != "QuantizeLinear" or
                    not np.array_equal(numpy_helper.to_array(by_name[q.input[1]]), scale) or
                    by_name[q.input[2]].data_type != by_name[z].data_type or
                    not np.array_equal(numpy_helper.to_array(by_name[q.input[2]]), zero)):
                raise ValueError(f"Inconsistent activation Q/DQ at {node.name}")
            continue
        axis = next((a.i for a in node.attribute if a.name == "axis"), None)
        if data in by_name:
            weight = by_name[data]
            if weight.data_type != by_name[z].data_type:
                raise ValueError(f"Invalid weight zero point at {node.name}")
            if axis is not None and (not 0 <= axis < len(weight.dims) or weight.dims[axis] != scale.size):
                raise ValueError(f"Invalid weight scale axis at {node.name}")
        domains.append({"node": node.name, "tensor": data, "dtype": str(zero.dtype), "axis": axis,
                        "scale": scale.tolist(), "zero_point": zero.tolist()})
    if not any(n.op_type == "QuantizeLinear" for n in fragment.graph.node):
        raise ValueError("PPQ exported no activation quantization for the selected static region")
    return domains


def _splice(fragment, original, indices, prefix):
    # Every region-local producer is either a source node or a Q/DQ introduced by the exporter.
    # Attach its Q/DQ dependencies at the original node position, even for interleaved branches.
    graph = fragment.graph
    names = {original.node[i].name for i in indices}
    constants = {p.name for p in graph.initializer}

    def renamed(name):
        if not name:
            return ""
        # PPQ-generated tensors never begin with the local source prefix "/".
        return name[1:] if name.startswith("/") and name not in constants else prefix + name

    for param in graph.initializer:
        param.name = renamed(param.name)
    for node in graph.node:
        node.name = node.name[1:] if node.name.startswith("/") else prefix + node.name
        node.input[:] = [renamed(v) for v in node.input]
        node.output[:] = [renamed(v) for v in node.output]
    producers = {v: n for n in graph.node for v in n.output}
    emitted = set()
    patches = {}

    def emit(name, group):
        node = producers.get(name)
        if node is None or node.name in emitted:
            return
        for v in node.input:
            emit(v, group)
        group.append(node)
        emitted.add(node.name)

    for index in indices:
        group = patches[index] = []
        source = original.node[index]
        for name in source.output:
            emit(name, group)
        if [n.name for n in group if n.name in names] != [source.name]:
            raise ValueError(f"PPQ changed the identity of static node {source.name}")
    return patches


def _reuse_boundaries(graph, reports, prefix, *, v3=False):
    """Share equivalent activation pairs without changing a public or source-graph port."""
    params = {w.name: w for w in graph.initializer} if v3 else {}
    uses = Counter(x for n in graph.node for x in n.input)
    uses.update(out.name for out in graph.output)
    domains = {d["node"]: d for report in reports for d in report["domains"]}
    pending, shared, remap = {}, {}, {}
    removed = set()
    for node in graph.node:
        if remap:
            node.input[:] = [remap.get(name, name) for name in node.input]
        if node.op_type == "QuantizeLinear" and node.name in domains:
            d = domains[node.name]
            if d["axis"] is None and not isinstance(d["scale"], list):
                key = (d["dtype"], d["scale"], d["zero_point"])
                pending[node.output[0]] = (node, key)
        elif node.op_type == "DequantizeLinear" and node.input[0] in pending:
            q, key = pending[node.input[0]]
            x, y = q.input[0], node.output[0]
            if (x, key) in shared and y.startswith(prefix) and (not v3 or uses[q.output[0]] == 1):
                remap[y] = shared[x, key]
                domains[q.name]["reused_tensor"] = remap[y]
                removed.update((q.name, node.name))
            else:
                shared[x, key] = shared[y, key] = y
        elif v3 and node.op_type == "DequantizeLinear" and len(node.input) == 3:
            # Byte operators and previously lowered progressive regions may have a
            # DQ without a local Q. Reuse only the exact same scalar affine map.
            data, s, z = node.input
            if (data not in params and s in params and z in params and
                    not params[s].dims and not params[z].dims):
                scale, zero = (numpy_helper.to_array(params[name]) for name in (s, z))
                key = (str(zero.dtype), scale.item(), zero.item())
                shared[node.output[0], key] = node.output[0]
    if removed:
        kept = [n for n in graph.node if n.name not in removed]
        del graph.node[:]
        graph.node.extend(kept)


def _quantize_fragment(fragment, profiles, batches, settings, config, cache):
    """A workspace scopes the cache to a build. Bind each fragment to its actual ordered input tensors."""
    native = isinstance(fragment, onnx.NodeProto)

    def run():
        if native:
            return None, calibrate_domain(fragment, profiles[fragment.name], batches, config)
        from .static_ppq import quantize_region
        return quantize_region(fragment, profiles, batches, settings)

    if cache is None:
        return (*run(), {"cache": "disabled"})

    from .evaluator import tensor_fingerprint
    from .mixed import atomic_write, write_json
    from .policy import load_json
    from .precision import digest

    key = digest({
        "fragment": sha256(fragment.SerializeToString(deterministic=True)).hexdigest(),
        "profiles": profiles,
        "calibration": config["calibration_parameters"],
        "quantization": calibration_options(config.get("quantization_parameters", {})),
        "feeds": [tensor_fingerprint(feed) for feed in batches],
    })
    graph_path = Path(cache) / f"{key}.onnx"
    record_path = graph_path.with_suffix(".json")
    if record_path.is_file():
        error = f"EVIDENCE_MISMATCH: changed static region cache {key}"
        try:
            record = load_json(record_path)
            data = b"" if native else graph_path.read_bytes()
            checksum = digest([key, sha256(data).hexdigest(), record["selections"]])
            if checksum != record["checksum"]:
                raise ValueError(error)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(error) from exc
        quantized = None if native else onnx.load_model_from_string(data)
        return quantized, record["selections"], {"cache": "hit", "cache_key": key}

    quantized, choices = run()
    # Cache activation statistics only. The actual incoming domain is resolved at splice time.
    data = b"" if native else quantized.SerializeToString(deterministic=True)
    # The workspace serializes writers. The manifest is the commit marker for interrupted conversions.
    if not native:
        atomic_write(graph_path, data)
    write_json(record_path, {"checksum": digest([key, sha256(data).hexdigest(), choices]), "selections": choices})
    return quantized, choices, {"cache": "miss", "cache_key": key}


def convert_static_regions(model, regions, profiles, config, report=None, *, region_cache=None, all_profiles=None,
                           propagation=None):
    """Return a new model with static QDQ fragments in the original source order."""
    if not regions:
        return deepcopy(model)
    from .precision import fixed_weights

    graph = model.graph
    v3 = config.get("schema_version") == 3
    extended = v3 and config.get("model_parameters", {}).get("operator_set") != "v2"
    if extended:
        regions = split_static_regions(graph.node, regions)
    params = fixed_weights(graph, include_literals=extended)
    overridable = params.keys() & {v.name for v in graph.input}
    for region in regions:
        for i in region:
            validate_static_profile(graph.node[i], profiles.get(i, {}), params, overridable, v3=extended)
    if not config.get("calibration_parameters", {}).get("input_parameters"):
        raise ValueError("MISSING_INPUTS: real calibration data required for static INT8")

    from .xslim_setting import XSlimSettingFactory

    settings = XSlimSettingFactory.from_json({
        "calibration_parameters": _backend_calibration(config["calibration_parameters"]),
        "quantization_parameters": calibration_options(config.get("quantization_parameters", {})),
    })
    reference = onnx.shape_inference.infer_shapes(model)
    inferred = reference.graph
    infos = {v.name: v for v in (*inferred.input, *inferred.value_info, *inferred.output)}
    users = {v: set() for n in graph.node for v in n.output}
    for idx, node in enumerate(graph.node):
        for v in node.input:
            if v in users:
                users[v].add(idx)
    for v in graph.output:
        users.setdefault(v.name, set()).add(-1)
    native = {}
    # A selected ONNX boundary always produces a known grid. Do not copy and
    # histogram a large intermediate that will pass straight through on that grid.
    inherited = {x: profiles[i].get("activation", {}) for i in profiles
                 if graph.node[i].op_type in DOMAIN_OPS for x in graph.node[i].output}
    ports, requests = [], []
    for group in regions:
        node = graph.node[group[0]]
        if extended and node.op_type in DOMAIN_OPS:
            ports.append((list(node.input), list(node.output), []))
            same = inherited.get(node.input[0]) == profiles[group[0]].get("activation", {})
            requests.append(observation_names(node, inherit=same))
        else:
            ports.append(_ports(model, group, params, infos, users))
            requests.append(ports[-1][0])
    cal = config["calibration_parameters"]
    feeds = _source_batches(model, settings, cal["input_parameters"],
                            broadcast_single=v3 and cal.get("broadcast_single", False))
    inputs_by_region = _boundary_batches(reference, feeds, requests)
    patches, weights, reports = {}, [], []
    prefix = "__xslim_static_"
    used_names = set(users) | set(params) | {v.name for v in graph.input} | {n.name for n in graph.node}
    while any(name.startswith(prefix) for name in used_names):
        prefix = "_" + prefix
    for number, batches in enumerate(inputs_by_region):
        indices = regions[number]
        inputs, outputs, constants = ports[number]
        node = graph.node[indices[0]]
        if extended and node.op_type in DOMAIN_OPS:
            _, choices, cache_info = _quantize_fragment(
                node, {node.name: profiles[indices[0]]}, batches, settings, config, region_cache)
            record = {"indices": indices, "inputs": inputs, "outputs": outputs, "domains": [],
                      "calibration_batches": len(batches), "selections": choices, **cache_info}
            reports.append(record)
            native[node.name] = record
            continue
        fragment = _fragment(model, indices, infos, inputs, outputs, constants)
        # Insulate arbitrary source names from the PPQ_Operation_/PPQ_Variable_ allocator.
        onnx.compose.add_prefix(fragment, "/", inplace=True)
        rules = {graph.node[i].name: profiles.get(i, {}) for i in indices}
        quantized, choices, cache_info = _quantize_fragment(
            fragment, {"/" + name: rule for name, rule in rules.items()},
            [{"/" + name: arr for name, arr in batch.items()} for batch in batches], settings, config, region_cache)
        if (["/" + name for name in inputs] != [v.name for v in quantized.graph.input] or
                ["/" + name for name in outputs] != [v.name for v in quantized.graph.output]):
            raise ValueError(f"Static region {number} changed its boundary")
        patches.update(_splice(quantized, graph, indices, f"{prefix}{number}_"))
        domains = _domains(quantized, rules)
        for choice in choices:
            choice["node"] = choice["node"].removeprefix("/")
            choice["tensor"] = choice["tensor"].removeprefix("/")
        weights.extend(quantized.graph.initializer)
        reports.append({"indices": indices, "inputs": inputs, "outputs": outputs,
                        "calibration_batches": len(batches), "domains": domains, "selections": choices})
        if config.get("schema_version") == 3:
            reports[-1].update(cache_info)
    result = deepcopy(model)
    del result.graph.node[:]
    for idx, node in enumerate(graph.node):
        result.graph.node.extend(patches.get(idx, [node]))
    if not extended:
        _reuse_boundaries(result.graph, reports, prefix)
    keep = {v for n in result.graph.node for v in n.input} | {v.name for v in [*graph.input, *graph.output]}
    del result.graph.initializer[:]
    replaced = {param.name for _, _, initializers in ports for param in initializers}
    result.graph.initializer.extend(p for p in graph.initializer if p.name not in replaced or p.name in keep)
    result.graph.initializer.extend(sorted((w for w in weights if w.name in keep), key=lambda w: w.name))
    if extended:
        from .mixed import _Names, _prune

        if native:
            by_name = all_profiles or {graph.node[i].name: spec for i, spec in profiles.items()}
            lower_domains(result.graph, native, by_name, _Names(result.graph))
        _reuse_boundaries(result.graph, reports, prefix, v3=True)
        if propagation:
            from .domain_propagation import enabled_domains, propagate

            kinds = enabled_domains(config["quantization_parameters"]["propagate_domains"])
            actions = propagate(result.graph, propagation, {graph.node[i].name for i in profiles}, kinds=kinds)
            report["domain_propagation"]["actions"].extend(actions)
        _prune(result.graph, {w.name for w in weights})
    if report is not None:
        report["regions"] = reports
    return result


def progressive_regions(model, groups, profiles, config, report, *, region_cache=None, propagation=None):
    """Calibrate against actual converted predecessors, including float islands and side branches."""
    mapping = {name: group for group, members in enumerate(groups) for name in members}
    # Contracted groups are a DAG. The first source node of a multi-input group
    # may precede another region that produces one of its later inputs.
    order, producers = TopologicalSorter(), {}
    for n in model.graph.node:
        current = mapping.get(n.name, n.name)
        order.add(current, *(producers[x] for x in n.input if x in producers and producers[x] != current))
        for y in n.output:
            if y:
                producers[y] = current

    for group in order.static_order():
        if type(group) is not int:
            continue
        names = groups[group]
        indices = {n.name: i for i, n in enumerate(model.graph.node)}
        current = [indices[name] for name in names]
        selected = {indices[name]: profiles[name] for name in names}
        local = {"domain_propagation": report.get("domain_propagation")}
        model = convert_static_regions(model, [current], selected, config, report=local, region_cache=region_cache,
                                       all_profiles=profiles, propagation=propagation)
        region, = local["regions"]
        region["indices"] = list(names.values())
        report["regions"].append(region)
    return model
