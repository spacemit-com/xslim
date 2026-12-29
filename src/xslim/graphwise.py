"""Compare floating ONNX edges and dense weights with the realized graph on ORT CPU."""
import hashlib
import html
import math
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import onnx
from onnx import TensorProto as T, numpy_helper

from .calibration_v2.replay import session
from .evaluator import load_sample
from .model_io import read_model
from .precision import fixed_weights, value_types
from .static_domains import INTEGER_DOMAIN_OPS, _affine

_GROUP_SIZE = 32
_UPPER = [0., 1e-6, 1e-5, 1e-4, .001, .01, .1, 1., 10.]
_BOUNDS = [-x for x in reversed(_UPPER[1:])] + _UPPER
_FLOAT = (T.FLOAT, T.FLOAT16, T.DOUBLE)


class _Metric:
    """Micro-average over elements. Weight tensors are observed once per consumer."""

    def __init__(self, kind, reference, candidate, **labels):
        self.row = dict(kind=kind, reference=reference, candidate=candidate, **labels)
        self.samples = self.elements = 0
        self.xx = self.yy = self.xy = self.error = self.peak = 0.
        self.counts = np.zeros(len(_UPPER) + 1, dtype=np.int64)
        self.values = np.zeros((2, len(_BOUNDS) + 1), dtype=np.int64)

    def add(self, left, right):
        if "activation_scale" in self.row:
            right = (right.astype(np.float32) - self.row["activation_zero_point"]) * self.row["activation_scale"]
        if left.shape != right.shape or not left.size:
            raise ValueError(f"Empty or mismatched tensor shape for {self.row['reference']!r}")
        self.samples += 1
        self.elements += left.size
        for key, array in (("reference", left), ("candidate", right)):
            lo, hi = float(array.min()), float(array.max())
            if not math.isfinite(lo) or not math.isfinite(hi):
                raise ValueError(f"Nonfinite {key} tensor {self.row[key]!r}")
            self.row[key + "_min"] = min(lo, self.row.get(key + "_min", lo))
            self.row[key + "_max"] = max(hi, self.row.get(key + "_max", hi))
        with np.errstate(over="raise", invalid="raise"):
            for start in range(0, left.size, 65536):
                section = slice(start, start + 65536)
                x, y = (a.flat[section].astype(np.float64) for a in (left, right))
                diff = np.abs(x - y)
                self.xx += float((x * x).sum())
                self.yy += float((y * y).sum())
                self.xy += float((x * y).sum())
                self.error += float((diff * diff).sum())
                self.peak = max(self.peak, float(diff.max()))
                self.counts += np.bincount(np.searchsorted(_UPPER, diff), minlength=len(self.counts))
                for counts, data in zip(self.values, (x, y)):
                    counts += np.bincount(np.searchsorted(_BOUNDS, data), minlength=len(counts))

    def finish(self):
        if not all(math.isfinite(n) for n in (self.xx, self.yy, self.xy, self.error)):
            raise ValueError("Graphwise metric overflow")
        cosine = self.xy / math.sqrt(self.xx) / math.sqrt(self.yy) if self.xx and self.yy else None
        status = "zero_signal" if not self.xx else "exact" if not self.error else "measured"
        snr = 10 * (math.log10(self.xx) - math.log10(self.error)) if status == "measured" else None
        return dict(self.row, samples=self.samples, elements=self.elements, mse=self.error / self.elements,
                    max_abs=self.peak, cosine=None if cosine is None else max(-1., min(1., cosine)),
                    snr_db=snr, snr_status=status,
                    histogram={"absolute_error_upper_bounds": list(_UPPER), "counts": self.counts.tolist(),
                               "value_upper_bounds": list(_BOUNDS), "reference_counts": self.values[0].tolist(),
                               "candidate_counts": self.values[1].tolist()})


def _bind(graph, other, report, digest):
    """Require the same source identities and corresponding candidate ports for a conversion report."""
    by_name = {n.name: n for n in other.node if n.name}
    if report is None:
        by_edge = {y: n for n in other.node for y in n.output if y}
        for src in graph.node:
            node = by_edge.get(src.output[0]) if src.output else None
            if node is None or node.op_type != src.op_type:
                node = by_name.get(src.name)
            yield node if node and node.op_type == src.op_type and node.domain == src.domain else None, {}
        return
    rows = report.get("realized") if isinstance(report, dict) else None
    if not isinstance(rows, list) or len(rows) != len(graph.node):
        raise ValueError("Missing or incomplete realization report")
    encoded = {src.input[1] for src, entry in zip(graph.node, rows)
               if len(src.input) >= 2 and isinstance(entry, dict) and "codes" in entry}
    for i, (src, row) in enumerate(zip(graph.node, rows)):
        error = f"Realization report does not match model pair at node {i}"
        if (not isinstance(row, dict) or row.get("id") != f"n_{digest[:16]}_{i}"
                or row.get("source_op_type") != src.op_type):
            raise ValueError(error)
        node = by_name.get(row.get("node"))
        if row.get("folded") is True:
            # The literal is gone. Its values are measured once per encoded consumer below.
            if (node is not None or src.op_type != "Constant" or src.domain not in ("", "ai.onnx")
                    or src.output[0] not in encoded or row.get("nodes") != []):
                raise ValueError(error)
            target = src
        else:
            target = node
        if (target is None or row.get("op_type") != target.op_type or row.get("input_values") != list(target.input)
                or row.get("output_values") != list(target.output)):
            raise ValueError(error)
        yield node, row


def _activation_grid(node, row, producers, weights, dtype):
    # Follow the actual code edge to its scalar quantizer. Byte-preserving
    # operators, including Concat with a shared range, inherit this same pair.
    origin = node
    while origin is not None and origin.op_type in INTEGER_DOMAIN_OPS:
        origin = producers.get(origin.input[0])
    names = [row.get("activation_scale"), row.get("activation_zero_point")]
    if origin is None or origin.op_type != "QuantizeLinear" or list(origin.input[1:]) != names:
        raise ValueError(f"Invalid integer domain report for {node.name!r}")
    return _affine(origin, weights, "int8" if dtype == T.INT8 else "uint8")


def _transposed(node):
    return node.op_type == "Gemm" and any(a.name == "transB" and a.i for a in node.attribute)


def _dense_weight(node, row, params, producers):
    if node is None or len(node.input) < 2:
        return None
    edge = node.input[1]
    if edge in params and params[edge].data_type in _FLOAT:
        return edge, numpy_helper.to_array(params[edge])
    producer = producers.get(edge)
    if node.op_type == "MatMulInteger":
        scale = row.get("scale")
        members = row.get("nodes")
        if (row.get("codes") != edge or scale not in params or edge not in params or
                not isinstance(members, list) or not any(
                    n.op_type == "Mul" and scale in n.input and n.name in members for n in producers.values())):
            raise ValueError(f"Invalid dynamic weight report for {node.name!r}")
        codes = numpy_helper.to_array(params[edge])
        values = codes.astype(np.float32) * numpy_helper.to_array(params[scale])
        return edge, values
    if not producer or producer.domain not in ("", "ai.onnx") or any(k not in params for k in producer.input):
        return None
    if producer.op_type == "Cast":
        dtype = next(a.i for a in producer.attribute if a.name == "to")
        if dtype in _FLOAT:
            return edge, numpy_helper.to_array(params[producer.input[0]]).astype(onnx.helper.tensor_dtype_to_np_dtype(dtype))
        return None
    if producer.op_type != "DequantizeLinear":
        return None
    codes, scale, *zero = [numpy_helper.to_array(params[k]) for k in producer.input]
    if scale.ndim > 1 or codes.dtype not in (np.int8, np.uint8) or scale.dtype != np.float32:
        return None
    shape = [1] * codes.ndim
    if scale.ndim:
        axis = next((a.i for a in producer.attribute if a.name == "axis"), 1)
        shape[axis] = scale.size
    zp = zero[0].astype(np.float32).reshape(shape) if zero else 0.
    return edge, (codes.astype(np.float32) - zp) * scale.reshape(shape)


def _align(source, candidate, report, result):
    graph, other = source.graph, candidate.graph
    types, converted = value_types(source), value_types(candidate)
    public = {v.name for v in graph.output}
    for port in ("input", "output"):
        if list(getattr(graph, port)) != list(getattr(other, port)):
            raise ValueError(f"Model {port} ports differ")
    params = fixed_weights(graph, include_literals=True)
    weights = fixed_weights(other, include_literals=True)
    override = {v.name for v in graph.input}
    producers = {y: n for n in other.node for y in n.output if y}
    metrics = []

    def omit(kind, name, reason, **labels):
        result["omitted"].append(dict(kind=kind, reference=name, reason=reason, **labels))

    for port in graph.output:
        if types.get(port.name) in _FLOAT:
            metrics.append(_Metric("output", port.name, port.name))
        else:
            omit("output", port.name, "non-floating endpoint")
    if not metrics:
        raise ValueError("Expected at least one floating model output")
    pairs = _bind(graph, other, report, result["reference_sha256"])
    for i, (src, (node, row)) in enumerate(zip(graph.node, pairs, strict=True)):
        labels = {"node": src.name, "node_index": i}
        if row:
            labels["node_id"] = row["id"]
        for slot, name in enumerate(src.output):
            if not name or name in public or name in params:
                continue
            alias = name
            if name not in producers and node and node.op_type == src.op_type and slot < len(node.output):
                alias = node.output[slot]
            dtype = converted.get(alias)
            if (row.get("representation") == "integer_domain" and dtype in (T.INT8, T.UINT8)
                    and types.get(name) in _FLOAT and node.op_type in INTEGER_DOMAIN_OPS):
                scale, zero = _activation_grid(node, row, producers, weights, dtype)
                metrics.append(_Metric("intermediate", name, alias, activation_scale=scale,
                                       activation_zero_point=zero, **labels))
            elif types.get(name) not in _FLOAT or alias not in producers or dtype not in _FLOAT:
                omit("intermediate", name, "no aligned floating edge", **labels)
            else:
                metrics.append(_Metric("intermediate", name, alias, **labels))
        if src.domain not in ("", "ai.onnx") or src.op_type not in ("MatMul", "Conv", "ConvTranspose", "Gemm"):
            continue
        name = src.input[1]
        if name not in params or name in override or params[name].data_type not in _FLOAT:
            omit("weight", name, "no fixed reference weight", **labels)
            continue
        mapped = _dense_weight(node, row, weights, producers)
        if mapped is None:
            omit("weight", name, "no aligned constant weight", **labels)
            continue
        edge, value = mapped
        # PPQ can introduce transB=1, while dynamic lowering removes Gemm
        # entirely. Compare both weights in the original physical orientation.
        if _transposed(src) != _transposed(node):
            value = value.T
        metric = _Metric("weight", name, edge, **labels)
        metric.add(numpy_helper.to_array(params[name]), value)
        result["observed"].append(metric.finish())
    return metrics


def _executor(model, names):
    # infer_shapes produced a private copy. Restore it as soon as ORT owns its session.
    graph = model.graph
    count = len(graph.output)
    extra = set(names) - {o.name for o in graph.output}
    try:
        graph.output.extend(v for v in graph.value_info if v.name in extra)
        return session(model)
    finally:
        del graph.output[count:]


def _feed_stream(names, samples, feeds):
    if (samples is None) == (feeds is None):
        raise ValueError("Supply exactly one of samples or feeds")
    if samples is not None:
        feeds = (load_sample(Path(path), names, None) for path in samples)
    for feed in feeds:
        if not isinstance(feed, dict) or feed.keys() != set(names):
            raise ValueError(f"Expected feeds for inputs {names}")
        for value in feed.values():
            if (not isinstance(value, np.ndarray) or not value.size or value.dtype.kind not in "fiub"
                    or not np.isfinite(value).all()):
                raise ValueError("Expected finite, nonempty numeric input arrays")
        yield feed


def _measure(models, metrics, samples, feeds):
    graph = models[0].graph
    constants = {v.name for v in graph.initializer}
    names = [v.name for v in graph.input if v.name not in constants]
    batches = _feed_stream(names, samples, feeds)
    count = 0
    # Keep only one batch and a bounded window of outputs in RAM. Larger graphs
    # replay the very same arrays, including one-shot iterators and reused buffers.
    with TemporaryFile() as cache:
        for start in range(0, len(metrics), _GROUP_SIZE):
            group = metrics[start:start + _GROUP_SIZE]
            edges = [[m.row[key] for m in group] for key in ("reference", "candidate")]
            left, right = (_executor(model, outputs) for model, outputs in zip(models, edges))
            if start:
                cache.seek(0)
                batches = ({k: np.load(cache, allow_pickle=False) for k in names} for _ in range(count))
            for batch in batches:
                if not start:
                    count += 1
                    if len(metrics) > _GROUP_SIZE:
                        for key in names:
                            np.save(cache, batch[key], allow_pickle=False)
                for metric, a, b in zip(group, left.run(edges[0], batch), right.run(edges[1], batch), strict=True):
                    metric.add(a, b)
            if not count:
                raise ValueError("Expected at least one real input sample")
            del left, right
    return count


def graphwise(reference, candidate, *, samples=None, feeds=None, report=None, output=None):
    """Compare ONNX paths or ModelProtos. One sample is one input feed, of any batch size."""
    if output is not None and Path(output).exists():
        raise FileExistsError(output)
    models = []
    result = dict(schema_version=1, scope="local_ort_cpu", observed=[], omitted=[])
    for key, source in (("reference", reference), ("candidate", candidate)):
        model = read_model(source)
        result[key + "_sha256"] = hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest()
        onnx.checker.check_model(model)
        models.append(onnx.shape_inference.infer_shapes(model, check_type=True))
    metrics = _align(*models, report, result)
    result["samples"] = _measure(models, metrics, samples, feeds)
    result["observed"].extend(m.finish() for m in metrics)
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            out.write(render_markdown(result))
    return result


def render_markdown(result):
    """Render graphwise errors without JSON non-finite sentinel values."""
    def fmt(value):
        if isinstance(value, float):
            return f"{value:.6g}"
        return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ").replace("\r", " ")

    lines = ["# Graphwise comparison", "", f"ORT CPU · {result['samples']} input batches",
             "", f"Reference SHA256 {result['reference_sha256']}", "", f"Candidate SHA256 {result['candidate_sha256']}",
             "", "|Kind|Node|Reference|Candidate|Samples|Elements|Cosine|MSE|SNR (dB)|Max abs|FP range|Candidate range|",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for row in result["observed"]:
        node = f"#{row['node_index']} {row['node']}" if "node_index" in row else ""
        values = [row["kind"], node, row["reference"], row["candidate"], row["samples"], row["elements"]]
        values.extend([row["cosine"] if row["cosine"] is not None else "undefined", row["mse"],
                       row["snr_db"] if row["snr_db"] is not None else row["snr_status"], row["max_abs"]])
        values.extend(f"{row[k + '_min']:.6g} … {row[k + '_max']:.6g}" for k in ("reference", "candidate"))
        lines.append("|" + "|".join(map(fmt, values)) + "|")
    histogram = result["observed"][0]["histogram"]
    lines.extend(["", "## Histograms", "", "Each bin includes its upper bound. The last bin counts larger values.",
                  "", f"Value bounds {histogram['value_upper_bounds']}", "", f"Absolute error bounds {histogram['absolute_error_upper_bounds']}",
                  "", "|Reference|Candidate|FP counts|Candidate counts|Absolute error counts|", "|---|---|---|---|---|"])
    for row in result["observed"]:
        hist = row["histogram"]
        cells = [row["reference"], row["candidate"], hist["reference_counts"], hist["candidate_counts"], hist["counts"]]
        lines.append("|" + "|".join(map(fmt, cells)) + "|")
    if result["omitted"]:
        lines.extend(["", "## Omitted", ""])
        lines.extend(f"- {r['kind']} {fmt(r['reference'])} — {r['reason']}" for r in result["omitted"])
    return "\n".join(lines) + "\n"
