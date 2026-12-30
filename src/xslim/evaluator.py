# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Evaluate paired outputs, classification or detection and measure actual local ORT inference."""

import hashlib
import json
import math
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

_EP_NAME = "SpacemiTExecutionProvider"
# Match the target runner. A different bias rewrite changes QDQ outputs
# even when the graph, weights and input are byte-identical.
SESSION_CONFIG = {
    "session.qdqisint8allowed": "1",
    "session.inter_op.allow_spinning": "0",
    "session.intra_op.allow_spinning": "0",
    "optimization.disable_specified_optimizers": "WeightBiasQuantization",
}
_registration_lock = Lock()
_registered = None


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paths(goal, split, *, tuning_slice=None):
    if tuning_slice is not None:
        contract = goal.get("accuracy", {})
        if (split != "tuning" or contract.get("kind") != "task" or
                contract.get("evaluator_id") != "classification.top1"):
            raise ValueError("tuning_slice requires classification.top1 on the tuning split")
        if (not isinstance(tuning_slice, tuple) or len(tuning_slice) != 2 or
                not all(type(i) is int for i in tuning_slice) or not 0 <= tuning_slice[0] < tuning_slice[1]):
            raise ValueError("Expected a nonempty tuning_slice (start, end)")
    inputs = goal["inputs"]
    if split not in ("calibration", "tuning", "validation") or not inputs.get(split):
        raise ValueError(f"MISSING_INPUTS: missing {split} sample list")
    listing = Path(inputs[split])
    paths = [listing.parent / line.strip() for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not paths:
        raise ValueError(f"MISSING_INPUTS: empty {split} sample list")
    by_name = goal.get("accuracy", {}).get("kind") == "task" and split != "calibration"
    ids = [p.name if by_name else p.resolve() for p in paths]
    if split != "calibration" and len(set(ids)) != len(paths):
        raise ValueError(f"Ambiguous duplicate sample names in {split}")
    if tuning_slice is not None:
        start, end = tuning_slice
        if end > len(paths):
            raise ValueError("tuning_slice exceeds the available tuning inputs")
        return paths[start:end]
    return paths


def tensor_fingerprint(feed):
    """Fingerprint named values. Single-input files may have no input name."""
    h = hashlib.sha256()
    for name in sorted(feed):
        value = feed[name]
        h.update(json.dumps([name if len(feed) > 1 else None, value.dtype.str, value.shape]).encode())
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def sample_digests(goal, split):
    """Compare decoded tensors so compression and archive ordering cannot hide overlap."""
    identities = []
    for path in _paths(goal, split):
        if path.suffix == ".npy":
            identities.append(tensor_fingerprint({"": np.load(path, allow_pickle=False)}))
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                identities.append(tensor_fingerprint(archive))
        else:
            identities.append(_sha256(path))
    return identities


def _labels(inputs):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Ambiguous duplicate labels")
        return result

    if not inputs.get("labels"):
        raise ValueError("MISSING_INPUTS: task evaluation requires labels")
    labels = json.loads(Path(inputs["labels"]).read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(labels, dict):
        raise ValueError("Expected labels keyed by sample filename")
    return labels


def _dataset(goal, split, *, tuning_slice=None):
    """Bind the exact split labels used for evaluation to its fingerprint."""
    inputs = goal["inputs"]
    contract = goal.get("accuracy", {})
    task = contract.get("kind") == "task" and split != "calibration"
    paths = _paths(goal, split, tuning_slice=tuning_slice)
    labels = _labels(inputs) if task else {}
    records = []
    for path in paths:
        if task and path.name not in labels:
            raise ValueError(f"MISSING_INPUTS: missing labels for {path.name}")
        records.append((path.name, _sha256(path), labels.get(path.name)))
    data = [inputs.get("preprocess_id"), inputs.get("format"), records]
    detection = None
    if task and contract.get("evaluator_id") == "detection.coco_bbox":
        from .coco_bbox import CocoBbox

        options = {"conf": 0.001, "nms": 0.65, **contract}
        conf = _threshold(options, "conf", 0, 1)
        nms = _threshold(options, "nms", 0, 1)
        max_det = _integer(contract.get("max_det", 300), "max_det")
        detection = CocoBbox(inputs, {p.name: labels[p.name] for p in paths}, conf, nms, max_det)
        data.extend([contract["evaluator_id"], detection.options, detection.dataset])
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return paths, labels, detection, digest


def check_detection_splits(goal, additional=()):
    """A different encoding or preprocessing of a labeled image is still the same observation."""
    if goal.get("accuracy", {}).get("evaluator_id") != "detection.coco_bbox":
        return
    labels = _labels(goal["inputs"])
    validation = {labels[p.name]["id"] for p in _paths(goal, "validation")}
    if any(labels.get(Path(path).name, {}).get("id") in validation for path in additional):
        raise ValueError("COCO image ID in both local search and validation")
    for split in ("tuning", "calibration"):
        if goal["inputs"].get(split):
            if any(labels.get(p.name, {}).get("id") in validation for p in _paths(goal, split)):
                raise ValueError(f"COCO image ID in both {split} and validation")


def dataset_fingerprint(goal, split="tuning", *, tuning_slice=None):
    """Fingerprint this split only. Do not feed validation labels into tuning decisions."""
    return _dataset(goal, split, tuning_slice=tuning_slice)[-1]


def load_sample(path, names, fmt):
    """Read one preprocessed case with the exact model input names."""
    if path.suffix == ".npy" and len(names) == 1 and fmt in ("npy", None):
        feed = {names[0]: np.load(path, allow_pickle=False)}
    elif path.suffix == ".npz" and fmt in ("npz", None):
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(names) or len(data.files) != len(names):
                raise ValueError(f"Input names differ in {path.name}")
            feed = {k: data[k] for k in names}
    else:
        raise ValueError("Expected one NPY input or a named NPZ archive per case")
    for value in feed.values():
        if not value.size or (value.dtype.kind in "fc" and not np.isfinite(value).all()):
            raise ValueError(f"Empty or nonfinite input in {path.name}")
    return feed


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {name}")
    return value


def _threshold(obj, field, low=0., high=math.inf):
    value = obj.get(field)
    if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid or missing {field}")
    return value


def _register(ep_lib):
    # Registration is process-global. Reject other versions rather than measuring an older loaded library.
    global _registered
    library = Path(ep_lib).resolve(strict=True)
    identity = (library, _sha256(library))
    with _registration_lock:
        if _registered is None:
            if any(d.ep_name == _EP_NAME for d in ort.get_ep_devices()):
                raise RuntimeError("A SpacemiT EP of unknown identity was already registered")
            ort.register_execution_provider_library("spacemit_ep", str(library))
            _registered = identity
        if identity != _registered:
            raise RuntimeError("Use a fresh process to switch the EP library")
        devices = [d for d in ort.get_ep_devices() if d.ep_name == _EP_NAME]
        if len(devices) != 1:
            raise RuntimeError(f"Expected one {_EP_NAME} device, found {len(devices)}")
        return devices[0], identity[1]


def probe_device(ep_lib):
    """Check library presence and discovery before reserving a board trial."""
    device, identity = _register(ep_lib)
    return {"ep_device_id": device.device.device_id, "ep_sha256": identity, "ort_version": ort.__version__,
            "architecture": platform.machine()}


def _session_config(target):
    config = dict(SESSION_CONFIG)
    if type(target.get("x64_quant_precision", False)) is not bool:
        raise ValueError("Expected boolean target.x64_quant_precision")
    if target.get("x64_quant_precision"):
        if platform.machine().lower() not in ("x86_64", "amd64"):
            raise ValueError("x64_quant_precision requires an x86-64 host")
        config["session.x64quantprecision"] = "1"
    return config


def _session(path, target, device=None, profile=None):
    opts = ort.SessionOptions()
    levels = {"disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL, "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
              "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}
    level = target.get("optimization_level", "all")
    if level not in levels:
        raise ValueError("Unknown ORT optimization_level")
    opts.graph_optimization_level = levels[level]
    opts.intra_op_num_threads = _integer(target.get("intra_threads", 1), "intra_threads")
    opts.inter_op_num_threads = _integer(target.get("inter_threads", 1), "inter_threads")
    for key, value in _session_config(target).items():
        opts.add_session_config_entry(key, value)
    if device is None:
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"], enable_fallback=False)
    if target.get("cpu_fallback") == "forbid":
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if profile:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(profile)
    opts.add_provider_for_devices([device], {
        "SPACEMIT_EP_IMPL_BACKEND": "default",
        "SPACEMIT_EP_INTRA_THREAD_NUM": str(opts.intra_op_num_threads),
        "SPACEMIT_EP_INTER_THREAD_NUM": str(opts.inter_op_num_threads),
        "SPACEMIT_EP_DENSE_ACCURACY_LEVEL": str(target.get("dense_accuracy_level", 1)),
    })
    runner = ort.InferenceSession(str(path), opts, enable_fallback=False)
    if _EP_NAME not in runner.get_providers():
        raise RuntimeError("Session did not activate the requested EP")
    return runner


def _open_runner(path, target, ep_lib):
    if target.get("runner", "spacemit.ort_default") != "spacemit.ort_default":
        raise ValueError("Unsupported runner")
    if target.get("cpu_fallback", "report") not in ("report", "forbid"):
        raise ValueError("Expected cpu_fallback=report or forbid")
    if _integer(target.get("dense_accuracy_level", 1), "dense_accuracy_level", 0) > 1:
        raise ValueError("Invalid dense_accuracy_level")
    device, digest = _register(ep_lib) if ep_lib is not None else (None, None)
    runner = _session(path, target, device)
    evidence = {"backend": "cpu" if device is None else "spacemit.ort_default", "architecture": platform.machine(),
                "device_verified": device is not None, "ort_version": ort.__version__,
                "session_config": _session_config(target), "optimization_level": target.get("optimization_level", "all"),
                "intra_threads": target.get("intra_threads", 1), "inter_threads": target.get("inter_threads", 1),
                "ep_sha256": digest, "unverified": ["spacemit.ort_default"] if device is None else []}
    if target.get("runtime_precision_required"):
        evidence["unverified"].append("runtime_precision")
    if device is not None:
        for key in ("architecture", "ep_sha256", "ort_version"):
            if key in target and target[key] != evidence[key]:
                raise ValueError(f"EVIDENCE_MISMATCH: expected {key}={target[key]}, got {evidence[key]}")
    return runner, device, evidence


def _profile_shapes(path, target, device, names, buckets, fmt=None):
    """Check one real input per shape using separate instrumented sessions."""
    evidence = {}
    if device is not None:
        evidence["ep_device_id"] = device.device.device_id
        evidence["providers"] = []
        evidence["partitions"] = []
        with TemporaryDirectory() as tmp:
            for idx, (shape, paths) in enumerate(buckets.items()):
                probe = _session(path, target, device, Path(tmp) / f"probe_{idx}")
                probe.run(None, load_sample(paths[0], names, fmt))
                events = json.loads(Path(probe.end_profiling()).read_text(encoding="utf-8"))
                nodes = [e for e in events if e.get("cat") == "Node" and e.get("args", {}).get("provider")]
                providers = {e["args"]["provider"] for e in nodes}
                if _EP_NAME not in providers:
                    raise RuntimeError("No SpacemiT execution in this shape's ORT profile")
                if target.get("cpu_fallback") == "forbid" and providers != {_EP_NAME}:
                    raise RuntimeError("Forbidden fallback detected in ORT profile")
                evidence["providers"].append(sorted(providers))
                cpu = [e for e in nodes if e["args"]["provider"] == "CPUExecutionProvider"]
                evidence["partitions"].append({
                    "shape": dict(shape),
                    "ep_events": sum(e["args"]["provider"] == _EP_NAME for e in nodes),
                    "cpu_events": len(cpu), "cpu_profile_us": sum(e.get("dur", 0) for e in cpu),
                    "cpu_nodes": [e.get("name") for e in cpu], "kernel_dtype": "unverified",
                })
    return evidence


def _runner(path, goal, ep_lib, inputs, *, incremental=False):
    target = goal.get("target", {})
    runner, device, evidence = _open_runner(path, target, ep_lib)
    names = [v.name for v in runner.get_inputs()]
    buckets = {}
    for sample in inputs:
        data = load_sample(sample, names, goal["inputs"].get("format"))
        shape = tuple((n, tuple(v.shape)) for n, v in sorted(data.items()))
        buckets.setdefault(shape, []).append(sample)
    if target.get("shapes"):
        declared = {tuple((k, tuple(s)) for k, s in sorted(group.items())) for group in target["shapes"]}
        # The initial prefix covers every declared shape. Later increments
        # may contain fewer shapes, but must never add an unapproved one.
        if not buckets.keys() <= declared or (not incremental and declared != buckets.keys()):
            raise ValueError("Input shape coverage differs from target.shapes")
    evidence.update(_profile_shapes(path, target, device, names, buckets, goal["inputs"].get("format")))
    return runner, names, buckets, evidence


def _check_numeric(ref, data, spec, report):
    if spec.get("dtype") != ref.dtype.name:
        raise ValueError(f"Declared output dtype differs for {spec['name']}")
    minimum = _threshold(spec, "min_cosine", -1, 1)
    maximum = _threshold(spec, "max_nmse")
    atol = _threshold(spec, "zero_atol")
    x, y = ref.astype(np.float64).ravel(), data.astype(np.float64).ravel()
    if np.max(np.abs(x)) <= atol:
        error = float(np.max(np.abs(x - y)))
        report["zero_max_abs"] = max(report["zero_max_abs"], error)
        if error > atol:
            report["nmse_comparable"] = False
        return error <= atol
    norm_x, norm_y = np.linalg.norm(x), np.linalg.norm(y)
    nmse = float((np.linalg.norm(x - y) / norm_x) ** 2)
    if not math.isfinite(nmse):
        raise ValueError("Nonfinite normalized error")
    report.setdefault("nmse_comparable", True)
    report["candidate"] = max(report["candidate"], nmse)
    if not norm_y:
        return False
    cosine = 1. if np.array_equal(x, y) else float(np.clip(np.dot(x / norm_x, y / norm_y), -1., 1.))
    if not math.isfinite(cosine):
        raise ValueError("Nonfinite cosine similarity")
    prior = report["min_cosine"]
    report["min_cosine"] = cosine if prior is None else min(prior, cosine)
    return cosine >= minimum and nmse <= maximum


def evaluate_pair(source_path, candidate_path, goal, split="tuning", *, ep_lib=None, tuning_slice=None):
    """Evaluate accuracy only. Optional top-1 tuning slices use half-open file indices."""
    if split not in ("tuning", "validation"):
        raise ValueError("Expected tuning or validation split")
    contract = goal["accuracy"]
    if contract.get("reference", "source_fp32_ort_cpu") != "source_fp32_ort_cpu":
        raise ValueError("Expected an original FP32 ORT CPU reference")
    task = contract.get("kind") == "task"
    if task:
        metrics = {"classification.top1": "top1", "detection.coco_bbox": "bbox_mAP_50_95"}
        if (contract.get("evaluator_id") not in metrics or contract.get("metric") != metrics[contract["evaluator_id"]]
                or contract.get("direction") != "maximize" or contract.get("unit") != "fraction"):
            raise ValueError("Expected classification.top1 or detection.coco_bbox as a maximized fraction")
        max_drop = _threshold(contract, "max_drop", 0, 1)
    else:
        if (contract.get("kind") != "numeric" or contract.get("non_float", "exact") != "exact"
                or contract.get("aggregation", "all_cases_all_outputs") != "all_cases_all_outputs"):
            raise ValueError("Expected numeric checks on all cases and outputs")
        if not isinstance(contract.get("outputs"), list):
            raise ValueError("Expected numeric outputs contract")
        specs = {v["name"]: v for v in contract["outputs"]}
        if len(specs) != len(contract["outputs"]):
            raise ValueError("Duplicate output specifications")

    paths, labels, detection, fingerprint = _dataset(goal, split, tuning_slice=tuning_slice)
    if detection:
        detection.start()
    reference = _session(source_path, goal.get("target", {}))
    incremental = tuning_slice is not None and tuning_slice[0] > 0
    current, names, _, report = _runner(candidate_path, goal, ep_lib, paths, incremental=incremental)
    if tuning_slice is not None:
        report.update(reference_correct=[], candidate_correct=[])
    outputs = [v.name for v in reference.get_outputs()]
    if ([v.name for v in reference.get_inputs()] != names or [v.name for v in current.get_outputs()] != outputs):
        raise ValueError("Mismatched public input/output names or order")
    if task and len(outputs) != 1:
        raise ValueError(f"{contract['evaluator_id']} expects a single scores output")
    if detection and len(names) != 1:
        raise ValueError("detection.coco_bbox expects a single image input")
    if not task and specs.keys() - set(outputs):
        raise ValueError("Unknown output specified")
    report.update(split=split, sample_count=0, baseline=0., candidate=0., failed_outputs=[], min_cosine=None,
                  zero_max_abs=0., dataset_fingerprint=fingerprint)
    ref_correct = cand_correct = 0
    failed = set()
    for path in paths:
        data = load_sample(path, names, goal["inputs"].get("format"))
        ref_out = reference.run(None, data)
        actual = current.run(None, data)
        if len(outputs) != len(ref_out) or len(outputs) != len(actual):
            raise ValueError("Missing evaluation output")
        for name, ref, values in zip(outputs, ref_out, actual):
            if ref.shape != values.shape or ref.dtype != values.dtype or not ref.size:
                raise ValueError(f"Output shape or dtype mismatch at {name}")
            if ref.dtype.kind == "f" and (not np.isfinite(ref).all() or not np.isfinite(values).all()):
                raise ValueError(f"Nonfinite output at {name}")
            if detection:
                detection.add(labels[path.name], data[names[0]], ref, values)
            elif task:
                y = np.atleast_1d(labels[path.name])
                if ref.dtype.kind != "f" or ref.ndim != 2 or y.shape != ref.shape[:1] or y.dtype.kind not in "iu":
                    raise ValueError("Expected scores shaped [batch, classes] and one integer label per row")
                if np.any(y < 0) or np.any(y >= ref.shape[1]):
                    raise ValueError("Label outside class range")
                left = int(np.sum(ref.argmax(axis=1) == y))
                right = int(np.sum(values.argmax(axis=1) == y))
                if tuning_slice is not None:
                    if len(y) != 1:
                        raise ValueError("tuning_slice requires one classification sample per file")
                    report["reference_correct"].append(left)
                    report["candidate_correct"].append(right)
                ref_correct += left
                cand_correct += right
                report["sample_count"] += len(y)
            elif ref.dtype.kind == "f":
                if name not in specs:
                    raise ValueError(f"Missing numeric thresholds for output {name}")
                axis = specs[name].get("batch_axis")
                if axis is None:
                    samples = [(ref, values)]
                else:
                    if type(axis) is not int or not 0 <= axis < ref.ndim:
                        raise ValueError("Invalid output batch_axis")
                    samples = zip(np.moveaxis(ref, axis, 0), np.moveaxis(values, axis, 0))
                for left, right in samples:
                    if not _check_numeric(left, right, specs[name], report):
                        failed.add(name)
            elif name in specs and specs[name].get("dtype") != ref.dtype.name:
                raise ValueError(f"Declared output dtype differs for {name}")
            elif not np.array_equal(ref, values):
                report["nmse_comparable"] = False
                failed.add(name)

    if detection:
        report.update(metric_name=contract["metric"], direction="maximize", task_accuracy="measured",
                      sample_count=len(paths), **detection.finish(max_drop))
    elif task:
        n = report["sample_count"]
        drop = (ref_correct - cand_correct) / n
        report.update(metric_name="top1", direction="maximize", baseline=ref_correct / n,
                      candidate=cand_correct / n, drop=drop, passed=drop <= max_drop, task_accuracy="measured")
    else:
        # No normalized measurement exists for an all-zero or integer-only reference.
        report.setdefault("nmse_comparable", False)
        report.update(metric_name="worst_nmse", direction="minimize", sample_count=len(paths),
                      failed_outputs=sorted(failed), passed=not failed, task_accuracy="unverified")
        report["unverified"].append("task_accuracy")
    return report


def performance_contract(goal):
    config = goal.get("performance")
    if not isinstance(config, dict) or not {"warmup", "iterations", "repeats"} <= config.keys():
        raise ValueError("MISSING_INPUTS: performance requires warmup, iterations and repeats")
    if config.get("scope", "inference") != "inference" or _integer(config.get("concurrency", 1), "concurrency") != 1:
        raise ValueError("Only single-request inference measurement is supported")
    if config.get("objective", "min_p50_ms") != "min_p50_ms":
        raise ValueError("Unsupported performance objective")
    limits = config.get("constraints", {})
    if not isinstance(limits, dict) or set(limits) - {"max_p50_ms", "max_p95_ms"}:
        raise ValueError("Unsupported performance constraints")
    warmup = _integer(config["warmup"], "warmup", 0)
    iterations = _integer(config["iterations"], "iterations")
    repeats = _integer(config["repeats"], "repeats")
    for key in limits:
        _threshold(limits, key)
    return warmup, iterations, repeats, limits


def measure(candidate_path, goal, *, ep_lib=None, tuning_slice=None):
    """Warm up each shape and report the median of repeated uninstrumented ORT measurements."""
    warmup, iterations, repeats, limits = performance_contract(goal)
    paths = _paths(goal, "tuning", tuning_slice=tuning_slice)
    incremental = tuning_slice is not None and tuning_slice[0] > 0
    runner, names, buckets, report = _runner(candidate_path, goal, ep_lib, paths, incremental=incremental)
    results = []
    for shape, files in buckets.items():
        cases = [load_sample(p, names, goal["inputs"].get("format")) for p in files[:max(warmup, iterations)]]
        rounds = []
        for _ in range(repeats):
            for i in range(warmup):
                runner.run(None, cases[i % len(cases)])
            times = []
            for i in range(iterations):
                case = cases[i % len(cases)]
                start = perf_counter_ns()
                runner.run(None, case)
                times.append((perf_counter_ns() - start) / 1e6)
            p50, p95 = np.percentile(times, [50, 95])
            rounds.append({"p50_ms": float(p50), "p95_ms": float(p95)})
        results.append({"shape": dict(shape), "rounds": rounds, "cases": min(iterations, len(files)),
                        **{k: float(np.median([r[k] for r in rounds])) for k in ("p50_ms", "p95_ms")}})
    satisfied = all(row[k[4:]] <= limits[k] for k in limits for row in results)
    return {**report, "sample_count": sum(r["cases"] for r in results), "buckets": results,
            "p50_ms": float(np.mean([r["p50_ms"] for r in results])),
            "p95_ms": max(r["p95_ms"] for r in results),
            "passed": report["device_verified"] and satisfied, "constraints_met": satisfied}
