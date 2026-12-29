"""Re-rank screened candidates within a fixed P50 band using matched top-1 observations."""
import math

from . import workspace as ws
from .domain_propagation import DOMAIN_KINDS
from .mixed import write_json
from .policy import load_json
from .precision import digest


def check_pool(root, goal, initial):
    """Validate all cases up front without scoring anything outside the shared prefix."""
    from .evaluator import _paths, load_sample, sample_digests, tensor_fingerprint

    _paths(goal, "tuning", tuning_slice=(0, initial))
    paths = _paths(goal, "tuning")
    names = [p["name"] for p in load_json(root / "model_profile.json")["inputs"]]
    calibration = set(sample_digests(goal, "calibration")) if goal["inputs"].get("calibration") else set()
    seen, shapes = set(), set()
    for index, path in enumerate(paths):
        feed = load_sample(path, names, goal["inputs"].get("format"))
        shape = tuple(feed[name].shape for name in names)
        if index >= initial and shape not in shapes:
            raise ValueError("initial_samples must cover every input shape in the tuning pool")
        shapes.add(shape)
        signature = tensor_fingerprint(feed)
        if signature in seen:
            raise ValueError("Duplicate inputs in adaptive tuning pool")
        if signature in calibration:
            raise ValueError("Adaptive tuning inputs overlap calibration")
        seen.add(signature)
    return len(paths)


def _cost(row):
    return len(row["overrides"]) + sum(row.get("domain_counts", {}).values())


def _winner(rows, scores):
    # The latency limit is anchored once to the fastest feasible artifact.
    # Pairwise 'close enough' comparisons would allow the band to drift.
    return min((k for k in scores if scores[k]["passed"]),
               key=lambda k: (scores[k]["loss"], _cost(rows[k]), rows[k]["p50_ms"], rows[k]["model_bytes"], k),
               default=None)


def _compare(rows, reference, predictions, max_drop):
    n = len(reference)
    correct = sum(reference)
    scores = {}
    for key, values in predictions.items():
        hits = sum(values)
        loss = (correct - hits) / n
        scores[key] = dict(correct=hits, score=hits / n, loss=loss, passed=loss <= max_drop)
    best = _winner(rows, scores)
    # Paired disagreements estimate the noise of the *difference* in correct
    # counts. This is an expansion heuristic, not a sequential confidence bound.
    close = False
    if best is not None:
        for key, values in predictions.items():
            if key == best:
                continue
            gap = scores[best]["correct"] - scores[key]["correct"]
            different = sum(x != y for x, y in zip(predictions[best], values, strict=True))
            scores[key].update(disagreements=different, gap=gap)
            close |= gap <= 1.96 * math.sqrt(different)
    return dict(samples=n, reference_correct=correct, baseline=correct / n, scores=scores,
                selected=best, close=close)


def _append(paired, reference, predictions):
    first = next(iter(paired.values()))
    for key, part in paired.items():
        if (part["reference_correct"] != first["reference_correct"] or part["dataset"] != first["dataset"]
                or part["environment"] != first["environment"]
                or len(part["candidate_correct"]) != len(first["reference_correct"])):
            raise ValueError("EVIDENCE_MISMATCH: unmatched tuning cases, reference or environment")
        predictions[key].extend(part["candidate_correct"])
    reference.extend(first["reference_correct"])


def _extend(root, state, goal, args, protocol, rows, start, end):
    """Spend one evaluation per finalist. Do not rank a partially measured round."""
    from .autoquant import _expired
    from .evaluator import dataset_fingerprint, evaluate_pair

    kind, reserve = ("board_trials", 1) if args.ep_lib else ("local_trials", 0)
    cache = state.setdefault("tuning_extensions", {})
    ids = {k: digest([protocol, k, state["candidates"][k]["manifest_digest"], start, end]) for k in rows}
    needed = sum(identity not in cache for identity in ids.values())
    if state["used"][kind] + needed + reserve > goal.get("budget", {}).get(kind, math.inf):
        return None, kind
    expected = dataset_fingerprint(goal, tuning_slice=(start, end))
    paired = {}
    for key, identity in ids.items():
        if identity not in cache:
            if _expired(state, goal):
                return None, "wall_time_s"
            folder = ws._candidate(root, state, key)
            ws._spend(root, state, goal, kind, reserve=reserve)
            result = evaluate_pair(goal["model"], folder / "model.onnx", goal, split="tuning",
                                   ep_lib=args.ep_lib, tuning_slice=(start, end))
            if _expired(state, goal):
                return None, "wall_time_s"
            if result["dataset_fingerprint"] != expected:
                raise ValueError("EVIDENCE_MISMATCH: tuning extension data changed")
            if args.ep_lib and not result["device_verified"]:
                raise ValueError("EVIDENCE_MISMATCH: unverified tuning device")
            part = dict(reference_correct=result["reference_correct"], candidate_correct=result["candidate_correct"],
                        dataset=result["dataset_fingerprint"], environment=ws._environment(goal, result))
            cache[identity] = {"data": part, "digest": digest([identity, part])}
            write_json(root / "state.json", state)
        saved = cache[identity]
        part = saved["data"]
        if (saved["digest"] != digest([identity, part]) or part["dataset"] != expected
                or len(part["reference_correct"]) != end - start
                or part["environment"] != rows[key]["paired"]["environment"]):
            raise ValueError("EVIDENCE_MISMATCH: stale tuning extension")
        paired[key] = part
    return paired, None


def select_finalist(root, state, goal, args, protocol, history):
    """Keep the initial frontier comparable. Refine only the final selection."""
    feasible = [t for t in history if t["feasible"]]
    tolerance = args.latency_tolerance
    fastest = min((t["p50_ms"] for t in feasible), default=None)
    limit = fastest * (1 + tolerance) if feasible else None
    # Account for one rounding step at the inclusive boundary (e.g. .009 * 1.01).
    bound = math.nextafter(limit, math.inf) if feasible and tolerance else limit
    rows = {t["candidate"]: t for t in feasible if t["p50_ms"] <= bound}
    # Older workspaces and fixed policies have no per-trial domain counters.
    # Read their verified reports without changing the signed screening history.
    for key, row in rows.items():
        if "domain_counts" not in row:
            report_path = ws._candidate(root, state, key) / "precision_report.json"
            counts = load_json(report_path).get("domain_propagation", {})
            rows[key] = dict(row, domain_counts={name: counts.get(name, 0) for name in DOMAIN_KINDS})
    report = dict(latency_tolerance=tolerance, limit_ms=limit, shortlist=list(rows),
                  rewrite_counts={k: _cost(t) for k, t in rows.items()}, selected=None, rounds=[])
    if not rows:
        return dict(report, stop_reason="no_feasible_candidate")
    if args.initial_samples is None:
        scores = {k: dict(loss=t["loss"], score=t["score"], passed=True) for k, t in rows.items()}
        return dict(report, selected=_winner(rows, scores), scores=scores, stop_reason="fixed_samples")

    from .evaluator import dataset_fingerprint

    reference, predictions = [], {k: [] for k in rows}
    paired = {key: row["paired"] for key, row in rows.items()}
    expected = dataset_fingerprint(goal, tuning_slice=(0, args.initial_samples))
    if any(p["dataset"] != expected or len(p["reference_correct"]) != args.initial_samples for p in paired.values()):
        raise ValueError("EVIDENCE_MISMATCH: tuning prefix data changed")
    while True:
        _append(paired, reference, predictions)
        summary = _compare(rows, reference, predictions, goal["accuracy"]["max_drop"])
        report["rounds"].append(dict(summary, slice_fingerprint=next(iter(paired.values()))["dataset"]))
        n = len(reference)
        if len(rows) == 1:
            reason = "single_candidate"
        elif summary["selected"] is None:
            reason = "accuracy"
        elif not summary["close"]:
            reason = "separated"
        elif n >= args.pool_size:
            reason = "pool_exhausted"
        else:
            paired, reason = _extend(root, state, goal, args, protocol, rows, n, min(n * 2, args.pool_size))
            if reason is None:
                continue
        return dict(report, selected=summary["selected"], samples=n, scores=summary["scores"],
                    initial_samples=args.initial_samples, pool_size=args.pool_size, stop_reason=reason,
                    additional_evaluations=(len(report["rounds"]) - 1) * len(rows))
