"""Budgeted ONNX precision search. All proposals are relative to one immutable V3 policy."""
from collections import Counter
import math
from pathlib import Path
import time
from types import SimpleNamespace

from . import workspace as ws
from .agent_v3 import authorize, build_environment
from .autoquant_search import domain_proposals, proposals
from .bundle import sha256_file
from .domain_propagation import DOMAIN_KINDS, enabled_domains
from .mixed import write_json
from .policy import load_json, read_config
from .precision import digest, plan_model, policy_digest
from .precision_v3 import FLOAT_MODES


def autotune(*, goal=None, workspace=None, config=None, profiles=None, groups=None, max_trials=12,
             max_model_bytes=None, ep_lib=None, finalize=False, output=None, search_domains=None,
             latency_tolerance=None, initial_samples=None):
    """Search a new goal file or an existing workspace.

    Set search_domains=True for every domain rewrite or pass a list of names
    to vary only those axes. latency_tolerance is a relative P50 margin.
    initial_samples enables adaptive top-1 evaluation on a tuning-list prefix.
    Only explicit finalization scores the holdout.
    """
    from .evaluator import _integer, performance_contract

    if (goal is None) == (workspace is None):
        raise ValueError("Supply exactly one of goal or workspace")
    if search_domains is not None:
        if isinstance(search_domains, tuple):
            search_domains = list(search_domains)
        search_domains = enabled_domains(search_domains)
        if search_domains and groups is not None:
            raise ValueError("Domain search is global. Omit --groups or use a fixed domain policy.")
    if initial_samples is not None:
        _integer(initial_samples, "initial_samples")
        if latency_tolerance is None:
            latency_tolerance = 0.01
    if latency_tolerance is not None:
        if type(latency_tolerance) not in (float, int) or not 0 <= latency_tolerance <= 1:
            raise ValueError("latency_tolerance must be a fraction between 0 and 1")
        latency_tolerance = float(latency_tolerance)
    _integer(max_trials, "max_trials")
    if max_model_bytes is not None:
        _integer(max_model_bytes, "max_model_bytes")
    if type(finalize) is not bool or (finalize and not ep_lib) or (output is not None and not finalize):
        raise ValueError("Delivery requires --finalize and --ep-lib")
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):
        raise ValueError("Choose a new output directory")
    for key, values in (("profiles", profiles), ("groups", groups)):
        if values is not None and (not isinstance(values, (tuple, list)) or not values
                                   or not all(isinstance(v, str) and v for v in values)
                                   or len(values) != len(set(values))):
            raise ValueError(f"Expected unique nonempty {key}")
    if config is not None:
        config = read_config(config)
        if config["schema_version"] != 3:
            raise ValueError("AutoQuant requires policy v3")
    if goal is not None:
        request = load_json(goal)
        if request.get("schema_version") != 2:
            raise ValueError("AutoQuant requires goal v2")
        performance_contract(request)
        if initial_samples is not None and request.get("accuracy", {}).get("evaluator_id") != "classification.top1":
            raise ValueError("initial_samples requires classification.top1")
        root = (Path(goal).resolve().parent / request["workspace"]).resolve()
    else:
        root = Path(workspace).resolve(strict=True)
    if output is not None:
        dest = Path(output).resolve()
        if dest in (root, *root.parents) or root in dest.parents:
            raise ValueError("Choose a delivery directory outside the workspace")
    if goal is not None:
        workspace = ws.prepare(goal)["workspace"]
    args = SimpleNamespace(workspace=Path(workspace), config=config, profiles=profiles, groups=groups,
                           max_trials=max_trials, max_model_bytes=max_model_bytes, ep_lib=ep_lib,
                           finalize=finalize, output=output, search_domains=search_domains,
                           latency_tolerance=latency_tolerance, initial_samples=initial_samples)
    return ws.run_workspace("autotune", args)


def _default_config(root, goal, tokens):
    """Start with a floating control and use only the algorithms authorized by the goal."""
    profiles = {k: v for k, v in goal["profiles"].items() if tokens is None or k in tokens}
    cfg = {"schema_version": 3, "precision_policy": {"default": "fp32", "profiles": profiles}}
    if any(p["mode"] == "static_int8" for p in profiles.values()):
        path = goal["inputs"].get("calibration")
        if not path:
            raise ValueError("MISSING_INPUTS: static search requires goal.inputs.calibration")
        inputs = load_json(root / "model_profile.json")["inputs"]
        fmt = goal["inputs"].get("format", "npy" if len(inputs) == 1 else "npz")
        if fmt not in ("npy", "npz") or (fmt == "npy" and len(inputs) != 1):
            raise ValueError("Use NPY for a single input or named NPZ for multiple inputs")
        cfg["calibration_parameters"] = {
            "calibration_type": "minmax", "calibration_device": "cpu", "calibration_step": 128,
            "input_parameters": [{"input_name": x["name"], "file_type": fmt, "data_list_path": path} for x in inputs]}
        cfg["quantization_parameters"] = {"finetune_level": 0}
    return cfg


def _seed(root, state, goal, args):
    config = args.config
    if config is None and state["current"]:
        record = load_json(root / "plans" / (state["current"] + ".json"))
        config = record["config"]
        if plan_model(goal["model"], config) != record["plan"] or record["plan"]["digest"] != state["current"]:
            raise ValueError("STALE_PLAN: seed policy or plan changed")
    if config is None:
        config = _default_config(root, goal, args.profiles)
    plan = ws._plan(root, state, goal, SimpleNamespace(config=config, patch=None))
    profiles = config["precision_policy"].get("profiles", {})
    tokens = list(args.profiles) if args.profiles is not None else [*profiles, "fp32", "fp16"]
    unknown = set(tokens) - set(profiles) - set(FLOAT_MODES)
    if unknown:
        raise ValueError(f"ROUTE_CONFLICT: profiles absent from the seed policy: {sorted(unknown)}")
    if args.groups and set(args.groups) - {n["group_id"] for n in plan["nodes"]}:
        raise ValueError("STALE_PLAN: unknown group ID")
    if (any(profiles.get(t, {}).get("mode") == "static_int8" for t in tokens)
            and not config.get("calibration_parameters", {}).get("input_parameters")):
        raise ValueError("MISSING_INPUTS: include calibration inputs in the static seed policy")
    if args.search_domains and (config.get("model_parameters", {}).get("operator_set") == "v2"
                                or not any(p["mode"] == "static_int8" for p in profiles.values())):
        raise ValueError("Domain search requires an extended v3 static INT8 profile")
    initial = enabled_domains(config.get("quantization_parameters", {}).get("propagate_domains", False))
    return plan, profiles, tokens, initial


def _child(root, state, goal, seed, edits, domains=None):
    if edits:
        patch = {"schema_version": 2, "base_plan_digest": seed["digest"],
                 "overrides": [{"group_id": g, "use": use} for g, use in sorted(edits.items())]}
        cfg = ws._patch(root, state, patch)
    elif domains is None:
        return seed
    else:
        cfg = load_json(root / "plans" / (seed["digest"] + ".json"))["config"]
        if policy_digest(cfg) != seed["config_digest"]:
            raise ValueError("STALE_PLAN: modified domain search seed")
    if domains is not None:
        cfg.setdefault("quantization_parameters", {})["propagate_domains"] = list(domains) or False
        cfg = read_config(cfg)
    plan = plan_model(goal["model"], cfg)
    authorize(goal, cfg, plan)
    for original, node in zip(seed["nodes"], plan["nodes"], strict=True):
        if node["use"] != edits.get(original["group_id"], original["use"]):
            raise ValueError("STALE_PLAN: override changed another group")
    path = root / "plans" / (plan["digest"] + ".json")
    if not path.exists():
        write_json(path, {"plan": plan, "config": cfg, "parent": seed["digest"]})
    return plan


def _feedback(row):
    if "error" in row or "duplicate_of" in row:
        return None
    return {"feasible": row["feasible"], "loss": row.get("loss", math.inf),
            "latency": row.get("p50_ms", math.inf), "size": row["model_bytes"]}


def _rank(trials):
    """Minimize task drop (or worst NMSE), P50 and serialized bytes under hard constraints."""
    points = {t["candidate"]: (t["loss"], t["p50_ms"], t["model_bytes"]) for t in trials if t["feasible"]}
    if not points:
        return dict(pareto=[], best_accuracy=None, best_latency=None, best_balanced=None, selected=None)

    def dominates(a, b):
        return a != b and all(x <= y for x, y in zip(a, b))

    front = sorted(k for k, p in points.items() if not any(dominates(q, p) for q in points.values()))
    best_accuracy = min(front, key=lambda k: points[k])
    best_latency = min(front, key=lambda k: (points[k][1], points[k][0], points[k][2]))
    bounds = [(min(v), max(v)) for v in zip(*(points[k] for k in front))]

    def regret(key):
        relative = [(x - lo) / (hi - lo) for x, (lo, hi) in zip(points[key], bounds) if hi > lo]
        return max(relative, default=0), sum(relative), points[key][1]

    return dict(pareto=front, best_accuracy=best_accuracy, best_latency=best_latency,
                best_balanced=min(front, key=regret), selected=best_latency)


def _expired(state, goal):
    return time.time() - state["started"] >= goal.get("budget", {}).get("wall_time_s", math.inf)


def _limit(state, goal, key, device):
    for kind, reserve in (("full_conversions", 1), ("board_trials", 1) if device else ("local_trials", 0)):
        if kind == "full_conversions" and key in state["candidates"]:
            continue
        if state["used"][kind] + reserve >= goal.get("budget", {}).get(kind, math.inf):
            return kind
    return None


def _trial(root, state, goal, plan, args, row, history):
    from .evaluator import evaluate_pair, measure

    key = plan["digest"]
    row.update(candidate=key, counts=dict(Counter(n["precision"] for n in plan["nodes"])),
               uses=dict(Counter(n["use"] for n in plan["nodes"])))
    artifact = ws._quantize(root, state, goal, key)
    model = Path(artifact["model"])
    row.update(model_bytes=model.stat().st_size, cache_hit=artifact["cache_hit"])
    if args.search_domains:
        report = load_json(model.parent / "precision_report.json")
        counts = report.get("domain_propagation", {})
        row["domain_counts"] = {k: counts.get(k, 0) for k in DOMAIN_KINDS}
        row["model_sha256"] = load_json(artifact["manifest"])["model_sha256"]
        for previous in history:
            if previous.get("model_sha256") == row["model_sha256"] and "duplicate_of" not in previous:
                row.update(duplicate_of=previous["candidate"], reason="identical_model")
                return
    if args.max_model_bytes is not None and row["model_bytes"] > args.max_model_bytes:
        row.update(reason="max_model_bytes")
        return
    if _expired(state, goal):
        row.update(reason="wall_time_s")
        return
    if args.ep_lib:
        ws._spend(root, state, goal, "board_trials", reserve=1)
    else:
        ws._spend(root, state, goal, "local_trials")
    subset = {"tuning_slice": (0, args.initial_samples)} if args.initial_samples is not None else {}
    accuracy = evaluate_pair(goal["model"], model, goal, split="tuning", ep_lib=args.ep_lib, **subset)
    accuracy["environment"] = ws._environment(goal, accuracy)
    record = state["candidates"][key]
    record.pop("performance", None)
    if subset:
        if accuracy["dataset_fingerprint"] != args.prefix_digest:
            raise ValueError("EVIDENCE_MISMATCH: initial tuning inputs changed")
        row["paired"] = {k: accuracy.pop(k) for k in ("reference_correct", "candidate_correct")}
        row["paired"].update(environment=accuracy["environment"], dataset=accuracy["dataset_fingerprint"])
    record["evaluation"] = accuracy
    row.update(metric=accuracy["metric_name"], baseline=accuracy["baseline"], score=accuracy["candidate"],
               samples=accuracy["sample_count"], accuracy_passed=accuracy["passed"])
    if not accuracy.get("nmse_comparable", True):
        row.update(reason="incomparable_nmse")
        return
    row["loss"] = (accuracy["baseline"] - accuracy["candidate"]
                   if accuracy["direction"] == "maximize" else accuracy["candidate"])
    if not accuracy["passed"]:
        row.update(reason="accuracy")
        return
    if _expired(state, goal):
        row.update(reason="wall_time_s")
        return
    perf = measure(model, goal, ep_lib=args.ep_lib, **subset)
    if (ws._environment(goal, perf) != accuracy["environment"]
            or (args.ep_lib and not (perf["device_verified"] and accuracy["device_verified"]))):
        raise ValueError("EVIDENCE_MISMATCH: runtime changed during trial")
    record["performance"] = perf
    row.update(p50_ms=perf["p50_ms"], p95_ms=perf["p95_ms"], feasible=perf["constraints_met"],
               device_verified=perf["device_verified"], providers=perf.get("providers", []))
    if not row["feasible"]:
        row.update(reason="performance")


def _explore(root, state, goal, args, seed, stream, protocol, initial):
    history = state.setdefault("searches", {}).setdefault(protocol, [])
    checks = state.setdefault("search_digests", {})
    if (history or protocol in checks) and checks.get(protocol) != digest(history):
        raise ValueError("EVIDENCE_MISMATCH: modified search history")
    if args.max_trials < len(history):
        raise ValueError("max_trials is a cumulative limit below completed trials")
    # Replaying feedback restores the generator's exact incumbent without remeasuring it.
    edits, domains = next(stream)
    for row in history:
        if edits != row["overrides"] or (args.search_domains and list(domains) != row.get("domains")):
            raise ValueError("STALE_PLAN: saved trial no longer matches search sequence")
        if "paired" in row and row["paired"]["dataset"] != args.prefix_digest:
            raise ValueError("EVIDENCE_MISMATCH: saved screening cases changed")
        if row.get("cache_hit") is not None:
            plan = _child(root, state, goal, seed, edits, domains if domains != initial else None)
            if plan["digest"] != row["candidate"] or row["candidate"] not in state["candidates"]:
                raise ValueError("EVIDENCE_MISMATCH: cached trial belongs to a different candidate")
            ws._quantize(root, state, goal, row["candidate"])
        try:
            edits, domains = stream.send(_feedback(row))
        except StopIteration:
            return "exhausted"
    while len(history) < args.max_trials:
        if _expired(state, goal):
            return "wall_time_s"
        row = {"overrides": edits, "feasible": False}
        if args.search_domains:
            row["domains"] = list(domains)
        try:
            plan = _child(root, state, goal, seed, edits, domains if domains != initial else None)
            limit = _limit(state, goal, plan["digest"], args.ep_lib)
            if limit:
                return limit
            _trial(root, state, goal, plan, args, row, history)
        except Exception as exc:
            # EP and ONNX failures have runtime-specific exception types. Preserve diagnostics
            # for an unsupported candidate, but never mask corrupt state or changed evidence.
            runtime_error = (isinstance(exc, (ValueError, RuntimeError))
                             or type(exc).__module__.startswith(("onnx.", "onnxruntime.")))
            if (not runtime_error or
                    str(exc).startswith(("EVIDENCE_MISMATCH:", "STALE_", "BUDGET_EXHAUSTED:", "LOCK_CONFLICT:",
                                         "ROUTE_CONFLICT:", "MISSING_INPUTS:"))):
                raise
            row.update(reason="execution", error=f"{type(exc).__name__}: {exc}")
        if _expired(state, goal):
            row.update(reason="wall_time_s", feasible=False)
        history.append(row)
        checks[protocol] = digest(history)
        write_json(root / "state.json", state)
        if _expired(state, goal):
            return "wall_time_s"
        try:
            edits, domains = stream.send(_feedback(row))
        except StopIteration:
            return "exhausted"
    return "max_trials"


def search(root, state, goal, args):
    """Run inside the workspace lock. Never learn from or rank by final validation."""
    from .evaluator import performance_contract, probe_device

    if goal["schema_version"] != 2:
        raise ValueError("AutoQuant requires goal v2")
    performance_contract(goal)
    report = root / "autotune.json"
    if report.is_symlink() or (report.exists() and (
            not report.is_file() or state.get("autotune_report") != sha256_file(report))):
        raise ValueError("EVIDENCE_MISMATCH: workspace/autotune.json already exists or was modified")
    if args.initial_samples is not None:
        from .adaptive import check_pool
        from .evaluator import dataset_fingerprint

        args.pool_size = check_pool(root, goal, args.initial_samples)
        args.prefix_digest = dataset_fingerprint(goal, tuning_slice=(0, args.initial_samples))
    device = None
    if args.ep_lib:
        missing = ws._preflight(goal, args.ep_lib)
        if missing:
            return missing
        device = probe_device(args.ep_lib)
    seed, profiles, tokens, initial = _seed(root, state, goal, args)
    protocol = digest(["autoquant-v1", seed["digest"], tokens, sorted(args.groups or []),
                       args.max_model_bytes, build_environment(), device, state["goal_digest"]])
    stream = proposals(seed, tokens, args.groups, allow_mixed=goal["allow_mixed"], profiles=profiles)
    if args.search_domains:
        protocol = digest([protocol, "domain-search-v1", args.search_domains])
    if args.initial_samples is not None:
        protocol = digest([protocol, "top1-prefix-v1", args.initial_samples])
    stream = domain_proposals(stream, seed, profiles, initial, args.search_domains or ())
    stop = _explore(root, state, goal, args, seed, stream, protocol, initial)
    history = state["searches"][protocol]
    ranked = _rank(history)
    if args.latency_tolerance is not None:
        from .adaptive import select_finalist

        ranked["selection"] = select_finalist(root, state, goal, args, protocol, history)
        ranked["selected"] = ranked["selection"]["selected"]
    key = ranked["selected"]
    status = "searched" if key else "infeasible"
    if not key and all("error" in row for row in history if "duplicate_of" not in row):
        status = "failed" if history else "pending"
    if not key and stop == "wall_time_s":
        status = "pending"
    public_trials = [{k: v for k, v in row.items() if k != "paired"} for row in history]
    result = dict(ranked, state=status, scope="spacemit.ort_default" if device else "cpu", device=device,
                  workspace=str(root), seed=seed["digest"], protocol=protocol, profiles=tokens,
                  groups=args.groups, max_model_bytes=args.max_model_bytes, max_trials=args.max_trials,
                  stop_reason=stop, trials=public_trials, used=state["used"].copy(), runtime_precision="unverified")
    if args.search_domains:
        result.update(search_domains=list(args.search_domains), selected_domains=next(
            (t["domains"] for t in history if t.get("candidate") == key and t["feasible"]), None))
    if key:
        folder = ws._candidate(root, state, key)
        result.update(model=str(folder / "model.onnx"), manifest=str(folder / "manifest.json"),
                      plan=str(root / "plans" / (key + ".json")))
        if args.finalize:
            if _expired(state, goal):
                result.update(state="pending", stop_reason="wall_time_s")
            else:
                # Recheck data and source after a potentially long search, before sealing.
                ws.check_inputs(goal, state)
                acceptance = ws._finalize(root, state, goal, key, folder, args.ep_lib)
                result.update(acceptance=acceptance, state=acceptance["state"], used=state["used"].copy())
                if args.output and acceptance["state"] == "delivered":
                    result.update(ws._export(state, folder, args.output))
    write_json(report, result)
    state["autotune_report"] = sha256_file(report)
    return result
