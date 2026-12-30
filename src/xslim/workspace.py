"""Disk-backed experimental runs. One writer, immutable candidates and a sealed holdout."""
import json
import math
import sqlite3
import shutil
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from .agent_v3 import authorize, build_environment, build_identity, knowledge_route, prepare_profiles
from .bundle import checked_manifest, freeze, replay, sha256_file
from .mixed import apply_plan, atomic_write, write_json
from .policy import load_json, read_config
from .precision import digest, inspect_model, plan_model, policy_digest, read_model


def _data_identity(goal):
    from .evaluator import check_detection_splits, dataset_fingerprint, sample_digests

    data = goal["inputs"]
    splits = ["tuning", "validation"] + (["calibration"] if data.get("calibration") else [])
    results = {key: dataset_fingerprint(goal, key) for key in splits}
    check_detection_splits(goal)
    holdout = set(sample_digests(goal, "validation"))
    if any(holdout.intersection(sample_digests(goal, s)) for s in splits if s != "validation"):
        raise ValueError("Validation inputs overlap tuning or calibration")
    return results


def _environment(goal, report=None):
    import onnxruntime as ort
    from .evaluator import SESSION_CONFIG
    report = report or {}
    return digest([goal["target"], report.get("backend", "cpu"), report.get("ep_sha256"),
                   report.get("ort_version", ort.__version__), report.get("ep_device_id"),
                   report.get("session_config", SESSION_CONFIG)])


def _recommendations(profile, goal, root):
    from .knowledge import KnowledgeStore
    mode = goal.get("knowledge", {}).get("mode", "shared_local")
    store = KnowledgeStore(mode, readonly=True, project=root.parent)
    accuracy = goal["accuracy"]
    metric = accuracy.get("metric") if accuracy["kind"] == "task" else "worst_nmse"
    routes = goal.get("routes")
    if goal["schema_version"] == 2:
        route = knowledge_route(goal["profiles"])
        routes = [route] if route else []
    return {route: store.suggest(profile, route=route, metric=accuracy["kind"], metric_name=metric,
                                 environment=_environment(goal), capabilities=["fp16", "local_replay"])
            for route in routes}


def prepare(path):
    goal = load_json(path)
    base = Path(path).resolve().parent
    if type(goal.get("schema_version")) is not int:
        raise ValueError("Invalid goal schema")
    if goal["schema_version"] == 2:
        prepare_profiles(goal)
    elif goal.get("schema_version") != 1 or not goal.get("routes") or not set(
            goal["routes"]) <= {"none", "dynamic", "static"}:
        raise ValueError("Invalid goal schema or routes")
    if goal.get("target", {}).get("runner") != "spacemit.ort_default":
        raise ValueError("Expected target.runner spacemit.ort_default")
    if goal.get("accuracy", {}).get("kind") not in {"task", "numeric"}:
        raise ValueError("Specify task or numeric acceptance criteria")
    if goal.get("knowledge", {}).get("mode", "shared_local") not in ("shared_local", "project", "isolated"):
        raise ValueError("Unknown knowledge scope")
    for name, limit in goal.get("budget", {}).items():
        if name not in ("wall_time_s", "full_conversions", "board_trials", "local_trials"):
            raise ValueError(f"Unknown budget {name}")
        if type(limit) is not int or limit < 1:
            raise ValueError(f"Invalid budget for {name}")
    root = (base / goal["workspace"]).resolve()
    goal["workspace"] = str(root)
    goal["model"] = str((base / goal["model"]).resolve())
    for split in ("calibration", "tuning", "validation", "labels", "annotations"):
        if goal["inputs"].get(split):
            goal["inputs"][split] = str((base / goal["inputs"][split]).resolve())
    from .model_io import is_large_model
    if is_large_model(goal["model"]):
        raise ValueError("UNSUPPORTED_MODEL: use standalone conversion for disk-backed models")
    profile = inspect_model(goal["model"])
    identity = _data_identity(goal)
    state = {"run_id": uuid4().hex, "goal_digest": digest(goal), "data": identity, "source": profile["fingerprint"],
             "state": "prepared", "current": None, "started": time.time(), "candidates": {},
             "used": {"full_conversions": 0, "board_trials": 0, "local_trials": 0}}
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "goal.json", goal)
    write_json(root / "model_profile.json", profile)
    write_json(root / "state.json", state)
    result = {"workspace": str(root), **state}
    try:
        result["recommendations"] = _recommendations(profile, goal, root)
    except (ValueError, OSError, sqlite3.Error) as exc:
        result["knowledge_warning"] = str(exc)
    return result


def _spend(root, state, goal, kind, reserve=0):
    used = state["used"]
    limit = goal.get("budget", {}).get(kind)
    if limit is not None and used[kind] + reserve >= limit:
        raise ValueError(f"BUDGET_EXHAUSTED: {kind} (reserve {reserve})")
    used[kind] += 1
    write_json(root / "state.json", state)


def _patch(root, state, patch):
    parent = state["current"]
    if not parent or patch.get("base_plan_digest") != parent:
        raise ValueError("STALE_PLAN: a patch must reference the current plan")
    current = load_json(root / "plans" / f"{parent}.json")
    cfg = current["config"]
    if patch.get("schema_version") != {2: 1, 3: 2}[current["plan"]["schema_version"]]:
        raise ValueError("STALE_PLAN: patch version does not match the parent")
    if current["plan"]["digest"] != parent or digest({k: v for k, v in current["plan"].items() if k != "digest"}) != parent:
        raise ValueError("STALE_PLAN: modified parent")
    if current["plan"]["schema_version"] == 3 and policy_digest(cfg) != current["plan"]["config_digest"]:
        raise ValueError("STALE_PLAN: modified policy")
    rules = cfg["precision_policy"].setdefault("rules", [])
    groups = {n["group_id"]: n for n in current["plan"]["nodes"]}
    edits = patch.get("overrides")
    if not edits or set(patch) != {"base_plan_digest", "schema_version", "overrides"}:
        raise ValueError("Expected a non-empty precision patch")
    seen = set()
    for edit in edits:
        if set(edit) != {"group_id", "use"} or edit["group_id"] in seen:
            raise ValueError("Expected one use override per group")
        if edit["group_id"] not in groups:
            raise ValueError("STALE_PLAN: unknown group")
        node = groups[edit["group_id"]]
        seen.add(node["group_id"])
        if node["locked"] or edit["use"] not in node["allowed"]:
            raise ValueError(f"LOCK_CONFLICT: {node['id']} does not allow this edit")
        explicit = [r for r in rules if r["match"].get("node_id") == node["id"] or
                    (node["name"] and r["match"].get("name") == node["name"])]
        if explicit:
            for rule in explicit:
                rule["use"] = edit["use"]
        else:
            rules.append({"id": "override_" + node["id"], "match": {"node_id": node["id"]}, "use": edit["use"]})
    return cfg


def _plan(root, state, goal, args):
    cfg = _patch(root, state, load_json(args.patch)) if args.patch else read_config(args.config)
    if cfg["model_parameters"].get("external_data") == "external":
        raise ValueError("Workspace bundles require inline artifacts. Repack the verified export separately.")
    params = cfg["model_parameters"]
    if params.get("onnx_model", goal["model"]) != goal["model"]:
        raise ValueError("EVIDENCE_MISMATCH: different source model")
    params["onnx_model"] = goal["model"]
    if "calibration_parameters" in cfg:
        inputs = cfg["calibration_parameters"]["input_parameters"]
        if any(i["data_list_path"] != goal["inputs"].get("calibration") for i in inputs):
            raise ValueError("EVIDENCE_MISMATCH: use calibration list from goal")
    plan = plan_model(goal["model"], cfg)
    authorize(goal, cfg, plan)
    key = plan["digest"]
    path = root / "plans" / f"{key}.json"
    if not path.exists():
        write_json(path, {"plan": plan, "config": cfg, "parent": state["current"] if args.patch else None})
    state.update(current=key, state="searching")
    return plan


def _candidate(root, state, key):
    info = state["candidates"].get(key)
    if info is None:
        raise ValueError("Run quantize for the selected plan first")
    folder = root / "candidates" / key
    manifest = folder / "manifest.json"
    if sha256_file(manifest) != info["manifest_digest"]:
        raise ValueError("EVIDENCE_MISMATCH: candidate manifest changed")
    checked_manifest(manifest)
    return folder


def _recover(root, state):
    pending = state.get("publishing")
    if not pending:
        return
    key = pending["key"]
    folder = root / "candidates" / key
    if folder.exists():
        info = checked_manifest(folder / "manifest.json")
        if (info["plan_digest"] != key or info["source_sha256"] != state["source"]
                or sha256_file(folder / "manifest.json") != pending["manifest_digest"]):
            raise ValueError("EVIDENCE_MISMATCH: incomplete published trial")
        state["candidates"][key] = {"manifest_digest": pending["manifest_digest"]}
    del state["publishing"]
    write_json(root / "state.json", state)


def _quantize(root, state, goal, key):
    cached = key in state["candidates"]
    record = load_json(root / "plans" / f"{key}.json")
    cache = None
    if goal["schema_version"] == 2:
        if record["plan"]["digest"] != key or policy_digest(record["config"]) != record["plan"]["config_digest"]:
            raise ValueError("STALE_PLAN: modified policy or plan")
        environment = build_environment()
        scope, build = build_identity(environment, state["data"], record["config"], record["plan"])
        cache = root / "region-cache" / scope
        if cached:
            manifest = checked_manifest(_candidate(root, state, key) / "manifest.json")
            if manifest.get("build_digest") != build:
                raise ValueError("STALE_BUILD: conversion environment changed; start a fresh workspace")
    if not cached:
        m = read_model(goal["model"])
        plan = plan_model(m, record["config"])
        authorize(goal, record["config"], plan)
        if plan != record["plan"] or plan["digest"] != key:
            raise ValueError("STALE_PLAN: regenerate a plan for this source")
        _spend(root, state, goal, "full_conversions", reserve=1)
        out, report = apply_plan(m, plan, record["config"], region_cache=cache)
        if cache is not None:
            report.update(build_digest=build, environment=environment, calibration_used=plan["calibration_required"])
        folder = root / "candidates" / key
        folder.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            staging = Path(tmp)
            atomic_write(staging / "model.onnx", out.SerializeToString(deterministic=True))
            freeze(staging, m, plan, report, out)
            state["publishing"] = {"key": key, "manifest_digest": sha256_file(staging / "manifest.json")}
            write_json(root / "state.json", state)
            staging.rename(folder)
        _recover(root, state)
    folder = _candidate(root, state, key)
    return {"candidate": key, "cache_hit": cached, "model": str(folder / "model.onnx"),
            "manifest": str(folder / "manifest.json")}


def _learn(root, state, key, goal):
    """Learn only attributable, single-role tuning comparisons, never validation scores."""
    from .knowledge import KnowledgeStore

    record = load_json(root / "plans" / f"{key}.json")
    parent = record["parent"]
    if parent not in state["candidates"] or "evaluation" not in state["candidates"][parent]:
        return
    left = state["candidates"][parent]["evaluation"]
    right = state["candidates"][key]["evaluation"]
    environment = ("metric_name", "backend", "ep_sha256", "ep_device_id", "ort_version",
                   "device_verified", "dataset_fingerprint", "session_config")
    if any(left.get(k) != right.get(k) for k in environment):
        return
    if goal["accuracy"]["kind"] == "numeric" and not all(r.get("nmse_comparable") for r in (left, right)):
        return
    if goal["schema_version"] == 2:
        route = knowledge_route(goal["profiles"])
        if not route:
            return
    else:
        route = record["plan"]["int8_mode"]
    before = load_json(root / "plans" / f"{parent}.json")["plan"]
    after = record["plan"]
    changes = [i for i, (a, b) in enumerate(zip(before["nodes"], after["nodes"])) if a["profile"] != b["profile"]]
    if len(changes) != 1:
        return
    index = changes[0]
    if before["nodes"][index]["precision"] == after["nodes"][index]["precision"]:
        return
    profile = load_json(root / "model_profile.json")
    roles = [(m["pattern"], role) for m in profile["structure"]["matches"]
             for role, i in m["roles"].items() if i == index]
    if len(roles) != 1:
        return
    mode = goal.get("knowledge", {}).get("mode", "shared_local")
    protocol = digest([state["data"]["tuning"], goal["accuracy"], goal["target"], right["backend"]])
    previous = before["nodes"][index]["precision"]
    use = after["nodes"][index]["precision"]
    if "preserve" in (previous, use):
        return
    event = {
        "run_id": state["run_id"], "trial_id": key, "model_fingerprint": state["source"],
        "route": route, "pattern": roles[0][0], "role": roles[0][1],
        "previous": "int8" if previous.endswith("_int8") else previous,
        "use": "int8" if use.endswith("_int8") else use,
        "metric": goal["accuracy"]["kind"], "metric_name": right["metric_name"], "direction": right["direction"],
        "environment": right["environment"], "status": "ok",
        "baseline": {"sample_count": left["sample_count"], "value": left["candidate"], "protocol_id": protocol},
        "candidate": {"sample_count": right["sample_count"], "value": right["candidate"], "protocol_id": protocol},
    }
    return KnowledgeStore(mode, project=root.parent).record(event)



def _verify(source, model, goal, ep_lib):
    from .evaluator import evaluate_pair, measure

    accuracy = evaluate_pair(source, model, goal, split="validation", ep_lib=ep_lib)
    performance = measure(model, goal, ep_lib=ep_lib)
    if any(accuracy.get(k) != performance.get(k) for k in ("ep_sha256", "ort_version", "ep_device_id")):
        raise ValueError("EVIDENCE_MISMATCH: runtime changed during acceptance")
    verified = (accuracy["device_verified"] and performance["device_verified"]
                and not goal["target"].get("runtime_precision_required"))
    state = "pending"
    if verified:
        state = "delivered" if accuracy["passed"] and performance["passed"] else "infeasible"
    return {"state": state, "accuracy": accuracy, "performance": performance, "model_sha256": sha256_file(model),
            "runtime_precision": "unverified",
            "task_accuracy": accuracy["task_accuracy"]}


def _contract(goal, data):
    from .evaluator import SESSION_CONFIG
    contract = {"session_config": SESSION_CONFIG, "data": data, "accuracy": goal["accuracy"],
                "performance": goal.get("performance"), "target": goal["target"]}
    if goal.get("schema_version") == 2:
        contract.update(profiles=goal["profiles"], allow_mixed=goal["allow_mixed"])
    return digest(contract)


def _preflight(goal, ep_lib):
    from .evaluator import probe_device
    if not ep_lib:
        return {"state": "pending", "missing_evidence": ["SpacemiT EP library and device (--ep-lib)"]}
    try:
        identity = probe_device(ep_lib)
        for key in ("architecture", "ep_sha256", "ort_version"):
            if key in goal["target"] and goal["target"][key] != identity[key]:
                return {"state": "pending", "missing_evidence": [f"Target {key} mismatch: got {identity[key]}"]}
    except (OSError, RuntimeError, ValueError, AttributeError) as exc:
        return {"state": "pending", "missing_evidence": [str(exc)]}
    if goal["target"].get("runtime_precision_required"):
        return {"state": "pending", "missing_evidence": ["Kernel precision evidence required"]}
    return None


def _finalize(root, state, goal, key, folder, ep_lib):
    if state.get("frozen") and state["frozen"] != key:
        raise ValueError("Final validation is sealed for a different candidate")
    if "acceptance" in state:
        return state["acceptance"]
    missing = _preflight(goal, ep_lib)
    if missing:
        return missing
    if goal["schema_version"] == 2 and not goal.get("performance"):
        raise ValueError("MISSING_INPUTS: add a performance contract to the goal before final validation")
    if not state.get("frozen"):
        for metric in ("full_conversions", "board_trials"):
            if state["used"][metric] >= goal.get("budget", {}).get(metric, math.inf):
                raise ValueError(f"BUDGET_EXHAUSTED: {metric}")
        state.update(state="frozen", frozen=key)
        _spend(root, state, goal, "full_conversions")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        rebuilt = Path(tmp) / "rebuilt.onnx"
        replay(folder / "manifest.json", goal["model"], rebuilt)
        _spend(root, state, goal, "board_trials")
        acceptance = _verify(goal["model"], rebuilt, goal, ep_lib)
    if time.time() - state["started"] > goal.get("budget", {}).get("wall_time_s", math.inf):
        acceptance.update(state="failed", stop_reason="time_overrun")
    acceptance["contract_digest"] = _contract(goal, state["data"])
    acceptance["manifest_digest"] = state["candidates"][key]["manifest_digest"]
    state.update(state=acceptance["state"], acceptance=acceptance)
    # A later report or export failure must never trigger a second holdout measurement.
    write_json(root / "state.json", state)
    write_json(folder / "verify.json", acceptance)
    return acceptance


def _export(state, folder, output):
    from ._version import __version__
    out = Path(output)
    if state["state"] != "delivered":
        raise ValueError("Only an independently verified candidate is eligible for export")
    if out.exists() or out.is_symlink() or folder.resolve() in out.resolve().parents:
        raise ValueError("Export requires a new directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "delivery"
        dest.mkdir()
        manifest = checked_manifest(folder / "manifest.json")
        for name in ["manifest.json", "model.onnx", *manifest["files"]]:
            shutil.copyfile(folder / name, dest / name)
        checked_manifest(dest / "manifest.json")
        write_json(dest / "verify.json", state["acceptance"])
        report = state["acceptance"]
        label = "业务精度未验证" if report["task_accuracy"] == "unverified" else "业务指标已测量"
        (dest / "report.md").write_text(
            f"# XSlim {__version__}\n\n{label}\n\nP50 {report['performance']['p50_ms']:.4f} ms, "
            f"P95 {report['performance']['p95_ms']:.4f} ms\n\n"
            "Replay with the original model and manifest.json. See verify.json for measured evidence.\n",
            encoding="utf-8")
        dest.rename(out)
    return {"state": "delivered", "delivery": str(out)}


def _sensitivity(root, state, goal, parent, args):
    """Measure actual restorations on tuning inputs without selecting the new parent."""
    from .calibration_v2 import sensitivity
    from .evaluator import evaluate_pair

    if args.max_trials < 1:
        raise ValueError("max-trials must be positive")
    plan = load_json(root / "plans" / f"{parent}.json")["plan"]
    groups = {node["group_id"]: node for node in plan["nodes"]}
    requested = args.groups.split(",") if args.groups else list(groups)
    if not set(requested) <= groups.keys() or len(set(requested)) != len(requested):
        raise ValueError("Expected unique known group IDs")
    compare_profiles = args.mode == "profiles"
    if compare_profiles:
        if plan["schema_version"] != 3 or not args.profiles or args.restore:
            raise ValueError("Profile analysis requires policy v3 and --profiles")
        tokens = args.profiles.split(",")
        if len(tokens) != len(set(tokens)) or not set(tokens) <= {"fp16", "fp32", "preserve", *goal["profiles"]}:
            raise ValueError("Select unique profiles authorized by the goal")
    elif not args.restore or args.profiles:
        raise ValueError("Sensitivity analysis requires --restore")
    else:
        tokens = [args.restore]
    base = _candidate(root, state, parent)
    baseline = evaluate_pair(goal["model"], base / "model.onnx", goal)
    results, scores, excluded = {}, {}, {}
    stop = "exhausted"
    for group, token in ((g, t) for g in requested for t in tokens):
        n = groups[group]
        trial = f"{group}/{token}" if compare_profiles else group
        if (n["locked"] or token not in n["allowed"] or n.get("use", n["precision"]) == token or
                (not compare_profiles and n["precision"] == "fp32" and token == "fp16")):
            excluded[trial] = "locked, unchanged, or unsupported"
            continue
        if len(results) >= args.max_trials or time.time() - state["started"] >= goal.get("budget", {}).get(
                "wall_time_s", math.inf):
            stop = "budget"
            break
        patch = {"schema_version": goal["schema_version"], "base_plan_digest": parent,
                 "overrides": [{"group_id": group, "use": token}]}
        try:
            cfg = _patch(root, state, patch)
            child = plan_model(goal["model"], cfg)
            authorize(goal, cfg, child)
            key = child["digest"]
            path = root / "plans" / f"{key}.json"
            if not path.exists():
                write_json(path, {"plan": child, "config": cfg, "parent": parent})
            _spend(root, state, goal, "local_trials")
            artifact = _quantize(root, state, goal, key)
            measured = evaluate_pair(goal["model"], artifact["model"], goal)
        except ValueError as exc:
            if str(exc).startswith("BUDGET_EXHAUSTED"):
                stop = "budget"
                break
            results[trial] = {"error": str(exc)}
            continue
        state["candidates"][key]["evaluation"] = measured
        results[trial] = {"candidate": key, "evaluation": measured}
        if compare_profiles:
            results[trial]["patch"] = patch
            if goal["accuracy"]["kind"] == "numeric" and not (
                    measured.get("nmse_comparable") and baseline.get("nmse_comparable")):
                excluded[trial] = "NMSE not comparable for zero reference"
                continue
            if not measured.get("passed"):
                excluded[trial] = "acceptance criteria failed"
                continue
        scores[trial] = measured["candidate"]
    return {"parent": parent, "baseline": baseline, "restore": args.restore, "trials": results, "excluded": excluded,
            "stop_reason": stop, "ranking": sensitivity(baseline["candidate"], scores, direction=baseline["direction"])
            if scores else []}


def _local_search(root, state, goal, request_path):
    from .calibration_v2 import run_search
    from .calibration_v2.replay import load_inputs
    from .evaluator import check_detection_splits, sample_digests, tensor_fingerprint

    request = load_json(request_path)
    limits = goal.get("budget", {})
    remaining = limits.get("local_trials", math.inf) - state["used"]["local_trials"]
    if remaining < 1:
        raise ValueError("BUDGET_EXHAUSTED: local_trials")
    holdout = set(sample_digests(goal, "validation"))
    for split in ("tuning", "calibration"):
        if split in request:
            cases = load_inputs(request_path.parent, request[split])
            check_detection_splits(goal, (value for row in request[split] for value in row.values()))
            if any(tensor_fingerprint(case) in holdout for case in cases):
                raise ValueError("Validation inputs cannot be used by search-local")
    request["max_trials"] = min(remaining, request.get("max_trials", 32))
    if "wall_time_s" in limits:
        seconds = limits["wall_time_s"] - (time.time() - state["started"])
        request["max_time_s"] = min(seconds, request.get("max_time_s", seconds))
    return run_search(request, base_dir=request_path.parent,
                      on_trial_start=lambda: _spend(root, state, goal, "local_trials"))


def _run_locked(root, state, goal, command, args):
    from .evaluator import evaluate_pair, measure
    if command == "resume":
        return state
    if state.get("frozen") and command not in ("finalize", "export"):
        raise ValueError("Validation sealed this run. Start a new experiment with independent holdout data.")
    key = getattr(args, "candidate", None) or state["current"]
    if command == "export":
        if state["state"] != "delivered":
            raise ValueError("Run has no verified delivery")
        return _export(state, _candidate(root, state, state["frozen"]), args.output)
    if time.time() - state["started"] > goal.get("budget", {}).get("wall_time_s", math.inf):
        raise ValueError("BUDGET_EXHAUSTED: wall_time_s")
    if command == "autotune":
        from .autoquant import search
        return search(root, state, goal, args)
    if command == "search-local":
        return _local_search(root, state, goal, args.request)
    if command == "plan":
        return _plan(root, state, goal, args)
    if not key:
        raise ValueError("Create a plan first")
    if command == "analyze":
        return _sensitivity(root, state, goal, key, args)
    if command == "quantize":
        return _quantize(root, state, goal, key)
    folder = _candidate(root, state, key)
    record = state["candidates"][key]
    if command == "finalize":
        return _finalize(root, state, goal, key, folder, args.ep_lib)
    if args.ep_lib:
        missing = _preflight(goal, args.ep_lib)
        if missing:
            return missing
        _spend(root, state, goal, "board_trials", reserve=1)
    if command == "benchmark":
        result = record["performance"] = measure(folder / "model.onnx", goal, ep_lib=args.ep_lib)
    else:
        result = record["evaluation"] = evaluate_pair(goal["model"], folder / "model.onnx", goal, ep_lib=args.ep_lib)
        result["environment"] = _environment(goal, result)
        try:
            observation = _learn(root, state, key, goal)
            if observation:
                record["observation"] = observation
        except (ValueError, OSError, sqlite3.Error) as exc:
            result["knowledge_warning"] = str(exc)
    return result


def run(command, parser, argv):
    if command == "prepare":
        parser.add_argument("--goal", required=True, type=Path)
        return prepare(parser.parse_args(argv).goal)
    if command in ("replay", "verify"):
        parser.add_argument("--manifest", type=Path, required=True)
        parser.add_argument("-i", "--input", required=True)
        if command == "replay":
            parser.add_argument("-o", "--output", required=True)
            args = parser.parse_args(argv)
            return replay(args.manifest, args.input, args.output)
        parser.add_argument("--goal", type=Path, required=True)
        parser.add_argument("--ep-lib", required=True)
        args = parser.parse_args(argv)
        seal = args.manifest.parent / "verify.json"
        if not seal.is_file():
            raise ValueError("Final validation requires a sealed delivery")
        acceptance = load_json(seal)
        if (acceptance["state"] != "delivered" or acceptance["manifest_digest"] != sha256_file(args.manifest)):
            raise ValueError("EVIDENCE_MISMATCH: wrong or unverified delivery")
        manifest = checked_manifest(args.manifest)
        if inspect_model(args.input)["fingerprint"] != manifest["source_sha256"]:
            raise ValueError("EVIDENCE_MISMATCH: reference model changed")
        goal = load_json(args.goal)
        if goal.get("schema_version") == 2:
            prepare_profiles(goal)
        for field in ("tuning", "validation", "calibration", "labels", "annotations"):
            if field in goal["inputs"]:
                goal["inputs"][field] = str(args.goal.parent / goal["inputs"][field])
        if _contract(goal, _data_identity(goal)) != acceptance["contract_digest"]:
            raise ValueError("EVIDENCE_MISMATCH: different data, target or acceptance contract")
        return _verify(args.input, args.manifest.parent / "model.onnx", goal, args.ep_lib)
    if command not in ("plan", "quantize", "resume", "status", "compare", "evaluate", "benchmark",
                       "finalize", "export", "analyze", "search-local"):
        raise ValueError(f"Unknown command {command}")
    parser.add_argument("--workspace", type=Path, required=True)
    if command == "analyze":
        parser.add_argument("--mode", choices=["sensitivity", "profiles"], required=True)
        parser.add_argument("--restore", choices=["fp16", "fp32"])
        parser.add_argument("--profiles", help="Comma-separated v3 profile names to compare per group")
        parser.add_argument("--groups")
        parser.add_argument("--max-trials", type=int, default=8)
    if command == "search-local":
        parser.add_argument("--request", type=Path, required=True)
    if command == "plan":
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("-c", "--config")
        source.add_argument("--patch")
    if command in ("evaluate", "benchmark", "finalize"):
        parser.add_argument("--ep-lib")
        parser.add_argument("--candidate")
    if command == "export":
        parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args(argv)
    return run_workspace(command, args)


def check_inputs(goal, state):
    if (_data_identity(goal) != state["data"] or
            inspect_model(goal["model"])["fingerprint"] != state["source"]):
        raise ValueError("EVIDENCE_MISMATCH: model or data changed")


def run_workspace(command, args):
    """One writer and the same fingerprint checks for CLI and Python searches."""
    root = args.workspace.resolve(strict=True)
    if command in ("status", "compare"):
        return load_json(root / "state.json")
    from filelock import FileLock
    with FileLock(str(root / ".writer.lock"), timeout=1):
        state = load_json(root / "state.json")
        goal = load_json(root / "goal.json")
        if digest(goal) != state["goal_digest"]:
            raise ValueError("EVIDENCE_MISMATCH: goal changed")
        if command not in ("status", "compare", "export"):
            check_inputs(goal, state)
        _recover(root, state)
        result = _run_locked(root, state, goal, command, args)
        if command not in ("status", "compare", "resume"):
            write_json(root / "state.json", state)
            with (root / "trials.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({"command": command, "plan": getattr(args, "candidate", None) or state["current"],
                                      "state": state["state"], "used": state["used"], "time": time.time()}) + "\n")
        return result
