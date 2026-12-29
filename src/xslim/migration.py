"""Translate old requests at the ONNX boundary. Never infer a different backend on failure."""
from copy import deepcopy
from pathlib import Path

from .policy import _fields, load_json, read_config

LEVELS = {0: "static_int8", 1: "static_balanced", 2: "static_conservative",
          3: "dynamic_int8", 4: "fp16", 100: "optimize"}
BACKENDS = {"ppq": {LEVELS[i] for i in (0, 1, 2)}, "ort": {"dynamic_int8"},
            "float16": {"fp16"}, "optimizer": {"optimize"}}


def _unused(existing, stem):
    name = stem
    while name in existing:
        name += "_"
    return name


def from_v2(policy):
    """Map v2's route-wide int8 token, including allowed sets, to concrete profile names."""
    p = deepcopy(policy)
    route = p.pop("int8_mode")
    if route == "none":
        return p
    profiles = p.setdefault("profiles", {})
    if "preserve" in profiles:
        renamed = _unused(profiles, "v2_preserve")
        profiles[renamed] = profiles.pop("preserve")
        if p["default"] == "preserve":
            p["default"] = renamed
        for rule in p.get("rules", []):
            if rule["use"] == "preserve":
                rule["use"] = renamed
    for profile in profiles.values():
        profile["mode"] = route + "_int8"
    token = _unused(profiles, route)
    profiles[token] = {"mode": route + "_int8"}
    for item in [p, *p.get("rules", [])]:
        for field in ("default", "use"):
            if item.get(field) == "int8":
                item[field] = token
        if "fallback" in item:
            item["fallback"] = [token if name == "int8" else name for name in item["fallback"]]
        if "allowed" in item and "int8" in item["allowed"]:
            item["allowed"] = [t for t in item["allowed"] if t != "int8"] + list(profiles)
    return p


def _legacy_paths(cfg, base=Path(".")):
    # Legacy JSON resolves paths from cwd. Freeze that interpretation before moving the JSON.
    params = cfg.setdefault("model_parameters", {})
    for k in ("onnx_model", "working_dir"):
        if params.get(k):
            params[k] = str((base / params[k]).resolve())
    for item in cfg.get("calibration_parameters", {}).get("input_parameters") or []:
        if item.get("data_list_path"):
            item["data_list_path"] = str((base / item["data_list_path"]).resolve())
        spec = item.get("preprocess_file")
        if spec and ":" in spec:
            path, name = spec.rsplit(":", 1)
            item["preprocess_file"] = f"{(base / path).resolve()}:{name}"


def _legacy(cfg, upgrade):
    _legacy_paths(cfg)
    q = cfg.setdefault("quantization_parameters", {})
    level = q.pop("precision_level", 0)
    if type(level) is not int or level not in LEVELS:
        raise ValueError(f"Invalid precision_level: {level}")
    preset = LEVELS[level]
    cfg.update(schema_version=3, precision_policy={"preset": preset})
    if not upgrade:
        cfg["backend"] = next(k for k, values in BACKENDS.items() if preset in values)
        return cfg
    params = cfg["model_parameters"]
    if q.get("truncate_var_names"):
        raise ValueError("MIGRATION: use compatible PPQ for truncation or extract the requested graph first")
    q.pop("truncate_var_names", None)
    params.pop("skip_onnxsim", None)
    if level == 100:
        if q.get("custom_setting") or q.get("ignore_op_names") or q.get("ignore_op_types"):
            raise ValueError("MIGRATION: standard optimization does not accept local quantization settings")
        return {"schema_version": 3, "precision_policy": {"preset": "optimize"}, "model_parameters": params}
    rules, profiles = [], {}
    for key, selector in (("ignore_op_names", "name"), ("ignore_op_types", "op_type")):
        for index, value in enumerate(q.pop(key, [])):
            rules.append({"id": f"{key}_{index}", "match": {selector: value}, "use": "preserve", "locked": True})
    if level >= 3:
        if q.get("custom_setting"):
            raise ValueError("MIGRATION: local calibration overrides require a static policy")
        cfg.pop("calibration_parameters", None)
        q.pop("finetune_level", None)
        q.pop("max_percentile", None)
    else:
        cal = cfg.get("calibration_parameters", {})
        if len(cal.get("input_parameters", [])) > 1:
            cal["broadcast_single"] = True
        percentile = q.pop("max_percentile", None)
        if percentile is not None and cal.get("calibration_type") == "percentile":
            profiles["static"] = {"mode": "static_int8",
                                  "activation": {"calibration": "percentile", "max_percentile": percentile}}
    for i, entry in enumerate(q.pop("custom_setting", []) or []):
        name = f"custom_{i}"
        match = {"tensor_range": {"from": entry["input_names"], "to": entry["output_names"]}}
        local = entry.get("precision_level")
        if local == 3:
            use = "preserve"
        elif local in (0, 1, None):
            use = name
            profile = profiles[use] = {"mode": "static_int8"}
            if entry.get("calibration_type") or entry.get("max_percentile") is not None:
                activation = profile["activation"] = {"calibration": entry.get("calibration_type") or "percentile"}
                if entry.get("max_percentile") is not None:
                    activation["max_percentile"] = entry["max_percentile"]
        else:
            raise ValueError("MIGRATION: local precision_level 2 needs the compatible PPQ backend")
        rules.append({"id": name, "match": match, "use": use})
    if rules:
        cfg["precision_policy"]["rules"] = rules
    if profiles:
        cfg["precision_policy"]["profiles"] = profiles
    return cfg


def backend_config(obj, *, base=Path(".")):
    """Reject per-node settings on whole-model adapters before they can be ignored."""
    backend = obj.get("backend")
    policy = obj.get("precision_policy")
    choices = {"optimize"} if backend == "standard" else BACKENDS.get(backend, set())
    if (type(obj.get("schema_version")) is not int or obj["schema_version"] != 3 or not isinstance(policy, dict)
            or set(policy) != {"preset"} or policy["preset"] not in choices):
        raise ValueError("BACKEND: expected one matching v3 preset without local rules")
    fields = {"schema_version", "precision_policy", "backend", "model_parameters"}
    params = obj.setdefault("model_parameters", {})
    options = {"onnx_model", "working_dir", "opset", "output_prefix", "external_data"}
    if backend == "standard":
        options.add("domain_policy")
        if params.get("domain_policy", "standard") not in ("standard", "preserve"):
            raise ValueError("BACKEND: invalid simplification domain policy")
    else:
        fields.update(("calibration_parameters", "quantization_parameters"))
        options.add("skip_onnxsim")
        quant = obj.get("quantization_parameters", {})
        _fields(quant, {"analysis_enable", "finetune_level", "custom_setting", "max_percentile",
                        "truncate_var_names", "ignore_op_names", "ignore_op_types"}, "backend quantization_parameters")
        if backend != "ppq" and (quant.get("truncate_var_names") or quant.get("custom_setting")):
            raise ValueError("BACKEND: tensor overrides and truncation require the PPQ backend")
        cal = obj.get("calibration_parameters", {})
        _fields(cal, {"input_parameters", "calibration_device", "calibration_type", "calibration_step",
                      "calibration_batch_size"}, "backend calibration_parameters")
        for item in cal.get("input_parameters") or []:
            _fields(item, {"color_format", "input_name", "input_shape", "file_type", "mean_value", "std_value",
                           "preprocess_file", "data_list_path", "dtype"}, "backend calibration input")
        for item in quant.get("custom_setting") or []:
            _fields(item, {"input_names", "output_names", "precision_level", "max_percentile",
                           "calibration_type"}, "backend custom_setting")
    _fields(obj, fields, "backend")
    _fields(params, options, "backend model_parameters")
    if "output_prefix" in params:
        prefix = params["output_prefix"]
        if not isinstance(prefix, str) or not prefix or prefix != Path(prefix).name or prefix in {".", ".."}:
            raise ValueError("output_prefix must be a file stem")
    if "opset" in params and (type(params["opset"]) is not int or params["opset"] < 1):
        raise ValueError("Invalid target opset")
    if params.get("external_data", "auto") not in ("auto", "external", "inline"):
        raise ValueError("Invalid external_data")
    _legacy_paths(obj, base)
    return obj


def migrate(config, *, mode="compatible"):
    """Produce portable v3 settings. Upgrading operator coverage is an explicit decision."""
    if mode not in ("compatible", "upgrade"):
        raise ValueError("Expected compatible or upgrade migration")
    obj = load_json(config) if isinstance(config, (str, Path)) else deepcopy(config)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON configuration object")
    if "schema_version" not in obj and "precision_policy" not in obj:
        obj = _legacy(obj, mode == "upgrade")
        config = obj
    if obj.get("precision_policy") == {"preset": "optimize"}:
        obj.setdefault("backend", "standard")
    if "backend" in obj:
        base = Path(config).resolve().parent if isinstance(config, (str, Path)) else Path.cwd()
        return backend_config(obj, base=base)
    cfg = read_config(config)
    if cfg["schema_version"] == 2:
        cfg["schema_version"] = 3
        cfg["precision_policy"] = from_v2(cfg["precision_policy"])
        if mode == "compatible":
            cfg["model_parameters"].update(operator_set="v2", domain_policy="preserve")
    return read_config(cfg)


def migrate_goal(goal, *, policy=None):
    """Create a fresh goal, never mutate a prepared workspace or carry over its signed-off results."""
    file = isinstance(goal, (str, Path))
    data = load_json(goal) if file else deepcopy(goal)
    routes = data.pop("routes", None)
    if (data.get("schema_version") != 1 or not isinstance(routes, list) or not routes
            or not set(routes) <= {"static", "dynamic", "none"} or "profiles" in data or "allow_mixed" in data):
        raise ValueError("Expected a v1 goal and valid routes")
    profiles = {name: {"mode": name + "_int8"} for name in routes if name != "none"}
    if policy is not None:
        cfg = read_config(policy)
        if cfg["schema_version"] != 2 or cfg["precision_policy"]["int8_mode"] not in routes:
            raise ValueError("ROUTE_CONFLICT: supply a v2 policy authorized by the original goal")
        profiles = migrate(cfg)["precision_policy"].get("profiles", {})
    if file:
        base = Path(goal).resolve().parent
        for key in ("workspace", "model"):
            data[key] = str((base / data[key]).resolve())
        for key in ("calibration", "tuning", "validation", "labels", "annotations"):
            if data["inputs"].get(key):
                data["inputs"][key] = str((base / data["inputs"][key]).resolve())
    data.update(schema_version=2, profiles=profiles, allow_mixed=False)
    return data
