"""Validate versioned requests before legacy settings can discard unrecognized keys."""
import copy
import json
from functools import lru_cache
from importlib.resources import files
from pathlib import Path


def calibration_options(quantization):
    """Domain propagation runs after calibration. Keep all other raw cache inputs intact."""
    if quantization is None:
        return None
    return {key: value for key, value in quantization.items() if key != "propagate_domains"}


def load_json(path):
    def unique(pairs):
        data = {}
        for key, value in pairs:
            if key in data:
                raise ValueError(f"Duplicate JSON field: {key}")
            data[key] = value
        return data

    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique)


@lru_cache(maxsize=2)
def _validator(version):
    from jsonschema import Draft202012Validator

    schema = files("xslim").joinpath("precision-policy.schema.json").read_text(encoding="utf-8")
    if version == 2:
        return Draft202012Validator(json.loads(schema))
    # Resolve shared match and calibration definitions offline, including from a wheel.
    from referencing import Registry, Resource
    from urllib.parse import urljoin

    v3 = json.loads(files("xslim").joinpath("precision-policy-v3.schema.json").read_text(encoding="utf-8"))
    uri = urljoin(v3["$id"], "precision-policy.schema.json")
    registry = Registry().with_resource(uri, Resource.from_contents(json.loads(schema)))
    return Draft202012Validator(v3, registry=registry)


PRESETS = ("static_int8", "static_balanced", "static_conservative", "dynamic_int8",
           "dynamic_token", "weight_only_int8", "fp16", "fp32", "optimize")


def expand_preset(policy):
    """Lower shortcuts to the same rule language used for manually authored plans."""
    preset = policy.pop("preset", None)
    if preset not in PRESETS or "default" in policy:
        raise ValueError("Invalid preset or conflicting default")
    if preset in ("fp16", "fp32"):
        policy["default"] = preset
    elif preset == "optimize":
        raise ValueError("Use xslim optimize or the standalone ONNX frontend")
    else:
        static = preset.startswith("static")
        name = "static" if static else "projection"
        profiles = policy.setdefault("profiles", {})
        if not isinstance(profiles, dict):
            raise ValueError("Expected profiles object")
        mode = "static_int8" if static else "dynamic_int8" if preset == "dynamic_token" else preset
        params = {"mode": mode}
        profile = profiles.setdefault(name, params)
        if not isinstance(profile, dict) or profile.get("mode") != mode:
            raise ValueError(f"Preset requires {name} with mode {mode}")
        if mode == "dynamic_int8":
            granularity = "per_token" if preset == "dynamic_token" else "per_tensor"
            activation = profile.setdefault("activation", {})
            if not isinstance(activation, dict) or activation.setdefault("granularity", granularity) != granularity:
                raise ValueError(f"Preset {preset} requires {granularity} activations")
        policy["default"] = name
        if preset in ("static_balanced", "static_conservative"):
            scope = "dense" if preset == "static_conservative" else "balanced"
            if policy.setdefault("static_scope", scope) != scope:
                raise ValueError(f"Preset {preset} requires {scope} static_scope")
    if preset != "fp32":
        policy.setdefault("fallback", ["fp32"])


def _validate_v3(policy):
    profiles = policy.get("profiles", {})
    known = {"fp16", "fp32", "preserve", *profiles}
    requested = {policy["default"], *policy.get("fallback", [])}
    for rule in policy.get("rules", []):
        requested.update([rule["use"], *rule.get("allowed", [])])
    if requested - known:
        raise ValueError(f"Unknown precision profiles: {sorted(requested - known)}")
    for profile in profiles.values():
        if profile["mode"] == "dynamic_int8":
            profile.setdefault("activation", {"granularity": "per_tensor"})
        if profile["mode"] != "static_int8":
            profile["weight"] = {"dtype": "int8", "symmetric": True, "granularity": "per_channel",
                                 **profile.get("weight", {})}
    return any(p["mode"] == "static_int8" for p in profiles.values())


def _fields(value, allowed, path):
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {path} fields: {sorted(unknown)}")


def _int(value, label, minimum=1, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {label}: {value!r}")


def read_config(config, *, opset=None):
    if isinstance(config, (str, Path)):
        path = Path(config).resolve()
        cfg = load_json(path)
        base = path.parent
    else:
        cfg = copy.deepcopy(config)
        base = Path.cwd()
    _fields(cfg, ("schema_version", "model_parameters", "precision_policy", "calibration_parameters",
                  "quantization_parameters"), "configuration")
    version = cfg.get("schema_version")
    if type(version) is not int or version not in (2, 3):
        raise ValueError("precision_policy requires schema_version 2 or 3")
    policy = cfg.get("precision_policy")
    if version == 3 and isinstance(policy, dict) and "preset" in policy:
        expand_preset(policy)
    error = next(_validator(version).iter_errors(policy), None)
    if error:
        raise ValueError(f"Invalid precision_policy{error.json_path[1:]}: {error.message}")
    profiles = policy.get("profiles", {})
    static = _validate_v3(policy) if version == 3 else policy["int8_mode"] == "static"
    seen = set()
    for rule in policy.get("rules", []):
        if rule["id"] in seen:
            raise ValueError(f"Duplicate rule id: {rule['id']}")
        seen.add(rule["id"])
        for index in rule["match"].get("constant_inputs", []):
            _int(index, "constant_inputs", minimum=0)
        use = rule["use"]
        if version == 2 and use not in profiles and use not in {"int8", "fp16", "fp32"}:
            raise ValueError(f"Unknown profile {use}")
        choice = use if version == 3 else profiles.get(use, {}).get("mode", use)
        if "allowed" in rule and choice not in rule["allowed"]:
            raise ValueError(f"LOCK_CONFLICT: rule {rule['id']} disallows its own precision")
    if version == 2 and policy["default"] not in profiles and policy["default"] not in {"int8", "fp16", "fp32"}:
        raise ValueError("Unknown default precision/profile")
    params = cfg.setdefault("model_parameters", {})
    fields = {"onnx_model", "working_dir", "output_prefix", "opset"}
    if version == 3:
        for key, options in {"operator_set": ("v2", "v3"), "domain_policy": ("standard", "preserve"),
                             "external_data": ("auto", "inline", "external")}.items():
            fields.add(key)
            if key in params and params[key] not in options:
                raise ValueError(f"Invalid model_parameters.{key}")
    _fields(params, fields, "model_parameters")
    for key in ("onnx_model", "working_dir"):
        if key in params:
            if not isinstance(params[key], str) or not params[key]:
                raise ValueError(f"Invalid {key}")
            params[key] = str((base / params[key]).resolve())
    if "output_prefix" in params:
        prefix = params["output_prefix"]
        if not isinstance(prefix, str) or not prefix or prefix != Path(prefix).name or prefix in {".", ".."}:
            raise ValueError("output_prefix must be a file stem")
    if opset is not None:
        params["opset"] = opset
    if "opset" in params:
        _int(params["opset"], "opset")
    q = cfg.get("quantization_parameters", {})
    fields = {"finetune_level", "analysis_enable"}
    if version == 3 and params.get("operator_set") != "v2":
        fields.add("propagate_domains")
    _fields(q, fields, "quantization_parameters")
    if "propagate_domains" in q and not isinstance(q["propagate_domains"], bool):
        from .domain_propagation import enabled_domains
        q["propagate_domains"] = list(enabled_domains(q["propagate_domains"]))
    if q.get("propagate_domains") and not static:
        raise ValueError("propagate_domains requires static INT8")
    if "finetune_level" in q:
        _int(q["finetune_level"], "finetune_level", 0, 3)
        if not static:
            raise ValueError("finetune_level requires static INT8")
    if type(q.get("analysis_enable", True)) is not bool:
        raise ValueError("analysis_enable must be boolean")
    if "calibration_parameters" in cfg:
        if not static:
            raise ValueError("ROUTE_CONFLICT: only static INT8 accepts calibration_parameters")
        cal = cfg["calibration_parameters"]
        fields = {"calibration_step", "calibration_batch_size", "calibration_device", "input_parameters",
                  "calibration_type", "source"}
        if version == 3:
            fields.add("broadcast_single")
            if type(cal.get("broadcast_single", False)) is not bool:
                raise ValueError("broadcast_single must be boolean")
        _fields(cal, fields, "calibration_parameters")
        if cal.get("source", "reference") not in ("reference", "progressive"):
            raise ValueError("Invalid calibration_parameters.source")
        _int(cal.get("calibration_step", 500), "calibration_step", 10, 1000)
        _int(cal.get("calibration_batch_size", 1), "calibration_batch_size")
        if cal.get("calibration_device", "cpu") not in ("cpu", "cuda"):
            raise ValueError("Invalid calibration_device")
        if cal.get("calibration_type", "default") not in ("default", "minmax", "mse", "kl", "percentile"):
            raise ValueError("Invalid calibration_type")
        if not isinstance(cal.get("input_parameters"), list):
            raise ValueError("Expected calibration input_parameters list")
        for item in cal["input_parameters"]:
            _fields(item, ("input_name", "input_shape", "dtype", "file_type", "color_format", "mean_value",
                           "std_value", "preprocess_file", "data_list_path"), "calibration input")
            if not isinstance(item.get("data_list_path"), str) or not item["data_list_path"]:
                raise ValueError("MISSING_INPUTS: real calibration data_list_path required")
            item["data_list_path"] = str((base / item["data_list_path"]).resolve())
            if item.get("file_type", "img") not in ("img", "npy", "raw", "npz"):
                raise ValueError("Unsupported calibration file_type")
            if item.get("preprocess_file") and ":" in item["preprocess_file"]:
                file_name, func = item["preprocess_file"].rsplit(":", 1)
                item["preprocess_file"] = f"{(base / file_name).resolve()}:{func}"
    return cfg
