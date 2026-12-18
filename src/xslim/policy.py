"""Validate v2 requests before legacy settings can discard unrecognized keys."""
import copy
import json
from functools import lru_cache
from importlib.resources import files
from pathlib import Path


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


@lru_cache(maxsize=1)
def _validator():
    from jsonschema import Draft202012Validator

    schema = files("xslim").joinpath("precision-policy.schema.json").read_text(encoding="utf-8")
    return Draft202012Validator(json.loads(schema))


def _fields(value, allowed, path):
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {path} fields: {sorted(unknown)}")


def _int(value, label, minimum=1, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {label}: {value!r}")


def read_config(config):
    if isinstance(config, (str, Path)):
        path = Path(config).resolve()
        cfg = load_json(path)
        base = path.parent
    else:
        cfg = copy.deepcopy(config)
        base = Path.cwd()
    _fields(cfg, ("schema_version", "model_parameters", "precision_policy", "calibration_parameters",
                  "quantization_parameters"), "configuration")
    if type(cfg.get("schema_version")) is not int or cfg["schema_version"] != 2:
        raise ValueError("precision_policy requires schema_version 2")
    policy = cfg.get("precision_policy")
    error = next(_validator().iter_errors(policy), None)
    if error:
        raise ValueError(f"Invalid precision_policy{error.json_path[1:]}: {error.message}")
    profiles = policy.get("profiles", {})
    seen = set()
    for rule in policy.get("rules", []):
        if rule["id"] in seen:
            raise ValueError(f"Duplicate rule id: {rule['id']}")
        seen.add(rule["id"])
        for index in rule["match"].get("constant_inputs", []):
            _int(index, "constant_inputs", minimum=0)
        use = rule["use"]
        if use not in profiles and use not in {"int8", "fp16", "fp32"}:
            raise ValueError(f"Unknown profile {use}")
        if "allowed" in rule and profiles.get(use, {}).get("mode", use) not in rule["allowed"]:
            raise ValueError(f"LOCK_CONFLICT: rule {rule['id']} disallows its own precision")
    if policy["default"] not in profiles and policy["default"] not in {"int8", "fp16", "fp32"}:
        raise ValueError("Unknown default precision/profile")
    params = cfg.setdefault("model_parameters", {})
    _fields(params, ("onnx_model", "working_dir", "output_prefix", "opset"), "model_parameters")
    for key in ("onnx_model", "working_dir"):
        if key in params:
            if not isinstance(params[key], str) or not params[key]:
                raise ValueError(f"Invalid {key}")
            params[key] = str((base / params[key]).resolve())
    if "output_prefix" in params:
        prefix = params["output_prefix"]
        if not isinstance(prefix, str) or not prefix or prefix != Path(prefix).name or prefix in {".", ".."}:
            raise ValueError("output_prefix must be a file stem")
    if "opset" in params:
        _int(params["opset"], "opset")
    q = cfg.get("quantization_parameters", {})
    _fields(q, ("finetune_level", "analysis_enable"), "quantization_parameters")
    if "finetune_level" in q:
        _int(q["finetune_level"], "finetune_level", 0, 3)
        if policy["int8_mode"] != "static":
            raise ValueError("finetune_level requires static INT8")
    if type(q.get("analysis_enable", True)) is not bool:
        raise ValueError("analysis_enable must be boolean")
    if "calibration_parameters" in cfg:
        if policy["int8_mode"] != "static":
            raise ValueError("ROUTE_CONFLICT: only static INT8 accepts calibration_parameters")
        cal = cfg["calibration_parameters"]
        _fields(cal, ("calibration_step", "calibration_batch_size", "calibration_device",
                      "input_parameters", "calibration_type", "source"), "calibration_parameters")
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
