"""ONNX frontend. A request has either a per-node policy or an explicit whole-model backend."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx as _onnx

from .autoquant import autotune
from .migration import LEVELS, backend_config, migrate, migrate_goal
from .mixed import _paths, convert_model, json_bytes
from .model_io import guard_calibration, guard_outputs, repack_model as repack, save_model
from .policy import load_json, read_config
from .precision import digest, inspect_model as inspect, plan_model
from .validation import validate_model as validate

__all__ = ["autotune", "inspect", "plan", "quantize", "migrate", "migrate_goal", "analyze", "optimize", "validate", "repack"]


def __getattr__(name):
    # Older releases accidentally re-exported the upstream onnx module.
    return getattr(_onnx, name)


def analyze(reference, candidate, **kwargs):
    """Compare intermediate tensors on preprocessed inputs with local CPU ORT."""
    from .graphwise import graphwise
    return graphwise(reference, candidate, **kwargs)


def _request(source, config, preset, opset, external_data):
    if (config is None) == (preset is None):
        raise ValueError("Supply exactly one of a configuration or a preset")
    file = isinstance(config, (str, Path))
    obj = load_json(config) if file else deepcopy(config)
    if preset is not None:
        obj = {"schema_version": 3, "precision_policy": {"preset": preset}}
    if not isinstance(obj, dict):
        raise ValueError("Expected an ONNX configuration object")
    legacy = "schema_version" not in obj and "precision_policy" not in obj
    if legacy:
        obj = migrate(obj)
    if obj.get("precision_policy") == {"preset": "optimize"}:
        obj.setdefault("backend", "standard")
    if "backend" in obj:
        params = obj.setdefault("model_parameters", {})
        if opset is not None:
            params["opset"] = opset
        cfg = backend_config(obj, base=Path(config).resolve().parent if file and not legacy else Path.cwd())
    else:
        cfg = read_config(config if file else obj, opset=opset)
        params = cfg["model_parameters"]
    if external_data is not None:
        if cfg["schema_version"] != 3:
            raise ValueError("Migrate to v3 before selecting external data")
        params["external_data"] = external_data
    if params.get("external_data", "auto") not in ("auto", "inline", "external"):
        raise ValueError("Invalid external_data")
    return source if source is not None else params.get("onnx_model"), cfg


def _plan(source, cfg):
    if "backend" not in cfg:
        return plan_model(source, cfg)
    params = cfg["model_parameters"]
    info = inspect(source)
    result = {"schema_version": 3, "backend": cfg["backend"], "scope": "whole_model",
              "preset": cfg["precision_policy"]["preset"], "fingerprint": info["fingerprint"],
              "requested_opset": params.get("opset"), "config_digest": digest(cfg),
              "coverage": {"status": "backend_decides"}}
    result["digest"] = digest(result)
    return result


def plan(source=None, config=None, *, preset=None, opset=None):
    """Plan conversion without calibration. Whole-model passes decide coverage at build time."""
    return _plan(*_request(source, config, preset, opset, None))


def _convert(source=None, config=None, output_path=None, *, preset=None, opset=None, external_data=None):
    source, cfg = _request(source, config, preset, opset, external_data)
    if "backend" not in cfg:
        return convert_model(cfg, source, output_path, config_path=config)
    params = cfg["model_parameters"]
    path = _paths(cfg, source, output_path)
    plan_file, report_file = (path.with_suffix(f".{k}.json") for k in ("plan", "report"))
    guard_outputs(source, [path, plan_file, report_file], config=config)
    if cfg["backend"] == "ppq":
        guard_calibration(cfg, [path, plan_file, report_file, path.with_name(path.stem + "_report.md")])
    request = _plan(source, cfg)
    report = {"schema_version": 3, "plan_digest": request["digest"], "backend": cfg["backend"],
              "runtime_precision": "unverified"}
    layout = params.pop("external_data", "auto")
    attachments = {plan_file: json_bytes(request)}
    if cfg["backend"] == "standard":
        from .simplify import simplify
        model = simplify(source, params.get("opset"), params.get("domain_policy", "standard"), report)
    else:
        from .xslim_pipeline import run_backend
        settings = {k: v for k, v in cfg.items() if k not in ("backend", "precision_policy", "schema_version")}
        settings.setdefault("quantization_parameters", {})["precision_level"] = next(
            level for level, name in LEVELS.items() if name == request["preset"])
        with TemporaryDirectory() as tmp:
            params.update(working_dir=tmp, output_prefix=path.stem)
            model = run_backend(cfg["backend"], settings, source)
            analysis = Path(tmp) / (path.stem + "_report.md")
            if analysis.exists():
                attachments[path.with_name(analysis.name)] = analysis.read_bytes()
                report["analysis"] = {"state": "complete", "file": analysis.name}
            elif cfg["backend"] == "ppq" and settings["quantization_parameters"].get("analysis_enable", True):
                report["analysis"] = {"state": "failed", "reason": "PPQ did not produce a report"}
    report["operators"] = dict(Counter(f"{n.domain or 'ai.onnx'}::{n.op_type}" for n in model.graph.node))
    attachments[report_file] = json_bytes(report)
    saved = save_model(model, path, source=source, config=config, external_data=layout,
                       attachments=attachments,
                       full_check=cfg["backend"] == "standard")
    return model, dict(saved, plan=str(plan_file), report=str(report_file), digest=request["digest"],
                       backend=cfg["backend"], runtime_precision="unverified")


def quantize(source=None, config=None, output_path=None, *, preset=None, opset=None, external_data=None):
    """Build and save ONNX. Disk-backed conversions return the saved header with external references."""
    return _convert(source, config, output_path, preset=preset, opset=opset, external_data=external_data)[0]


def _optimize_config(domain_policy):
    cfg = {"schema_version": 3, "precision_policy": {"preset": "optimize"},
           "model_parameters": {"domain_policy": domain_policy}}
    if domain_policy == "spacemit":
        cfg.update(backend="optimizer", model_parameters={})
    return cfg


def optimize(source, output_path, *, opset=None, domain_policy="standard", external_data="auto"):
    """Create a simplified graph with its own source identities before planning quantization."""
    return quantize(source, _optimize_config(domain_policy), output_path, opset=opset, external_data=external_data)
