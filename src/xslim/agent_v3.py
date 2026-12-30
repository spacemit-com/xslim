"""Versioned workspace contracts for precision profiles and frozen conversions."""
import platform
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import onnx

from .bundle import sha256_file
from .policy import calibration_options, read_config
from .precision import digest
from .precision_v3 import QUANT_MODES


def prepare_profiles(goal):
    """Authorize exact algorithms and defaults. A list of v2 routes never opts into mixing."""
    if "routes" in goal or not isinstance(goal.get("profiles"), dict) or type(goal.get("allow_mixed")) is not bool:
        raise ValueError("Goal v2 requires profiles and boolean allow_mixed, without routes")
    cfg = read_config({"schema_version": 3, "precision_policy": {"default": "fp32", "profiles": goal["profiles"]}})
    goal["profiles"] = cfg["precision_policy"]["profiles"]
    target = goal.get("target", {})
    for name in ("architecture", "ep_sha256", "ort_version"):
        if name in target and (not isinstance(target[name], str) or not target[name]):
            raise ValueError(f"Invalid target.{name}")
    if target.get("optimization_level", "all") not in ("all", "extended", "basic", "disabled"):
        raise ValueError("Invalid target.optimization_level")


def authorize(goal, cfg, plan):
    if (goal["schema_version"], cfg["schema_version"]) == (1, 2):
        if plan["int8_mode"] not in goal["routes"]:
            raise ValueError("ROUTE_CONFLICT: route excluded by this goal")
        return
    if (goal["schema_version"], cfg["schema_version"]) != (2, 3):
        raise ValueError("ROUTE_CONFLICT: use goal 1 for policy 2, goal 2 for policy 3")
    for name, profile in cfg["precision_policy"].get("profiles", {}).items():
        if goal["profiles"].get(name) != profile:
            raise ValueError(f"ROUTE_CONFLICT: unauthorized profile {name}")
    if not goal["allow_mixed"] and len(set(plan["modes"]).intersection(QUANT_MODES)) > 1:
        raise ValueError("ROUTE_CONFLICT: mixed INT8 algorithms are disabled by the goal")
    if plan["calibration_required"] and not cfg.get("calibration_parameters", {}).get("input_parameters"):
        raise ValueError("MISSING_INPUTS: selected static regions require calibration inputs")


def build_environment():
    """Include actual runtime versions even when packages are loaded from a development tree."""
    import onnxruntime as ort
    from ._version import __version__
    from .evaluator import SESSION_CONFIG

    packages = {}
    for name in ("torch", "torchvision", "protobuf", "onnxslim", "onnx-graphsurgeon", "opencv-python"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"xslim": __version__, "numpy": np.__version__, "onnx": onnx.__version__,
            "onnxruntime": ort.__version__, "python": platform.python_version(), "arch": platform.machine(),
            "dependencies": packages, "session_config": SESSION_CONFIG}


def build_identity(environment, data, cfg, plan):
    """Region reuse is scoped by calibration, not by unrelated policy decisions."""
    scope = {"environment": environment}
    if plan["calibration_required"]:
        cal = cfg["calibration_parameters"]
        scope.update(calibration=data["calibration"], settings=cal, quantization=cfg.get("quantization_parameters"),
                     preprocess=[sha256_file(item["preprocess_file"].rsplit(":", 1)[0])
                                 for item in cal["input_parameters"] if ":" in (item.get("preprocess_file") or "")])
    # Only the raw region cache can cross rewrite policies. Frozen builds retain
    # the original full identity, including legacy boolean settings.
    build = digest([plan["digest"], scope])
    if "quantization" in scope:
        scope["quantization"] = calibration_options(scope["quantization"])
    return digest(scope), build


def knowledge_route(profiles):
    """Only transfer single-route, default recipe semantics to the legacy knowledge store."""
    if not profiles:
        return "none"
    if len(profiles) == 1:
        spec = next(iter(profiles.values()))
        if spec == {"mode": "static_int8"}:
            return "static"
        if spec == {"mode": "dynamic_int8", "activation": {"granularity": "per_tensor"},
                    "weight": {"dtype": "int8", "symmetric": True, "granularity": "per_channel"}}:
            return "dynamic"
    return None
