"""One JSON protocol for agent adapters and unattended CLI calls."""
import argparse
import contextlib
import json
import sys
from pathlib import Path

from .mixed import convert_model, write_json
from .policy import load_json, read_config
from .precision import HALF_OPS, MAX_DYNAMIC_K, STATIC_OPS, inspect_model, plan_model


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def capabilities():
    import platform
    import onnx
    import onnxruntime as ort
    from ._version import __version__
    from .precision_v3 import DEFAULT_OPSET, MAX_TARGET_OPSET, MIN_INT8_OPSET, MIN_TOKEN_OPSET, QUANT_MODES, WEIGHT_OPS
    return {
        "version": __version__,
        "runtime": {"python": platform.python_version(), "onnx": onnx.__version__,
                    "onnxruntime": ort.__version__, "architecture": platform.machine(),
                    "available_providers": ort.get_available_providers()},
        "commands": ["capabilities", "torch capabilities", "inspect", "plan", "quantize", "validate",
                     "analyze", "search-local", "recipe", "knowledge"],
        "config_versions": [1, 2, 3],
        "workspace_versions": [{"goal": 1, "policy": 2, "patch": 1}, {"goal": 2, "policy": 3, "patch": 2}],
        "v3": {"profile_modes": list(QUANT_MODES), "weight_only": sorted(WEIGHT_OPS),
               "dynamic": ["MatMul", "Gemm"], "dynamic_activation": ["per_tensor", "per_token"],
               "per_token_min_opset": MIN_TOKEN_OPSET,
               "default_new_opset": DEFAULT_OPSET, "max_target_opset": MAX_TARGET_OPSET,
               "int8_min_opset": MIN_INT8_OPSET, "calibration": ["reference", "progressive"],
               "requires": "standard floating ONNX, in-memory (<2 GB), no nested graphs or functions",
               "analysis": ["sensitivity", "profiles"]},
        "recipe_capabilities": ["fp16", "local_replay"],
        "workspace_commands": ["prepare", "plan", "quantize", "resume", "status", "compare", "evaluate",
                               "benchmark", "analyze", "search-local", "finalize", "export", "replay", "verify"],
        "routes": ["static", "dynamic", "none"],
        "fp16": sorted(HALF_OPS),
        "static": sorted(STATIC_OPS),
        "dynamic": ["MatMul"],
        "task_evaluators": ["classification.top1", "detection.coco_bbox"],
        "optional_dependencies": {"detection.coco_bbox": ["pycocotools"]},
        "dynamic_max_k": MAX_DYNAMIC_K,
        "limits": ["dynamic MatMul requires a constant 2D signed symmetric weight",
                   "v2 requires an in-memory floating-point source below 2 GB",
                   "target precision requires separate runtime verification"],
    }


def execute(argv):
    command, rest = argv[0], argv[1:]
    if command in ("recipe", "knowledge"):
        from .knowledge.cli import run
        return run(argv)
    parser = Parser(prog=f"xslim {command}", allow_abbrev=False)
    if command == "torch":
        parser.add_argument("action", choices=["capabilities"])
        parser.parse_args(rest)
        from .torch import capabilities as torch_capabilities
        return torch_capabilities()
    if command == "capabilities":
        parser.parse_args(rest)
        return capabilities()
    if command == "validate":
        parser.add_argument("-i", "--input", required=True, type=Path, help="Exported ONNX model")
        parser.add_argument("--sample", type=Path, action="append", default=[],
                            help="Preprocessed NPY or named NPZ input. Repeat for multiple cases.")
        parser.add_argument("--ep-lib", type=Path, help="SpacemiT EP shared library (requires --sample)")
        parser.add_argument("--cpu-fallback", choices=["report", "forbid"], default="report")
        parser.add_argument("--optimization-level", choices=["disabled", "basic", "extended", "all"], default="all")
        args = parser.parse_args(rest)
        from .validation import validate_model
        return validate_model(args.input, args.sample, ep_lib=args.ep_lib, cpu_fallback=args.cpu_fallback,
                              optimization_level=args.optimization_level)
    if command == "inspect":
        parser.add_argument("-i", "--input", required=True)
        parser.add_argument("-o", "--output")
        args = parser.parse_args(rest)
        result = inspect_model(args.input)
        if args.output:
            if Path(args.output).exists():
                raise ValueError("Choose a new profile output path")
            write_json(args.output, result)
        return result
    workspace = any(arg == "--workspace" or arg.startswith("--workspace=") for arg in rest)
    if command in ("analyze", "search-local") and not workspace:
        from .calibration_v2 import run_analysis, run_search
        parser.add_argument("--request", type=Path, required=True)
        args = parser.parse_args(rest)
        fn = run_analysis if command == "analyze" else run_search
        return fn(load_json(args.request), base_dir=args.request.resolve().parent)
    if command in ("plan", "quantize") and not workspace:
        parser.add_argument("-c", "--config", required=True)
        parser.add_argument("-i", "--input")
        parser.add_argument("--opset", type=int, help="Override the policy target opset")
        if command == "quantize":
            parser.add_argument("-o", "--output")
        args = parser.parse_args(rest)
        if command == "quantize":
            return convert_model(args.config, args.input, args.output, opset=args.opset)[1]
        cfg = read_config(args.config, opset=args.opset)
        return plan_model(args.input or cfg["model_parameters"].get("onnx_model"), cfg)
    from .workspace import run
    return run(command, parser, rest)


def main(argv):
    try:
        # Some legacy dependencies write diagnostics to stdout during import.
        with contextlib.redirect_stdout(sys.stderr):
            result = execute([arg for arg in argv if arg != "--json"])
        state = result.get("state", "ok")
        response = {"schema_version": 1, "state": state, "result": result, "errors": []}
        code = {"pending": 3, "infeasible": 4, "failed": 5}.get(state, 0)
        encoded = json.dumps(response, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        message = str(exc)
        tag, sep, _ = message.partition(":")
        invalid = isinstance(exc, (ValueError, OSError, TypeError, KeyError))
        code = 2 if invalid else 5
        label = tag if sep and tag.isupper() and tag.isidentifier() else ("INVALID_REQUEST" if invalid else "EXECUTION")
        if label == "MISSING_INPUTS":
            code = 3
        encoded = json.dumps({"schema_version": 1, "state": "pending" if code == 3 else "failed", "result": None,
                              "errors": [{"code": label, "message": message}]}, ensure_ascii=False)
    print(encoded)
    return code
