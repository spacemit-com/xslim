"""One JSON protocol for agent adapters and unattended CLI calls."""
import argparse
import contextlib
import json
import sys
from pathlib import Path

from .mixed import write_json
from .policy import PRESETS, load_json
from .precision import HALF_OPS, MAX_DYNAMIC_K, STATIC_OPS, inspect_model


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def capabilities():
    import platform
    import onnx
    import onnxruntime as ort
    from .domain_propagation import DOMAIN_KINDS
    from .static_domains import ACTIVATION_QDQ_OPS, INTEGER_DOMAIN_OPS
    from ._version import __version__
    from .precision_v3 import DEFAULT_OPSET, MAX_TARGET_OPSET, MIN_INT8_OPSET, MIN_TOKEN_OPSET, QUANT_MODES, WEIGHT_OPS
    return {
        "version": __version__,
        "runtime": {"python": platform.python_version(), "onnx": onnx.__version__,
                    "onnxruntime": ort.__version__, "architecture": platform.machine(),
                    "available_providers": ort.get_available_providers()},
        "commands": ["capabilities", "torch capabilities", "inspect", "plan", "quantize", "autotune", "validate", "optimize", "migrate", "repack",
                     "analyze", "search-local", "recipe", "knowledge"],
        "config_versions": [1, 2, 3],
        "autotune": {"latency_tolerance": True, "adaptive_tuning": ["classification.top1"]},
        "workspace_versions": [{"goal": 1, "policy": 2, "patch": 1}, {"goal": 2, "policy": 3, "patch": 2}],
        "v3": {"search_domains": list(DOMAIN_KINDS), "profile_modes": list(QUANT_MODES), "weight_only": sorted(WEIGHT_OPS),
               "dynamic": ["MatMul", "Gemm"], "dynamic_activation": ["per_tensor", "per_token"],
               "per_token_min_opset": MIN_TOKEN_OPSET,
               "default_new_opset": DEFAULT_OPSET, "max_target_opset": MAX_TARGET_OPSET,
               "int8_min_opset": MIN_INT8_OPSET, "calibration": ["reference", "progressive"],
               "presets": list(PRESETS), "static_ppq": sorted(STATIC_OPS),
               "integer_domain": sorted(INTEGER_DOMAIN_OPS), "activation_qdq": sorted(ACTIVATION_QDQ_OPS),
               "whole_model": ["ppq", "ort", "float16", "optimizer", "standard"],
               "disk_backed": ["dynamic_int8", "weight_only_int8", "fp32"],
               "domain_policy": ["standard", "preserve"],
               "analysis": ["sensitivity", "profiles", "graphwise"]},
        "recipe_capabilities": ["fp16", "local_replay"],
        "workspace_commands": ["autotune", "prepare", "plan", "quantize", "resume", "status", "compare", "evaluate",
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
    if command == "autotune":
        from .autoquant import autotune
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--goal", type=Path, help="Goal v2 for a new workspace")
        source.add_argument("--workspace", type=Path, help="Existing workspace with an optional current v3 plan")
        parser.add_argument("-c", "--config", type=Path, help="Optional v3 seed policy")
        parser.add_argument("--profiles", help="Comma-separated profile names to try in addition to the seed")
        parser.add_argument("--groups", help="Comma-separated group IDs to search")
        parser.add_argument("--search-domains", nargs="?", const="relu,relu6,residual",
                            help="Search all or a comma-separated subset of relu, relu6, residual")
        parser.add_argument("--max-trials", type=int, default=12, help="Total proposals including seed and cached trials")
        parser.add_argument("--max-model-bytes", type=int)
        parser.add_argument("--latency-tolerance", type=float,
                            help="Relative P50 margin from the fastest eligible model (0.01 means 1%%)")
        parser.add_argument("--initial-samples", type=int,
                            help="Initial top-1 tuning prefix. Double for close finalists (default margin 1%%).")
        parser.add_argument("--ep-lib", help="Measure on SpacemiT EP. Omit for CPU diagnostics")
        parser.add_argument("--finalize", action="store_true", help="Seal and verify one winner using --ep-lib")
        parser.add_argument("-o", "--output", help="New delivery directory after successful --finalize")
        args = parser.parse_args(rest)
        for field in ("profiles", "groups", "search_domains"):
            if getattr(args, field) is not None:
                setattr(args, field, [v.strip() for v in getattr(args, field).split(",")])
        return autotune(**vars(args))
    if command == "torch":
        parser.add_argument("action", choices=["capabilities"])
        parser.parse_args(rest)
        from .torch import capabilities as torch_capabilities
        return torch_capabilities()
    if command == "capabilities":
        parser.parse_args(rest)
        return capabilities()
    if command == "migrate":
        from .migration import migrate, migrate_goal
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("-c", "--config", type=Path)
        group.add_argument("--goal", type=Path)
        parser.add_argument("--policy", type=Path, help="Restrict goal migration to this v2 policy")
        parser.add_argument("--mode", choices=["compatible", "upgrade"], default="compatible")
        parser.add_argument("-o", "--output", type=Path)
        args = parser.parse_args(rest)
        if (args.goal and args.mode != "compatible") or (args.policy and not args.goal):
            raise ValueError("Use --policy with --goal and --mode with --config")
        result = migrate_goal(args.goal, policy=args.policy) if args.goal else migrate(args.config, mode=args.mode)
        if args.output:
            if args.output.exists() or args.output.is_symlink():
                raise ValueError("Choose a new migration output path")
            write_json(args.output, result)
        return result
    if command in ("repack", "optimize"):
        from .onnx import _convert, _optimize_config, repack
        parser.add_argument("-i", "--input", required=True)
        parser.add_argument("-o", "--output", required=True)
        parser.add_argument("--external-data", choices=["auto", "inline", "external"], default="auto")
        if command == "optimize":
            parser.add_argument("--opset", type=int)
            parser.add_argument("--domain-policy", choices=["standard", "preserve", "spacemit"], default="standard")
        args = parser.parse_args(rest)
        if command == "repack":
            return repack(args.input, args.output, external_data=args.external_data)
        return _convert(args.input, _optimize_config(args.domain_policy), args.output, opset=args.opset,
                        external_data=args.external_data)[1]
    if command == "validate":
        parser.add_argument("-i", "--input", required=True, type=Path, help="Exported ONNX model")
        parser.add_argument("--sample", type=Path, action="append", default=[],
                            help="Preprocessed NPY or named NPZ input. Repeat for multiple cases.")
        parser.add_argument("--ep-lib", type=Path, help="SpacemiT EP shared library (requires --sample)")
        parser.add_argument("--cpu-fallback", choices=["report", "forbid"], default="report")
        parser.add_argument("--x64-quant-precision", action="store_true")
        parser.add_argument("--optimization-level", choices=["disabled", "basic", "extended", "all"], default="all")
        args = parser.parse_args(rest)
        from .validation import validate_model
        return validate_model(args.input, args.sample, ep_lib=args.ep_lib, cpu_fallback=args.cpu_fallback,
                              optimization_level=args.optimization_level, x64_quant_precision=args.x64_quant_precision)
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
        if command == "analyze" and not any(arg.split("=")[0] == "--request" for arg in rest):
            from .onnx import analyze
            parser.add_argument("-i", "--input", required=True)
            parser.add_argument("-q", "--candidate", required=True)
            parser.add_argument("--sample", type=Path, action="append", default=[])
            parser.add_argument("--data-list", type=Path)
            parser.add_argument("--report", type=Path)
            parser.add_argument("-o", "--output", help="New Markdown file. Use --request for local replay analysis.")
            args = parser.parse_args(rest)
            if args.data_list:
                args.sample.extend(args.data_list.parent / x.strip() for x in args.data_list.read_text().splitlines()
                                   if x.strip())
            return analyze(args.input, args.candidate, samples=args.sample, output=args.output,
                           report=load_json(args.report) if args.report else None)
        from .calibration_v2 import run_analysis, run_search
        parser.add_argument("--request", type=Path, required=True)
        args = parser.parse_args(rest)
        fn = run_analysis if command == "analyze" else run_search
        return fn(load_json(args.request), base_dir=args.request.resolve().parent)
    if command in ("plan", "quantize") and not workspace:
        from .onnx import _convert, plan
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("-c", "--config")
        group.add_argument("--preset", choices=PRESETS)
        parser.add_argument("-i", "--input")
        parser.add_argument("--opset", type=int, help="Override the policy target opset")
        if command == "quantize":
            parser.add_argument("-o", "--output")
            parser.add_argument("--external-data", choices=["auto", "inline", "external"])
        args = parser.parse_args(rest)
        if command == "quantize":
            return _convert(args.input, args.config, args.output, opset=args.opset, preset=args.preset,
                            external_data=args.external_data)[1]
        return plan(args.input, args.config, opset=args.opset, preset=args.preset)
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
