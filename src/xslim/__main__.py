#!/usr/bin/env python3
# Copyright (c) 2023 SpacemiT. All rights reserved.
import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xslim", formatter_class=argparse.RawTextHelpFormatter,
        epilog="Commands: capabilities, torch capabilities, inspect, plan, quantize, validate, analyze, search-local, "
               "recipe, knowledge, prepare, status, resume, evaluate, benchmark, compare, "
               "finalize, export, replay, verify. Use xslim COMMAND --help.",
    )
    parser.add_argument("--version", action="store_true", help="Show the XSlim version.")
    parser.add_argument("-c", "--config", required=False, default=None, help="Path to the Xquant Config.")
    parser.add_argument("-i", "--input_path", required=False, default=None, help="Path to the Input ONNX Model.")
    parser.add_argument("-o", "--output_path", required=False, default=None, help="Path to the Output ONNX Model.")
    parser.add_argument("--fp16", required=False, action="store_true", help="convert onnx model to fp16.")
    parser.add_argument("--dynq", required=False, action="store_true", help="convert onnx model to dynq.")
    parser.add_argument("--ignore_op_types", required=False, default="", help="Ignore op types.")
    parser.add_argument("--ignore_op_names", required=False, default="", help="Ignore op names.")
    parser.add_argument(
        "--opset",
        required=False,
        type=int,
        default=None,
        help="Convert the default ai.onnx opset to the target version.",
    )
    return parser


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and not argv[0].startswith("-"):
        from xslim.commands import main as commands_main
        return commands_main(argv)
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        from ._version import __version__
        print(f"xslim {__version__}")
        return 0
    if args.config is None and (args.input_path is None or args.output_path is None):
        parser.print_help()
        return 1

    if args.config is None:
        from .logger import logger

        precision_level = 100
        if args.fp16:
            precision_level = 4
        elif args.dynq:
            precision_level = 3

        if precision_level == 3:
            logger.info("No config provided, using default config, dynamic quantization...")
        elif precision_level == 4:
            logger.info("No config provided, using default config, convert onnx model to fp16...")
        elif precision_level >= 100:
            logger.info("No config provided, using default config, only simplify onnx model...")

        args.config = {
            "quantization_parameters": {
                "precision_level": precision_level,
                "ignore_op_types": [item for item in args.ignore_op_types.split(",") if item != ""],
                "ignore_op_names": [item for item in args.ignore_op_names.split(",") if item != ""],
            },
        }
        if args.opset is not None:
            args.config["model_parameters"] = {"opset": args.opset}
    elif args.opset is not None:
        from .policy import load_json
        config = load_json(args.config)
        if isinstance(config, dict) and ("schema_version" in config or "precision_policy" in config):
            # Keep the source path for relative inputs and output alias protection.
            from .mixed import convert_model
            convert_model(args.config, args.input_path, args.output_path, opset=args.opset)
            return 0
        config.setdefault("model_parameters", {})["opset"] = args.opset
        args.config = config

    from . import quantize_onnx_model

    quantize_onnx_model(args.config, args.input_path, args.output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
