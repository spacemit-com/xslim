# XSlim

[中文版](README_zh.md) | English

[![Version](https://img.shields.io/github/v/tag/spacemit-com/xslim?sort=semver&label=version&color=blue)](https://github.com/spacemit-com/xslim/releases)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.11-blue.svg)](https://www.python.org/)

**XSlim** is a Post-Training Quantization (PTQ) tool developed by [SpacemiT](https://www.spacemit.com). It integrates chip-optimized quantization strategies and provides a unified interface for ONNX model quantization via JSON configuration files.

---

- [Features](#features)
- [Installation](#installation)
- [Agent mode](#agent-mode)
- [Quick Start](#quick-start)
- [Documentation](#documentation)
- [Samples](#samples)
- [Changelog](#changelog)
- [Contributing](#contributing)
- [License](#license)

## Features

- [Native PyTorch](doc/examples.md#torchao) supports W8A8, W4A8 and W4A4 PTQ and QAT for Conv2d and Linear with the built-in TorchAO frontend and a separate XSlimQuantizer. Initialize QAT from PTQ statistics with fixed scales or learned step sizes (LSQ).
- [**Agent mode**](#agent-mode) lets dsh, Codex and Claude Code tune for accuracy and latency within a budget and produce a model you can rebuild independently
- **INT8 / FP16 / Dynamic Quantization** – multiple precision levels for different deployment scenarios
- **JSON-driven configuration** – simple, declarative quantization setup
- **Python API & CLI** – use as a library or from the command line
- **Custom preprocessing** – plug in your own preprocessing functions
- **Expanded ONNX operator coverage** – run Graphwise Analysis and quantization on models that use common arithmetic, activation, comparison, reduction, dropout, and opset-24 `Pad` patterns
- **Automatic YOLO decode fusion** – fuse supported YOLO decode subgraphs into a single `spacemit_functions.YoloDecode` node
- **ONNX Function-aware export** – preserve embedded FunctionProto definitions and emit required custom-domain imports automatically
- **GridSample compatibility** – map ONNX `linear` and `cubic` modes to the names expected by the PyTorch executor
- **Output shape preservation** – recover original dimensions that remain unknown after ONNX shape inference
- **ONNX-based workflow** – built on the ONNX ecosystem

## Installation

V3 supports dynamic INT8 for MatMul and Gemm with constant B. Choose [per-tensor or per-token activations](doc/examples.md#dynamic-token) without calibration.

3.0 requires Python ≥3.11, ONNX ≥1.22.0 and <1.23, and ONNX Runtime ≥1.31.1 and <1.32. Keep your existing 2.x environment for Python 3.9/3.10. New graphs built with `xslim.make_onnx_model(graph)` default to opset 26. See [migration and opset selection](doc/configuration.md#v3) for existing models. The [v3 samples](samples/v3/) combine static, dynamic and weight-only INT8 with FP16 on different consumer edges.

The default installation includes TorchAO and ONNXScript. XSlim 3.0 requires `torch==2.8.*`, `torchvision==0.23.*`, `torchao==0.13.0` and `onnxscript==0.7.2`. Use a separate environment if other projects require a different PyTorch version. Run `xslim torch capabilities --json` to check PT2E and ONNX export. Existing `xslim[torchao]` install commands still work.

```bash
python -m pip install xslim
```

Or install from source:

```bash
git clone https://github.com/spacemit-com/xslim.git
cd xslim
python -m pip install .
```

For local development, use an editable install:

```bash
python -m pip install -e .
```

Build metadata is defined in `pyproject.toml`, and the import package lives under the standard `src/` layout. To build source and wheel distributions locally:

```bash
python -m pip install --upgrade build
python -m build
```

### Check your installation

```bash
xslim --version
xslim capabilities --json
xslim validate -i model.onnx --sample input.npy --json
```

Use `validate` directly on the source or exported ONNX model. Without a sample it checks the graph and session load only. Supply a preprocessed NPY or NPZ case to run inference. See [deployment checks](doc/examples.md#validate) for SpacemiT EP fallback diagnostics.

## Agent mode

With XSlim 3.0, you can give **dsh, Codex or Claude Code** accuracy and performance targets, a device and a time budget. The agent uses the shared `xslim-tune` skill to choose candidates and adjust sensitive layers based on measurements. The XSlim CLI converts and evaluates models and saves the files needed for replay.

### Enable the skill in a model project

Run these commands from the XSlim source root containing `plugins/`. Set `PROJECT` to an existing model project directory.

```bash
PROJECT=../my-model
python -m pip install .
xslim capabilities --json
python plugins/install.py --host codex --project "$PROJECT"
```

Replace `codex` with `dsh`, `claude` or `all` to select other hosts. The installer copies the skill into the project. Reopen a session there and make sure the host can find `xslim` on `PATH`. See the [plugin guide](plugins/README.md) for native plugins and skill discovery.

### Give the agent a goal

Provide a floating-point ONNX model, representative samples and the preprocessing used in deployment. Include labels and evaluation rules when available. For an image classifier, try the following request.

> Use `xslim-tune` to optimize `model.onnx`. The `data/` directory contains preprocessed calibration, tuning and independent validation sets with class labels. Target SpacemiT EP ORT Default on K3 with four threads. Keep the Top-1 drop within 0.5 percentage points of FP32 and P95 latency at or below 25 ms. Minimize P50 latency within one hour. Report accuracy, latency and model size for each candidate and deliver a passing model with replay commands.

- V2 evaluates static and dynamic INT8 separately. A [v3 goal](samples/v3/goal.json) can authorize static, dynamic and weight-only INT8 in the same graph. Both support floating-point regions. Static regions require calibration inputs.
- Start with a [classification goal](samples/v2/goal-task.json), a [numerical goal](samples/v2/goal-numeric.json) or a [COCO detection goal](samples/v2/goal-coco.json). For COCO evaluation install `python -m pip install ".[coco]"` and follow the [sample preparation guide](samples/README.md).
- Use task metrics when available. If task evaluation is unavailable, compare outputs against FP32 on real inputs and mark task accuracy as unverified in the report.
- For board acceptance, pass the matching EP library via `--ep-lib` on the target device. Host-only measurements leave board performance unverified. Only the `delivered` state confirms overall acceptance.

### Check progress and replay a result

In the model project, use `status` to check the `run` workspace and `compare` to review candidates. After exporting an accepted result to `delivery`, keep the original ONNX model, the manifest and the frozen files it references. Use `replay` to rebuild the model without an agent.

```bash
xslim status --workspace run --json
xslim compare --workspace run --json
xslim replay --manifest delivery/manifest.json -i model.onnx -o rebuilt.onnx --json
```

See [workspaces, acceptance and delivery](doc/agent_workflow.md) and [recipes and offline knowledge](doc/knowledge.md). For confidential projects, set `XSLIM_KNOWLEDGE_MODE=isolated` before launching the host to disable cross-run reuse of local knowledge.

## Quick Start

### AutoQuant mixed-precision search

Prepare a [goal](samples/v3/autoquant.json), floating model and independent data splits. Run `xslim autotune --goal autoquant.json --json` to compare candidates on tuning accuracy, measured latency and model size. See [resume and target acceptance](doc/agent_workflow.md#autoquant).

Use `xslim autotune --search-domains` to compare ReLU, ReLU6 and residual propagation independently for static models. See [examples](doc/examples.md).

For close latency results, enable [a relative P50 margin and adaptive classification sampling](doc/agent_workflow.md#adaptive).

### Python API

See [frontends and migration](doc/frontends.md). Use `xslim.onnx` for floating ONNX models. For native PyTorch, import `XSlimQuantizer`, `prepare`, `convert` and `export_onnx` from `xslim.torch`.

```python
from xslim import onnx as xs

plan = xs.plan("model.onnx", preset="dynamic_int8")
print(plan["coverage"])
xs.quantize("model.onnx", output_path="int8.onnx", preset="dynamic_int8")
xs.validate("int8.onnx", ["input.npy"])
```

```bash
xslim plan -i model.onnx --preset dynamic_token --json
xslim quantize -i model.onnx --preset dynamic_token -o token.onnx --json
xslim migrate -c config.json -o compatible.json
```

### Compatibility commands

`xslim.quantize_onnx_model(config, source, output)` remains available. The following config-free flags use whole-model backends. Operator coverage and domains may differ from the v3 presets above.

```bash
# Installed CLI entry point
xslim --config config.json

# Module entry point also remains available
python -m xslim --config config.json

# Specify input and output model paths
xslim -c config.json -i input.onnx -o output.onnx

# Dynamic quantization (no config file needed)
xslim -i input.onnx -o output.onnx --dynq

# FP16 conversion (no config file needed)
xslim -i input.onnx -o output.onnx --fp16

# Convert the default ai.onnx opset to a target version
xslim -i input.onnx -o output.onnx --opset 20

# ONNX simplification only (no config file needed)
xslim -i input.onnx -o output.onnx
```

For config-free dynamic quantization and FP16 conversion, you can exclude operators with comma-separated names or types:

```bash
xslim -i input.onnx -o output.onnx --dynq --ignore_op_types Softmax,LayerNormalization
xslim -i input.onnx -o output.onnx --fp16 --ignore_op_names /model/head/MatMul
```

Static INT8 quantization expects a floating-point input model. If the model already contains `QuantizeLinear` or `DequantizeLinear`, XSlim stops with a clear error instead of quantizing an already-quantized graph again.

For supported YOLO exports, no extra switch is required: XSlim will try to fuse decode-heavy post-processing into `spacemit_functions.YoloDecode` during simplification and keep the corresponding ONNX `FunctionProto` in the exported model.

## Documentation

- [Configuration Reference](doc/configuration.md) – Full description of all JSON configuration options
- [Examples](doc/examples.md) – Step-by-step guides for INT8, FP16, dynamic quantization, custom preprocessing, and more
- [Accuracy Tuning Guide](doc/accuracy_tuning.md) – How to diagnose and improve quantization accuracy

## Samples

See the [samples](samples/) directory for ready-to-run examples covering ResNet-18, MobileNet V3, BERT, and more. YOLO-specific usage notes are documented in the examples and accuracy-tuning guides.

## Changelog

For a full list of published versions, see the [Releases](https://github.com/spacemit-com/xslim/releases) page.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for
branch naming, PR titles, code style and verification requirements, then open an
[issue](https://github.com/spacemit-com/xslim/issues) or submit a
[pull request](https://github.com/spacemit-com/xslim/pulls).

## License

This project is licensed under the [Apache License 2.0](LICENSE).
