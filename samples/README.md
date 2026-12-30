# Quantization Samples

[中文版](README_zh.md) | English

[Quantization frontends, v3 presets and migration](../doc/frontends.md)

This directory contains ready-to-run quantization examples for XSlim.

## Setup

Download the sample models and calibration data:

```bash
bash download_data.sh
```

## Usage

Run quantization via the command line:

```bash
python -m xslim -c resnet18.json
python -m xslim -c mobilenet_v3_small.json
python -m xslim -c resnet18_custom_preprocess.json
python -m xslim -c bertsquad.json
python -m xslim -c mobilenet_v3_small_fp16.json
python -m xslim -c mobilenet_v3_small_dyn_quantize.json
```

Or use the Python API (see `demo.py`):

```python
import xslim

xslim.quantize_onnx_model("resnet18.json")
```

## Sample Configurations

| Config File | Description |
|---|---|
| `resnet18.json` | INT8 quantization for ResNet-18 |
| `mobilenet_v3_small.json` | INT8 quantization for MobileNet V3 Small with per-subgraph settings |
| `resnet18_custom_preprocess.json` | INT8 quantization with a custom preprocessing function |
| `bertsquad.json` | INT8 quantization for BERT-SQuAD (numpy inputs) |
| `mobilenet_v3_small_fp16.json` | FP16 conversion for MobileNet V3 Small |
| `mobilenet_v3_small_dyn_quantize.json` | Dynamic quantization for MobileNet V3 Small |

## Notes

- Static INT8 examples expect floating-point ONNX inputs. If a model already contains `QuantizeLinear` or `DequantizeLinear`, use the original floating-point export instead.
- XSlim 2.1.0 improves compatibility with modern ONNX exports, including opset-24 `Pad`, scalar reduce tensors, axes-input reduce operators, additional comparison/logical operators, and common activation/unary operators.

## V2 examples

The float, dynamic and static JSON files in [v2](v2/) describe separate candidates. Adapt the model, node selectors, inputs, lists and thresholds. goal-task uses labeled classification, and goal-numeric checks output agreement. Supply your own model and inputs. See the [workflow](../doc/agent_workflow.md).

## Prepare detection inputs

Run from the checkout root with an annotated COCO subset and a new output directory.

```bash
python -m pip install ".[coco]"
python samples/v2/prepare_coco.py --images "$IMAGES" --annotations "$ANNOTATIONS" --output data --calibration 32 --tuning 68 --side 640 --seed 220
```

Copy [goal-coco.json](v2/goal-coco.json) next to data, then set the real model and inputs.annotations. The script emits NPY files, split lists and letterbox.json. Original annotations remain in place. With 500 images the example reserves 400 for validation. Check class coverage and sample provenance.

## TorchAO

Run `python -m pip install .` from the repository root. Provide local torchvision weights. Each manifest row contains an image path relative to the manifest, a space and a zero-based ImageNet label. Calibration ignores labels. Add a separate `--train train.txt` to enable one QAT pass or omit it for PTQ. The example disables stochastic depth and dropout, freezes BN and uses each weight preset to export batch-one ONNX (opset 18 for W8 or 21 for W4). Use a fresh output path.

```bash
python samples/torchao_int8.py --model resnet50 --weights resnet50-11ad3fa6.pth --calibration calib.txt --output r50.onnx
python samples/torchao_int8.py --model mobilenet_v2 --weights mobilenet_v2-7ebf99e0.pth --calibration calib.txt --train train.txt --output mobile-qat.onnx
python samples/torchao_int8.py --model efficientnet_v2_s --weights efficientnet_v2_s-dd5fe13b.pth --calibration calib.txt --train train.txt --output eff-qat.onnx
```

Use the same training manifest for both commands. For W8A8, omit `--qat-strategy` for legacy EMA training or omit both the strategy and `--train` for standard PTQ.

```bash
python samples/torchao_int8.py --model resnet50 --weights resnet50-11ad3fa6.pth --calibration calib.txt --train train.txt --qat-strategy frozen --output r50-frozen.onnx
python samples/torchao_int8.py --model resnet50 --weights resnet50-11ad3fa6.pth --calibration calib.txt --train train.txt --qat-strategy lsq --output r50-lsq.onnx
```

Use the same script for low-bit models. W4 training requires an explicit frozen or LSQ strategy. See [INT4 runtime settings](../doc/examples.md#torchao).

```bash
python samples/torchao_int8.py --model resnet50 --precision w4a8 --weights resnet50-11ad3fa6.pth --calibration calib.txt --output r50-w4a8.onnx
python samples/torchao_int8.py --model mobilenet_v2 --precision w4a4 --weights mobilenet_v2-7ebf99e0.pth --calibration calib.txt --train train.txt --qat-strategy frozen --output mobile-w4a4.onnx
python samples/torchao_int8.py --model efficientnet_v2_s --precision w4a8 --weights efficientnet_v2_s-dd5fe13b.pth --calibration calib.txt --train train.txt --qat-strategy lsq --output eff-w4a8.onnx
```

## V3 policies

Run `python -m xslim quantize -c samples/v3/dynamic.json -i model.onnx -o dynamic.onnx` from the project root. The [mixed classifier and goal](v3/) require real lists and matching node types. See [policy examples](../doc/examples.md#v3) and [workspace commands](../doc/agent_workflow.md#v3).

To compare dynamic activation ranges on the same Gemm and MatMul projections, run the [per-token policy](v3/dynamic_token.json) in place of [per-tensor](v3/dynamic.json). Keep the input, opset and preprocessing fixed and use different output paths. See [the two commands](../doc/examples.md#dynamic-token).

Use the [AutoQuant classification goal](v3/autoquant.json) for mixed precision. See [inputs and commands](../doc/agent_workflow.md#autoquant).

Pair [domain-goal.json](v3/domain-goal.json) with [static.json](v3/static.json) to [tune ReLU, ReLU6 and residual propagation](../doc/examples.md).
