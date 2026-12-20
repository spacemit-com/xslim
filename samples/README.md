# Quantization Samples

[中文版](README_zh.md) | English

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
