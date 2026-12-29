# Examples

[中文版](examples_zh.md) | English

Step-by-step examples for the most common XSlim quantization scenarios. The ONNX examples assume XSlim is installed (`python -m pip install xslim`) and an ONNX model is available.

Ready-to-run versions of these examples can be found in the [samples](../samples/) directory.

---

## 1. Basic INT8 Quantization (ResNet-18)

The simplest way to quantize an image classification model to INT8.

**Config file** (`resnet18.json`):

```json
{
    "model_parameters": {
        "onnx_model": "models/resnet18.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [
            {
                "mean_value": [103.94, 116.78, 123.68],
                "std_value": [57.0, 57.0, 57.0],
                "color_format": "bgr",
                "preprocess_file": "PT_IMAGENET",
                "data_list_path": "./calib_data/img_list.txt"
            }
        ]
    }
}
```

**Run via CLI:**

```bash
python -m xslim -c resnet18.json
```

**Run via Python API:**

```python
import xslim

xslim.quantize_onnx_model("resnet18.json")
```

The quantized model is written to `./output/resnet18.q.onnx`.

---

## 2. Per-subgraph Precision Control (MobileNet V3)

Use `custom_setting` to apply a different precision level to a specific subgraph. This is helpful when the first few layers are sensitive to quantization errors.

**Config file** (`mobilenet_v3_small.json`):

```json
{
    "model_parameters": {
        "onnx_model": "models/mobilenet_v3_small.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [
            {
                "mean_value": [103.94, 116.78, 123.68],
                "std_value": [57.0, 57.0, 57.0],
                "color_format": "bgr",
                "preprocess_file": "PT_IMAGENET",
                "data_list_path": "./calib_data/img_list.txt"
            }
        ]
    },
    "quantization_parameters": {
        "custom_setting": [
            {
                "input_names": ["input"],
                "output_names": ["input.12"],
                "precision_level": 2
            }
        ]
    }
}
```

**Key points:**
- The subgraph from tensor `input` to tensor `input.12` is quantized at `precision_level: 2` (partial INT8, highest precision).
- The rest of the model uses the default `precision_level: 0` (full INT8).
- Use a tool like [Netron](https://netron.app) to inspect tensor names in your model.

---

## 3. Multi-input NLP Model (BERT-SQuAD)

For models with multiple non-image inputs (e.g., NLP models), set `file_type` to `npy` and provide a separate calibration list for each input.

**Config file** (`bertsquad.json`):

```json
{
    "model_parameters": {
        "onnx_model": "models/bertsquad.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [
            {
                "file_type": "npy",
                "data_list_path": "quant_dataset/unique_ids_raw_output.txt"
            },
            {
                "file_type": "npy",
                "data_list_path": "quant_dataset/segment_ids.txt"
            },
            {
                "file_type": "npy",
                "data_list_path": "quant_dataset/input_mask.txt"
            },
            {
                "file_type": "npy",
                "data_list_path": "quant_dataset/input_ids.txt"
            }
        ]
    },
    "quantization_parameters": {
        "finetune_level": 2,
        "precision_level": 2
    }
}
```

**Key points:**
- Each `input_parameters` entry corresponds to one model input in ONNX order.
- `file_type: "npy"` loads calibration data from `.npy` files.
- `precision_level: 2` keeps more layers at higher precision — recommended for Transformer models.
- `finetune_level: 2` enables block-wise calibration parameter tuning.

---

## 4. FP16 Conversion

Convert all floating-point operations to FP16. No calibration data is needed.

**Config file** (`mobilenet_v3_small_fp16.json`):

```json
{
    "model_parameters": {
        "onnx_model": "models/mobilenet_v3_small.onnx",
        "working_dir": "./output"
    },
    "quantization_parameters": {
        "precision_level": 4
    }
}
```

**Or use the CLI without a config file:**

```bash
python -m xslim -i models/mobilenet_v3_small.onnx -o output/mobilenet_fp16.onnx --fp16
```

---

## 5. Dynamic Quantization

Weights are statically quantized; activations are quantized at runtime. No calibration dataset is required.

**Config file** (`mobilenet_v3_small_dyn_quantize.json`):

```json
{
    "model_parameters": {
        "onnx_model": "models/mobilenet_v3_small.onnx",
        "working_dir": "./output"
    },
    "quantization_parameters": {
        "precision_level": 3
    }
}
```

**Or use the CLI without a config file:**

```bash
python -m xslim -i models/mobilenet_v3_small.onnx -o output/mobilenet_dynq.onnx --dynq
```

---

## 6. YOLO Detection with Automatic Decode Fusion

For supported YOLO exports, XSlim can fuse decode-heavy post-processing into a single `spacemit_functions.YoloDecode` node backed by an embedded ONNX `FunctionProto`. No extra switch is required; start with a normal detection-oriented INT8 configuration.

**Config file** (`yolo_int8.json`):

```json
{
    "model_parameters": {
        "onnx_model": "models/yolov8n.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "calibration_step": 500,
        "input_parameters": [
            {
                "color_format": "rgb",
                "mean_value": [0.0, 0.0, 0.0],
                "std_value": [255.0, 255.0, 255.0],
                "data_list_path": "./calib_data/img_list.txt"
            }
        ]
    },
    "quantization_parameters": {
        "precision_level": 1,
        "finetune_level": 2
    }
}
```

**Run via CLI:**

```bash
python -m xslim -c yolo_int8.json
```

**Key points:**
- Start with `precision_level: 1` and `finetune_level: 2` for detection models.
- When the decode pattern matches, XSlim rewrites the post-processing subgraph to `spacemit_functions.YoloDecode` and preserves the required ONNX `FunctionProto` during export.
- Open the exported model in [Netron](https://netron.app) if you want to confirm that the large decode subgraph was replaced by `YoloDecode`.
- If your export still keeps bbox / cls post-processing in a concat-heavy subgraph, use `truncate_var_names` as a fallback; see the accuracy-tuning guide.

---

## 7. Custom Preprocessing

Use your own preprocessing function when the built-in `PT_IMAGENET` / `IMAGENET` presets don't match your pipeline.

**Preprocessing script** (`preprocess.py`):

```python
from typing import Sequence
import torch
import cv2
import numpy as np

def preprocess_impl(path_list: Sequence[str], input_parametr: dict) -> torch.Tensor:
    """
    Args:
        path_list: List of file paths for one calibration batch.
        input_parametr: The corresponding entry from calibration_parameters.input_parameters.
    Returns:
        A batched torch.Tensor of shape [batch, C, H, W].
    """
    batch_list = []
    mean_value = input_parametr["mean_value"]
    std_value = input_parametr["std_value"]
    input_shape = input_parametr["input_shape"]
    for file_path in path_list:
        img = cv2.imread(file_path)
        img = cv2.resize(img, (input_shape[-1], input_shape[-2]), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32)
        img = (img - mean_value) / std_value
        img = np.transpose(img, (2, 0, 1))
        img = torch.from_numpy(img)
        img = torch.unsqueeze(img, 0)
        batch_list.append(img)
    return torch.cat(batch_list, dim=0)
```

**Config file** (`resnet18_custom_preprocess.json`):

```json
{
    "model_parameters": {
        "onnx_model": "models/resnet18.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [
            {
                "mean_value": [103.94, 116.78, 123.68],
                "std_value": [57.0, 57.0, 57.0],
                "color_format": "bgr",
                "preprocess_file": "./preprocess.py:preprocess_impl",
                "data_list_path": "./calib_data/img_list.txt"
            }
        ]
    }
}
```

**Key points:**
- `preprocess_file` follows the format `"path/to/script.py:function_name"`.
- The function receives a list of file paths and the full `input_parameters` entry as a dict.
- It must return a batched `torch.Tensor` of shape `[batch, C, H, W]`.
- For multi-input models with similar preprocessing, the same function can be reused across entries.

---

## 8. Python API

All scenarios above can be driven through the Python API instead of the CLI.

```python
import xslim
import onnx

# From a JSON config file
xslim.quantize_onnx_model("resnet18.json")

# From a Python dict
config = {
    "model_parameters": {
        "onnx_model": "models/resnet18.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [{
            "mean_value": [103.94, 116.78, 123.68],
            "std_value": [57.0, 57.0, 57.0],
            "color_format": "bgr",
            "preprocess_file": "PT_IMAGENET",
            "data_list_path": "./calib_data/img_list.txt"
        }]
    }
}
xslim.quantize_onnx_model(config)

# Override model paths at call time (string path)
xslim.quantize_onnx_model("resnet18.json", "input.onnx", "output.onnx")

# Pass an already-loaded onnx.ModelProto; returns the quantized ModelProto
onnx_model = onnx.load("models/resnet18.onnx")
quantized_model = xslim.quantize_onnx_model("resnet18.json", onnx_model)
```

---

## 9. Static Quantization Input Check

Static INT8 quantization must start from the original floating-point ONNX model. If the input model already contains ONNX quantization nodes such as `QuantizeLinear` or `DequantizeLinear`, XSlim rejects the model instead of quantizing it again.

**Recommended workflow:**

```bash
# ✅ Static INT8 from a floating-point model
python -m xslim -c resnet18.json

# ✅ Dynamic quantization or FP16 conversion can be run explicitly without calibration data
python -m xslim -i models/mobilenet_v3_small.onnx -o output/mobilenet_dynq.onnx --dynq
python -m xslim -i models/mobilenet_v3_small.onnx -o output/mobilenet_fp16.onnx --fp16
```

If you need to exclude known-sensitive operators in these config-free conversion modes, pass comma-separated operator types or names:

```bash
python -m xslim -i input.onnx -o output.onnx --dynq --ignore_op_types Softmax,LayerNormalization
python -m xslim -i input.onnx -o output.onnx --fp16 --ignore_op_names /model/head/MatMul
```

---

## Tips

- **Calibration sample count**: 100–300 samples are usually sufficient. More samples improve calibration quality but increase runtime.
- **Choosing precision level**: Start with `precision_level: 0`. If accuracy drops, try `1` or `2`. Use `4` (FP16) only when INT8 quality is insufficient.
- **Transformer models**: Use `precision_level: 1` or `2` combined with `finetune_level: 2` for best results.
- **YOLO models**: Start with `precision_level: 1` and `finetune_level: 2`. If the output model contains `spacemit_functions.YoloDecode`, automatic decode fusion succeeded; otherwise consider `truncate_var_names` as a fallback.
- **Inspecting tensor names**: Use [Netron](https://netron.app) to visualize the ONNX graph and find tensor names for `custom_setting`, `truncate_var_names`, or fused YOLO decode validation.
- **Operator coverage**: XSlim 2.1.0 improves support for opset-24 `Pad`, scalar reduce inputs, axes-input reduce operators, comparison/logical operators, and common activation/unary operators used by modern ONNX exports.

## V2 conversion and experiments

Place [float.json](../samples/v2/float.json) next to your model.onnx, check the plan and convert. The [workspace guide](agent_workflow.md) covers experiments, acceptance and replay without an agent.

```bash
xslim inspect -i model.onnx --json
xslim plan -c float.json --json
xslim quantize -c float.json -o converted.onnx --json
```

For a multi-input workspace, save each preprocessed batch with `np.savez("case.npz", x=x, mask=mask)`, using the real ONNX input names. List these archives in `inputs.calibration`. In the static configuration use two entries in `calibration_parameters.input_parameters`, one for `x` and one for `mask`. Give both entries `file_type: "npz"` and the same `data_list_path`. See [static inputs](static_region.md).

Use the [COCO goal](../samples/v2/goal-coco.json) with the [split helper](../samples/v2/prepare_coco.py) and the [detection contract](evaluator_v2.md).

## TorchAO

The native frontend captures an FP32 module and a tuple of example inputs with `torch.export.export(strict=True)`. Reload a clean model for each trial since capture may share parameters. Here the calibration iterator yields input tensors. PTQ uses eval mode. For QAT the train callback creates an optimizer after preparation and backpropagates the task loss. Disabling observers keeps fake quantization active.


```python
import torch
from xslim.torch import XSlimQuantizer, prepare, convert
from torchao.quantization.pt2e import disable_observer

def int8(model, example, calibration, train=None):
    qat = train is not None
    quantizer = XSlimQuantizer(is_qat=qat)
    prepared = prepare(model.train(qat), (example,), quantizer=quantizer, freeze_bn=qat)
    with torch.no_grad():
        for x in calibration:
            prepared(x)
    if qat:
        prepared.apply(disable_observer)
        train(prepared)
    return convert(prepared), quantizer.decisions
```

Convolution (including grouped and depthwise) and Linear use signed INT8 with symmetric per-output-channel weights and affine per-tensor activations, both in [-128, 127]. Bias and graph I/O remain floating point. Residual addition and branches do not force shared parameters. Pass `exclude_modules=("classifier",)` to the quantizer to skip a subtree. Inspect `decisions` for annotation coverage and profile the runtime for actual execution precision.

TorchAO 0.13 rewrites training Conv-BN literals. Default QAT accepts standard training Conv-BN (numeric padding, eps=1e-5, momentum=0.1). Conv-BN with string padding requires frozen statistics. Use `freeze_bn=True` to fold Conv-BN with its original running statistics and epsilon before short fine-tuning. This does not train nonstandard BN statistics. Unsafe folds with shared convolution parameters or multiple consumers raise errors. Set training-dependent control flow such as stochastic depth before capture, as switching the graph to eval cannot restore arbitrary branches. See the [three-classifier example](../samples/README.md#torchao).

### Initialize QAT with PTQ statistics

Use the imports above. Calibration collects activation histograms and per-output-channel weight ranges with fake quantization off. Disable dropout and stochastic depth before capture when appropriate. This example uses a classification loss.

```python
q = XSlimQuantizer(is_qat=True, qparam_init="ptq", qparam_update="lsq")
prepared = prepare(model.train(), (example,), quantizer=q, freeze_bn=True)
with torch.no_grad():
    for x in calibration:
        prepared(x)
q.initialize_qat(prepared)
optimizer = torch.optim.SGD(prepared.parameters(), lr=1e-5, momentum=0.9)
for x, labels in train_loader:
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(prepared(x), labels)
    loss.backward()
    optimizer.step()
converted = convert(prepared)
```

Use `qparam_update="frozen"` for fixed scales while still training the model weights. Call `initialize_qat` once before optimizer construction to replace the observers in place and register LSQ scales. Calling `disable_observer` alone cannot switch the graph to QAT. Do not re-enable the frozen observers. For checkpoint reloads, initialize the same training stage and policy before loading the training state.

### Export W4A8 and W4A4

Use the imports above. Change activation_bits to 8 for W4A8. For QAT, pass the same bit settings to the previous training example, run `initialize_qat` after calibration and export only after `convert`.

```python
from xslim.torch import XSlimQuantizer, export_onnx

q = XSlimQuantizer(weight_bits=4, activation_bits=4)
p = prepare(model.eval(), (example,), quantizer=q)
with torch.no_grad():
    for x in calibration:
        p(x)
converted = convert(p)
export_onnx(converted, (example,), "w4a4.onnx", input_names=["image"])
```

PyTorch stores 4-bit codes in INT8 tensors. Plain torch.onnx.export can lose A4 clipping. Here `export_onnx` reads the converted graph's actual ranges, uses opset 21 for W4, encodes weights and corresponding zero points as INT4 and selects INT4 zero points for A4 Q/DQ. W8A8 keeps opset 18. This supports single-file, statically quantized graphs with one precision policy. Choose a fresh output path.

Use the following optimization level for W4A4 on ORT 1.31.1 CPU. More aggressive defaults can propagate INT4 into unsupported pooling operators or fail during Clip fusion. Profile actual kernel precision separately. For the XSlim comparison, also disable the bias rewrite to keep the original FP32 bias. The example matches the CPU evaluation settings for this experiment.

```python
import onnxruntime as ort

options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1
options.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
options.add_session_config_entry("session.qdqisint8allowed", "1")
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
options.add_session_config_entry("session.inter_op.allow_spinning", "0")
session = ort.InferenceSession("w4a4.onnx", options, providers=["CPUExecutionProvider"])
```

<a id="v3"></a>
## Standard dynamic INT8 and mixed profiles

Run from the repository root. The dynamic sample uses weight-only INT8 when dynamic MatMul is ineligible and FP32 otherwise. It needs no calibration. Remove `compact` from fallback for a dynamic-only comparison.

```bash
xslim plan -c samples/v3/dynamic.json -i model.onnx --json
xslim quantize -c samples/v3/dynamic.json -i model.onnx -o output/dynamic.onnx --json
```

```python
import xslim
plan = xslim.onnx.plan("model.onnx", "samples/v3/dynamic.json")
print(plan["coverage"], plan["target_opset"])
xslim.onnx.quantize("model.onnx", "samples/v3/dynamic.json", "output/python.onnx")
```

For the [mixed example](../samples/v3/mixed.json), copy the JSON next to a classifier with an `image` input, Conv, constant-B MatMul, Gemm and Add. Provide preprocessed NPY tensors under `data/` and one relative filename per line in `data/calibration.txt`. Adapt the rules and names to your graph. Run `xslim quantize -c mixed.json -o mixed.onnx --json`. Inspect `mixed.plan.json` for decisions and `mixed.report.json` for realized operators, INT8 code storage and calibration evidence. See the [workspace example](agent_workflow.md#v3).

<a id="dynamic-token"></a>
## Dynamic Gemm and per-token activations

```bash
xslim quantize -c samples/v3/dynamic.json -i model.onnx -o tensor.onnx --json
xslim quantize -c samples/v3/dynamic_token.json -i model.onnx -o token.onnx --json
```

The samples change only the activation setting. Both use dynamic INT8 for eligible Gemm and MatMul operators, then weight-only or FP32 fallback. To select different modes within one graph, bind projection rules to two profiles.

```json
{
  "schema_version": 3,
  "precision_policy": {
    "default": "fp32",
    "profiles": {
      "whole": {"mode": "dynamic_int8", "activation": {"granularity": "per_tensor"}},
      "rows": {"mode": "dynamic_int8", "activation": {"granularity": "per_token"}}
    },
    "rules": [
      {"id": "attention", "match": {"op_type": "MatMul", "constant_inputs": [1]}, "use": "rows"},
      {"id": "classifier", "match": {"op_type": "Gemm"}, "use": "whole"}
    ]
  }
}
```

Inspect the `dynamic_activations` counts in the plan and the `source_op_type`, `activation_granularity`, `activation_scale` and `activation_zero_point` entries in the report. These last two fields are graph value names, computed at runtime. For deployment check the actual provider assignments. Per-token reductions, row quantization and integer zero-point correction can prevent the fused per-tensor path and require CPU fallback.

<a id="validate"></a>
## Validate a deployment artifact

Run from the source root with an eligible floating model and its preprocessed input. Keep the target opset identical in planning and conversion. Compare the plan digest against the conversion result before using the report.

```bash
xslim plan -c samples/v3/dynamic.json -i model.onnx --opset 24 --json
xslim quantize -c samples/v3/dynamic.json -i model.onnx -o out/model.onnx --opset 24 --json
xslim validate -i out/model.onnx --json
xslim validate -i out/model.onnx --sample input.npy --json
```

For a multi-input model, use an NPZ archive per case with one array for each input. To check several shapes on the target, set `SPACEMIT_EP_LIB` to its installed library and run the unchanged artifact.

```bash
xslim validate -i encoder.onnx --sample short.npz --sample long.npz \
  --ep-lib "$SPACEMIT_EP_LIB" --cpu-fallback report --json
```

Review `result.partitions` for each shape and repeat with `--cpu-fallback forbid` if CPU fallback is unacceptable. When an optimization affects loading, compare with `--optimization-level basic` for diagnosis, then validate with the actual deployment settings. Use the workspace evaluator for task accuracy and latency.

## AutoQuant

Copy the [example goal](../samples/v3/autoquant.json) into your project. Provide the model, lists and labels it names. Choose either command or Python for the initial search, which requires a new workspace.

```bash
xslim autotune --goal autoquant.json --profiles whole,rows,compact,fp32 --max-trials 8 --json
```

```python
from xslim import onnx as xs

result = xs.autotune(goal="autoquant.json", profiles=["whole", "rows", "compact", "fp32"], max_trials=8)
if result.get("selected"):
    print(result["model"], result["pareto"])
else:
    print(result["state"], result.get("stop_reason"))
```

### Compare activation domain propagation

Prepare a model and calibration data following the [v3 static example](../samples/v3/static.json). Keep bias and activation types fixed. Check placement with `xslim validate -i after.onnx --ep-lib ./libonnxruntime_ep_spacemit.so --sample input.npy --cpu-fallback forbid` and repeat for before.onnx.

```python
import json
from pathlib import Path
from xslim import onnx as xs

folder = Path("samples/v3").resolve()
cfg = json.loads((folder / "static.json").read_text())
cfg["calibration_parameters"]["input_parameters"][0]["data_list_path"] = str(folder / "data/calibration.txt")
cfg["quantization_parameters"]["analysis_enable"] = False
for flag, name in [(False, "before"), (True, "after")]:
    cfg["quantization_parameters"]["propagate_domains"] = flag
    xs.quantize(folder / "model.onnx", cfg, name + ".onnx")
print(json.loads(Path("after.report.json").read_text())["domain_propagation"])
```

### Tune domain propagation on a fixed static model

Use [goal 2](../samples/v3/domain-goal.json) and [the static seed](../samples/v3/static.json) in the same project directory as `goal.json` and `static.json`. Supply the model, label file and three data lists. Choose either example for a new run. With this seed, `--profiles static` keeps precision fixed. To vary only activation saturation, pass `--search-domains relu,relu6` instead.

```bash
xslim autotune --goal goal.json -c static.json --profiles static --search-domains --max-trials 8 --ep-lib ./libonnxruntime_ep_spacemit.so --json
```

```python
from xslim import onnx as xs

result = xs.autotune(goal="goal.json", config="static.json", profiles=["static"],
                     search_domains=["relu", "relu6", "residual"], max_trials=8,
                     ep_lib="./libonnxruntime_ep_spacemit.so")
print(result["state"], result.get("selected_domains"), result.get("model"))
```

### Compare models within 1% of the fastest P50

Use the domain search files above and a tuning list with at least 64 separate images. For a pool of 1,000, two closely matched finalists can advance through 64, 128, 256, 512 and 1,000 images. Allow eight additional evaluation trials in that case. Choose either interface for a new workspace.

```bash
xslim autotune --goal goal.json -c static.json --profiles static --search-domains --latency-tolerance 0.01 --initial-samples 64 --max-trials 8 --ep-lib ./libonnxruntime_ep_spacemit.so --json
```

```python
from xslim import onnx as xs

result = xs.autotune(goal="goal.json", config="static.json", profiles=["static"],
                     search_domains=True, max_trials=8, latency_tolerance=0.01,
                     initial_samples=64, ep_lib="./libonnxruntime_ep_spacemit.so")
print(result.get("best_latency"), result.get("selected"), result.get("selection"))
```
