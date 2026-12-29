# Quantization Accuracy Tuning Guide

[中文版](accuracy_tuning_zh.md) | English

This guide explains how to systematically diagnose and improve model accuracy after quantization with XSlim.

---

## Table of Contents

1. [Choosing a Quantization Strategy](#1-choosing-a-quantization-strategy)
2. [Tuning Workflow Overview](#2-tuning-workflow-overview)
3. [Step 1: Check Input Preprocessing](#3-step-1-check-input-preprocessing)
4. [Step 2: Calibration Dataset Size](#4-step-2-calibration-dataset-size)
5. [Step 3: Adjust precision_level and finetune_level](#5-step-3-adjust-precision_level-and-finetune_level)
6. [Step 4: Read the Graphwise Analysis Report](#6-step-4-read-the-graphwise-analysis-report)
7. [Step 5: Targeted Tuning Based on Analysis Results](#7-step-5-targeted-tuning-based-on-analysis-results)
8. [Quick Reference](#8-quick-reference)

---

## 1. Choosing a Quantization Strategy

XSlim supports three quantization strategies. Try them in the following priority order:

| Priority | Strategy | `precision_level` | Notes |
|:---:|---|:---:|---|
| 1 | **Static INT8 quantization** | `0`–`2` | Weights and activations are both quantized statically. Highest compression, fastest inference. **Start here.** |
| 2 | **Dynamic quantization** | `3` | Weights are quantized statically; activations are quantized at runtime. No calibration data required. Suitable for models with unstable activation distributions (e.g., certain NLP models). |
| 3 | **FP16 conversion** | `4` | All floating-point operators are converted to FP16. No calibration data required. Minimal accuracy loss but lower compression and speedup than INT8. |

> **Recommendation:** Fully tune static INT8 quantization first. Only consider dynamic quantization or FP16 when INT8 accuracy cannot meet your requirements.

### Quick Comparison

| Strategy | Calibration Data | Accuracy Risk | Inference Speedup | Typical Use Case |
|---|:---:|:---:|:---:|---|
| Static INT8 | ✅ Required | Medium | ⭐⭐⭐⭐ | Image classification, detection, most CNNs |
| Dynamic quantization | ❌ Not required | Low–Medium | ⭐⭐⭐ | LSTM, some Transformers |
| FP16 | ❌ Not required | Very low | ⭐⭐ | Accuracy-critical models, no calibration data available |

---

## 2. Tuning Workflow Overview

```
Prepare model and calibration data
              │
              ▼
   [Step 1] Check input preprocessing
              │ Preprocessing matches inference?
              ▼
   [Step 2] Is the calibration dataset large enough?
              │
              ▼
   [Step 3] Adjust precision_level / finetune_level
              │
              ▼
   [Step 4] Enable analysis_enable, read Graphwise report
              │ High-error layers found?
              ▼
   [Step 5] Use custom_setting to target problem layers
              │
              ▼
         Accuracy acceptable? ──Yes──▶ Done
                   │
                  No
                   ▼
         Try higher precision_level or switch strategy
```

---

## 3. Step 1: Check Input Preprocessing

**Inconsistent input preprocessing is one of the most common causes of quantization accuracy loss.** The preprocessing applied to calibration data must exactly match what the model expects at inference time. A mismatch causes the calibrated quantization parameters to misrepresent the actual activation distribution, leading to significant accuracy degradation.

### Checklist

| Item | Description |
|---|---|
| **Pixel value range** | The range of values in calibration data (e.g., `[0, 255]` vs. `[0.0, 1.0]`) must match what the model was trained with |
| **Normalization parameters** | `mean_value` and `std_value` must exactly match the training normalization |
| **Color channel order** | `color_format` must match training (OpenCV reads images as BGR by default; PyTorch typically uses RGB) |
| **Resize / crop strategy** | Resize interpolation method and crop type (center crop vs. resize-only) must match training |
| **Data type** | Usually `float32`; integer inputs (e.g., NLP token IDs as `int64`) do not require normalization |

### Built-in Preprocessing Presets

| `preprocess_file` value | Description |
|---|---|
| `"PT_IMAGENET"` | PyTorch-style ImageNet preprocessing: resize(256) → center-crop(224) → normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) |
| `"IMAGENET"` | Standard ImageNet preprocessing (BGR channels, suitable for Caffe-style models) |
| `"path/to/script.py:function_name"` | User-defined preprocessing function (see [Custom Preprocessing](configuration.md#custom-preprocessing)) |

> **Tip:** For PyTorch models using `torchvision.transforms`, `"PT_IMAGENET"` is usually the right choice. For models from other frameworks, write a custom preprocessing function and double-check all parameters.

### Common Mistakes

```json
// ❌ Wrong: model trained with RGB, but calibration uses BGR (default)
"color_format": "bgr"

// ✅ Correct: matches training
"color_format": "rgb"
```

```json
// ❌ Wrong: mean is in [0,1] range but images are in [0,255]
"mean_value": [0.485, 0.456, 0.406],
"std_value": [0.229, 0.224, 0.225]

// ✅ Correct: mean matches the actual pixel value range [0,255]
"mean_value": [123.675, 116.28, 103.53],
"std_value": [58.395, 57.12, 57.375]
```

---

## 4. Step 2: Calibration Dataset Size

The number of calibration samples directly affects the quality of activation range statistics and therefore quantization accuracy.

### Recommended Counts

| Scenario | Recommended samples | `calibration_step` reference (batch_size=1) |
|---|:---:|:---:|
| Quick validation | 50–100 | 50–100 |
| General (CNN, classification) | 100–500 | 100–500 |
| Complex models (Transformer, detection) | 500–1000 | 500–1000 |
| High-accuracy requirements | ≥ 1000 | ≥ 1000 |

> **Note:** `calibration_step` counts dataloader iterations, so effective sample count ≈ `calibration_step × batch_size`. The default is `500`.

### Calibration Data Quality Requirements

- **Diversity:** Calibration data should cover the typical input distribution the model will encounter at inference, not just a single category or scene.
- **Representativeness:** Sample randomly from a validation or test set. Avoid using duplicate samples from the training set.
- **Realism:** Use real data that resembles the actual deployment scenario rather than synthetic images.

### Symptoms of Insufficient Calibration Data

- Accuracy varies noticeably across runs (due to random sampling of calibration data)
- Graphwise report shows extremely uneven `F.Hist` distributions (values concentrated in only a few bins)

---

## 5. Step 3: Adjust precision_level and finetune_level

Once preprocessing is verified and calibration data is adequate, systematically improve accuracy by adjusting these two parameters.

### `precision_level`

| Level | Quantization Strategy | Typical Use Case |
|:---:|---|---|
| `0` | Full INT8 (default) | Most CNNs (ResNet, MobileNet, EfficientNet, etc.) |
| `1` | Partial INT8 — a few sensitive layers kept at higher precision | General Transformer models, models with Attention |
| `2` | Partial INT8 — more layers kept at higher precision | Accuracy-sensitive models, complex Transformers |
| `3` | Dynamic quantization | Models with highly variable activation distributions, no calibration data available |
| `4` | FP16 conversion | Extremely accuracy-sensitive models, or when calibration data is unavailable |

**Tuning sequence:**
1. Start with `precision_level: 0`;
2. If accuracy is insufficient, try `precision_level: 1`;
3. Still insufficient: try `precision_level: 2`;
4. When INT8 cannot meet requirements: try `precision_level: 3` (dynamic) or `4` (FP16).

### `finetune_level`

| Level | Behavior | Runtime | Use Case |
|:---:|---|:---:|---|
| `0` | No quantization parameter adjustment | Fastest | Quick validation, relaxed accuracy requirements |
| `1` | Lightweight static calibration (default) | Short | Default for most scenarios |
| `2` | Block-wise calibration | Medium | Accuracy-sensitive models, Transformers |
| `3` | More aggressive block-wise calibration | Long | Highest quality, maximum accuracy |

**Tuning advice:**
- General models: use default `finetune_level: 1`;
- Transformer / NLP models: recommend `finetune_level: 2`;
- Highest accuracy requirement: try `finetune_level: 3` (note significantly longer runtime).

### Recommended Combinations

| Model Type | Recommended Settings |
|---|---|
| CNN image classification (ResNet, MobileNet, etc.) | `precision_level: 0`, `finetune_level: 1` |
| Object detection (YOLO, SSD, etc.) | `precision_level: 1`, `finetune_level: 2` |
| Transformer / BERT / ViT | `precision_level: 1` or `2`, `finetune_level: 2` |
| LSTM / RNN | `precision_level: 3` (dynamic quantization) |
| Extreme accuracy sensitivity | `precision_level: 4` (FP16) |

> **YOLO note:** For Ultralytics-style YOLO exports, start from `precision_level: 1` and `finetune_level: 2`. XSlim now first tries to fuse supported decode branches into `spacemit_functions.YoloDecode`; if the exported graph still keeps a concat-heavy post-processing path or the fusion does not trigger, continue with [Method 6](#method-6-split-yolo-post-processing-with-truncate_var_names) as the fallback.

---

## 6. Step 4: Read the Graphwise Analysis Report

After quantization, XSlim automatically runs a Graphwise Analysis (controlled by `analysis_enable: true`) and writes a report to the working directory as `<output_prefix>_report.md`.

### Report Structure

The report is a Markdown table **sorted by quantization error from highest to lowest**. Each row corresponds to a single tensor (input or output) of one operator:

| Column | Meaning | Healthy Reference |
|---|---|:---:|
| `Op` | Operator name and type in the format `name[type]` | — |
| `Var` | Tensor name (`[Constant]` suffix means it is a weight parameter) | — |
| `SNR` | Signal-to-noise ratio (quantization noise / signal; lower is better). **Red when > 0.1** | `< 0.1` |
| `MSE` | Mean squared error (lower is better) | As small as possible |
| `Cosine` | Cosine similarity between quantized and float values (higher is better). **Red when < 0.99** | `> 0.99` |
| `Q.MinMax` | Min and max values of the quantized tensor | — |
| `F.MinMax` | Min and max values of the float (original) tensor | — |
| `F.Hist` | Float value distribution histogram (32 bins, comma-separated counts) | — |

### Key Metric Interpretation

#### SNR (Signal-to-Noise Ratio)

SNR = energy of quantization error / energy of original signal. **Higher SNR means larger quantization error.**

- `SNR < 0.01`: Negligible error — no action needed;
- `0.01 ≤ SNR < 0.1`: Acceptable error range;
- `SNR ≥ 0.1` (highlighted red): High error — this operator is a priority tuning target.

#### Cosine Similarity

Measures directional alignment between quantized and float values.

- `Cosine > 0.999`: Excellent alignment — quantization quality is good;
- `0.99 ≤ Cosine ≤ 0.999`: Slight deviation;
- `Cosine < 0.99` (highlighted red): Significant deviation — this operator requires attention.

#### F.MinMax vs. Q.MinMax

- A large gap (e.g., float range `[-100, 100]` but quantized range `[-5, 5]`) indicates **range clipping**, which causes information loss and accuracy degradation;
- Try adjusting `calibration_type` (e.g., switch to `minmax`) or increasing `max_percentile` (e.g., from `0.9999` to `0.99999`).

#### F.Hist (Value Distribution Histogram)

- Heavily skewed histogram (most values in just a few bins) indicates outliers in activation values — try `percentile` calibration with a lower `max_percentile`;
- Very sparse histogram (many bins are zero) may indicate insufficient calibration data — increase `calibration_step`.

### Example Report Interpretation

```markdown
| Op | Var | SNR | MSE | Cosine | Q.MinMax | F.MinMax | F.Hist |
|---|---|---|---|---|---|---|---|
| /model/layer4/conv[Conv] | /layer4/conv/output | <font color="red">0.1523</font> | 0.0312 | <font color="red">0.9743</font> | -3.21, 3.18 | -15.32, 12.87 | 0,0,2,8,45,... |
| /model/layer1/conv[Conv] | /layer1/conv/output | 0.0045 | 0.0003 | 0.9998 | -1.02, 1.05 | -1.05, 1.08 | 3,12,55,... |
```

Reading this example:
- `layer4/conv` has SNR `0.1523` (red) and Cosine `0.9743` (red) — **this is the primary source of accuracy loss**;
- The float range `[-15.32, 12.87]` is far wider than the quantized range `[-3.21, 3.18]`, indicating severe range clipping;
- `layer1/conv` has healthy metrics — no action needed.

---

## 7. Step 5: Targeted Tuning Based on Analysis Results

Once you have identified high-error operators from the Graphwise report, use the following methods for targeted tuning.

### Method 1: Increase Local Precision (`custom_setting`)

For subgraphs containing operators with abnormal SNR/Cosine, raise the `precision_level` for that region:

```json
"quantization_parameters": {
    "precision_level": 0,
    "custom_setting": [
        {
            "input_names": ["problem_layer_input_tensor"],
            "output_names": ["problem_layer_output_tensor"],
            "precision_level": 2
        }
    ]
}
```

> **Tip:** Use [Netron](https://netron.app) to open the ONNX model and find the input/output tensor names of the problem operator.

### Method 2: Adjust Calibration Type (`calibration_type` / `max_percentile`)

When the report shows a large gap between F.MinMax and Q.MinMax (range clipping):

- If activations have outliers (long-tail F.Hist), use `percentile` and lower `max_percentile`:

```json
"calibration_parameters": {
    "calibration_type": "percentile"
},
"quantization_parameters": {
    "max_percentile": 0.9995
}
```

- If activations are approximately uniform or Gaussian, try `minmax`:

```json
"calibration_parameters": {
    "calibration_type": "minmax"
}
```

You can also apply a different calibration strategy only to the problem subgraph via `custom_setting`:

```json
"quantization_parameters": {
    "custom_setting": [
        {
            "input_names": ["problem_layer_input"],
            "output_names": ["problem_layer_output"],
            "calibration_type": "percentile",
            "max_percentile": 0.9995
        }
    ]
}
```

### Method 3: Exclude Sensitive Operators (`ignore_op_types` / `ignore_op_names`)

When certain operator types (e.g., `Softmax`, `LayerNormalization`) consistently show high error in the report, exclude them from quantization:

```json
"quantization_parameters": {
    "ignore_op_types": ["Softmax", "LayerNormalization"]
}
```

Or exclude specific operators by name:

```json
"quantization_parameters": {
    "ignore_op_names": ["/model/encoder/layer.0/attention/MatMul"]
}
```

### Method 4: Increase finetune_level

When the report shows moderate error across many layers (`0.01 < SNR < 0.1`) without a single dominant problem, increasing `finetune_level` often provides an overall accuracy improvement:

```json
"quantization_parameters": {
    "finetune_level": 2
}
```

### Method 5: Prefer Automatic `YoloDecode` Fusion First

For supported YOLO exports, XSlim can replace the decode-heavy post-processing subgraph with a single `spacemit_functions.YoloDecode` node backed by an embedded ONNX `FunctionProto`. This is now the preferred path because it keeps post-processing inside one model graph while avoiding the widest bbox / class concat pattern that often hurts detection accuracy after quantization.

Recommended starting point:

```json
"quantization_parameters": {
    "precision_level": 1,
    "finetune_level": 2
}
```

How to confirm that the fusion triggered:

1. Open the optimized or quantized model in Netron.
2. Check whether the large decode subgraph has been replaced by `spacemit_functions.YoloDecode`.
3. Confirm the exported model carries the `spacemit_functions` import and its matching ONNX `FunctionProto`.
4. If the post-processing path is still expanded into the original concat-heavy graph, continue with Method 6.

This fusion targets common YOLO decode layouts, including direct decode branches and exports that split bbox and classification tensors before recombining them. If your exporter inserts extra plugins, custom reshape orders, or a different decode flow, XSlim may not match the pattern and truncation remains the safer fallback.

### Method 6: Split YOLO Post-Processing with `truncate_var_names`

When automatic `spacemit_functions.YoloDecode` fusion does not trigger, YOLO models often need one extra fallback beyond the general workflow. In many exported detection heads, the bbox branch and confidence / classification branch are merged by `Concat` during post-processing. These tensors frequently have very different quantization scales. Forcing them into the same INT8 range can severely damage detection accuracy even when the backbone and neck quantize well.

This pattern is common in ONNX models exported from [Ultralytics](https://github.com/ultralytics/ultralytics). For example, some YOLOv8 exports use `/model.22/...` tensors in the post-processing path. In this case, a practical solution is to truncate the graph before the post-processing concat path so XSlim quantizes the main network while keeping the post-processing part in floating point.

```json
"quantization_parameters": {
    "precision_level": 1,
    "finetune_level": 2,
    "truncate_var_names": [
        "/model.22/Reshape_output_0",
        "/model.22/Reshape_1_output_0",
        "/model.22/Reshape_2_output_0"
    ]
}
```

Recommended workflow for Ultralytics YOLO ONNX models:

1. Export the ONNX model from Ultralytics and open it in Netron.
2. Locate the detection head outputs just before the decode / concat-heavy post-processing section.
3. Add those tensor names to `truncate_var_names` so the graph is split into the prediction network and the post-processing network.
4. Quantize again with `precision_level: 1` and `finetune_level: 2`, then inspect the Graphwise report for any remaining hotspots in the pre-truncated subgraph.
5. If needed, further tune the pre-truncated network with `custom_setting`, but keep the concat-heavy YOLO post-processing path outside the quantized region.

> **Tip:** The exact tensor names differ by YOLO version and export options. The `"/model.22/..."` example is a useful Ultralytics starting point, but always confirm the real names in your own ONNX graph. If the exported model already contains a fused `spacemit_functions.YoloDecode` node, you usually do not need `truncate_var_names`.

### Combined Tuning Example

The following configuration combines multiple methods for a CNN model with high accuracy requirements:

```json
{
    "model_parameters": {
        "onnx_model": "models/my_model.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "calibration_step": 500,
        "calibration_type": "percentile",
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
        "precision_level": 0,
        "finetune_level": 2,
        "max_percentile": 0.9999,
        "analysis_enable": true,
        "ignore_op_types": ["Softmax"],
        "custom_setting": [
            {
                "input_names": ["problem_layer_input"],
                "output_names": ["problem_layer_output"],
                "precision_level": 2,
                "calibration_type": "minmax"
            }
        ]
    }
}
```

---

## 8. Quick Reference

### Accuracy Issue Lookup

| Symptom | Likely Cause | Recommended Action |
|---|---|---|
| Large accuracy drop after quantization (>5%) | Preprocessing mismatch | Verify `mean_value`, `std_value`, `color_format` match training exactly |
| Small accuracy drop (1–5%) | Insufficient or non-representative calibration data | Increase `calibration_step`; ensure data diversity |
| Small accuracy drop | `precision_level` too low | Try `precision_level: 1` or `2` |
| Small accuracy drop | Inaccurate calibration range | Try `calibration_type: "percentile"` or `"kl"` |
| YOLO accuracy drops around decode / post-processing | The decode path was not fused, or bbox and confidence branches still share a wide concat range | First confirm `spacemit_functions.YoloDecode` was generated; if not, split the graph with `truncate_var_names` and keep YOLO post-processing outside the quantized region |
| Static INT8 fails before calibration and reports `QuantizeLinear` / `DequantizeLinear` | The input model is already quantized | Use the original floating-point ONNX model; do not run static INT8 on a previously quantized model |
| Graph loading or analysis fails on a specific ONNX operator | The export uses an operator outside the current executor/socket coverage | Re-export or simplify the model if possible; otherwise use `ignore_op_types`, `ignore_op_names`, or `custom_setting` around the affected region |
| Specific layer has very high SNR in report | Abnormal activation range in that layer | Use `custom_setting` for that subgraph with `precision_level: 2` or `minmax` calibration |
| Many layers show Cosine < 0.99 | High global quantization error | Increase `finetune_level` to `2` or `3` |
| INT8 accuracy unacceptably low regardless of tuning | Model is highly sensitive to quantization | Use `precision_level: 3` (dynamic) or `4` (FP16) |

### Parameter Selection Quick Reference

| Goal | Recommended Settings |
|---|---|
| Maximum compression | `precision_level: 0`, `finetune_level: 1` |
| Best INT8 accuracy | `precision_level: 2`, `finetune_level: 3`, `calibration_step: 1000` |
| Transformer INT8 | `precision_level: 1`, `finetune_level: 2`, `calibration_type: "default"` |
| No calibration data | `precision_level: 3` (dynamic) or `precision_level: 4` (FP16) |
| Fastest tuning iteration | `precision_level: 0`, `finetune_level: 0`, `calibration_step: 100` |

### 2.1.0 Operator Compatibility Notes

- Static INT8 now stops early when the input model already contains `QuantizeLinear` or `DequantizeLinear`; this prevents accidental re-quantization.
- Graphwise Analysis and calibration support more modern ONNX exports, including opset-24 `Pad`, scalar tensors in reduce operators, axes supplied as reduce inputs, `GreaterOrEqual`, `LessOrEqual`, `Xor`, and common activation/unary operators such as `Celu`, `Hardmax`, `Mish`, `Softsign`, `ThresholdedRelu`, `IsInf`, and `IsNaN`.
- If an unsupported operator remains, first try exporting with a more standard ONNX graph or simplifying the model; then use targeted exclusion or subgraph precision overrides only when the unsupported region is not critical to quantization.

---

## Reference Documents

- [Configuration Reference](configuration.md) — Complete description of all JSON configuration fields
- [Examples](examples.md) — Step-by-step examples for common quantization scenarios

## V2 experiments

Prefer labeled task metrics. When comparing real, unlabeled inputs with FP32, disclose that task accuracy remains unverified. Distinguish upstream changes from local errors, then isolate weight, activation and output effects for sensitive groups. Use [Tensor, Operator and Block comparisons](calibration_v2.md) to screen candidates. Measure recovery against a common parent and reserve validation data for final acceptance. See [evaluation](evaluator_v2.md) and [local knowledge](knowledge.md).

## Native Torch QAT comparisons

Compare `frozen` and `lsq` with identical calibration inputs, initial weights, training order, optimizer and independent validation data. Both train network weights. INT8 LSQ scales the step-size gradient by `1/sqrt(N*127)`, with N equal to the activation tensor size or the number of weights in one output channel. Floating-point scales are projected to positive values before use if needed. Both zero points stay fixed. Inspect `calculate_qparams()` and exported scales as the observer retains only calibration statistics. Activation gradients can be small during short runs. Report weight and activation changes separately along with held-out accuracy.

### W4 deployment checks

Verify code ranges and exported types on each selected edge. Test A4 saturation with inputs beyond calibration. Compare fake quantization, converted PT2E and ORT. Near chance accuracy, inspect the stem, depthwise convolutions, activation clipping, zero gradients and tied logits. Short runs of 16 steps do not measure convergence. Report floating point exclusions as separate mixed-precision trials.

## Comparing v3 policies

Use identical float source bytes, opset, task inputs, preprocessing, shapes, batch boundaries and ORT options. For per-tensor dynamic MatMul and Gemm, activation statistics span the whole input tensor on every call. Per-token mode reduces each logical row independently. Rebatching tokens or images can change the result. Weight-only DQ leaves activation computation floating. Check per-mode counts and actual optimized operators before attributing a difference to quantization. Starting with 3.0, v3 can quantize the Gemm classifier directly. Compare the same source graph and check that both methods cover the same projections.

Compare reference calibration against progressive calibration when a static region consumes a quantized prefix. Keep validation samples out of calibration and profile search. Only profile the unchanged deployment artifact. Exposing intermediate accumulator values can disable fusion. A finite output, CPU fallback or an EP partition does not establish kernel precision. Measure P50 and P95 in repeated interleaved trials with fixed threads and warmups.

### Checking INT8 products on x86

On some x86 CPUs without VNNI, a U8 × S8 kernel can saturate intermediate pairs even when the final INT32 result fits. Compare the same input against an independent reference. In ORT 1.31.1, try setting `session.x64quantprecision` to `1` on a separate CPU session and verify loading and outputs again. This rewrite can conflict with shared weight initializers. XSlim leaves the runtime default unchanged. Record the session settings with the result.

### Interpret layer diagnostics

The standalone [ONNX frontend](frontends.md) can use up to 16 calibration batches for an automatic report on a v3 static conversion. For a separate diagnostic run, use `xslim analyze -i model.onnx -q q.onnx --report q.report.json --sample tuning.npy -o layers.md --json`. Inspect the omitted tensors, sample counts and zero-reference cases before comparing MSE, cosine similarity, SNR or range histograms. Recheck any proposed changes on the original task with independent inputs. Record optimization level, providers and CPU fallback for each candidate.

Per-tensor DynamicQuantizeLinear assumes the signed activation span fits FP32. If finite inputs near both limits produce nonfinite results, try `activation.safe_range=true` with `granularity=per_tensor`. Compare both accuracy and latency because the extra scaling can change fusion. On x86-64, `xslim validate --x64-quant-precision` explicitly requests ORT's precision setting. Keep a control run without the flag. Verify shared weights and deployment session support before adopting it.

### AutoQuant

[Automatic search](agent_workflow.md#autoquant) screens candidates on tuning inputs. It uses task metric drop from FP32 or worst NMSE with per-output checks. Consider sample resolution when specifying a limit. On 64 images, one changed Top-1 prediction can move the metric by 1.5625 percentage points. Keep inputs and timing settings fixed and reserve the holdout for acceptance. Without task labels, report task accuracy as unverified.

### Check domain propagation

Compare `propagate_domains` on tuning inputs with identical calibration samples, precision rules and EP sessions. Inspect coarse rounding before ReLU6 and requantization on skip connections. Cross-check `domain_propagation.actions` against the graph and record task accuracy, P50, P95 and CPU fallback separately. Reserve independent validation for acceptance.

### Automatic domain comparisons

Use the same calibration and tuning samples across domain combinations. A measured latency winner may have lower task accuracy than another feasible configuration. Inspect `best_accuracy`, `pareto` and the per-trial counts before freezing. Check close latency differences by alternating the two artifacts on identical inputs. Never use holdout scores to revise the ranking.

### When to add tuning samples

AutoQuant checks paired correctness for each finalist against the current best. With `d` samples on which only one of the pair is correct, a lead of at most `1.96 × sqrt(d)` correct predictions triggers another round if possible. A tie with zero disagreements also triggers expansion. This is a cost-control heuristic, not a confidence guarantee, especially with repeated looks or multiple candidates. A winner at the pool limit may still be statistically indistinguishable. Keep the holdout independent. Report the actual number of tuning samples and the resolution of the metric.
