# Configuration Reference

[中文版](configuration_zh.md) | English

Legacy XSlim configuration uses three top-level sections. See the v2 section below for precision policies. All fields are **optional** unless marked otherwise.

## Top-level Structure

```json
{
    "model_parameters": { ... },
    "calibration_parameters": { ... },
    "quantization_parameters": { ... }
}
```

---

## `model_parameters`

Controls input/output paths and model pre-processing.

| Field | Type | Default | Description |
|---|---|---|---|
| `onnx_model` | `string` | — | Path to the input ONNX model file |
| `output_prefix` | `string` | Model filename stem (output appends `.q.onnx`) | Prefix for the output file name |
| `working_dir` | `string` | Directory containing `onnx_model` | Directory for the output model and intermediate files |
| `skip_onnxsim` | `bool` | `false` | Set `true` to skip ONNX model simplification before quantization |
| `opset` | `int` | Legacy config raises lower versions to 24. See v2/v3 below | Convert the default `ai.onnx` opset to a target version during simplify / quantize / export |

### Example

```json
"model_parameters": {
    "onnx_model": "models/resnet18.onnx",
    "output_prefix": "resnet18_int8",
    "working_dir": "./output"
}
```

> `opset` is the JSON equivalent of the CLI `--opset` flag. Use it when your target runtime requires a specific default ai.onnx opset version.

---

## `calibration_parameters`

Controls how calibration data is loaded and how quantization ranges are computed.

| Field | Type | Default | Options | Description |
|---|---|---|---|---|
| `calibration_step` | `int` | `500` | 10–1000 | Maximum number of calibration steps (dataloader iterations/batches); effective sample count ≈ `calibration_step × batch_size` |
| `calibration_batch_size` | `int` | `1` | ≥ `1` | Number of samples loaded per calibration batch; effective sample count ≈ `calibration_step × calibration_batch_size` |
| `calibration_device` | `string` | `cuda` | `cuda`, `cpu` | Inference device for calibration; auto-detected, falls back to `cpu` |
| `calibration_type` | `string` | `default` | `default`, `kl`, `minmax`, `percentile`, `mse` | Observer algorithm for computing activation ranges |
| `input_parameters` | `list` | **required** | — | Per-input settings, one entry per model input (see below) |

### Calibration Type Details

| Value | Description |
|---|---|
| `default` | Chip-recommended algorithm (typically `kl` or `percentile`) |
| `kl` | KL-divergence minimization |
| `minmax` | Uses the observed minimum and maximum values |
| `percentile` | Clips activations at `max_percentile` to suppress outliers |
| `mse` | Minimizes mean squared error between original and quantized activations |

> **Tip:** Start with `default`. If accuracy is insufficient, try `percentile` or `minmax`.

### `input_parameters` (per input)

Each list entry corresponds to one model input **in the same order as the ONNX model's input list**.

| Field | Type | Default | Options | Description |
|---|---|---|---|---|
| `input_name` | `string` | Read from model | — | Input tensor name |
| `input_shape` | `list[int]` | Read from model | — | Input shape; symbolic batch dimension defaults to `1` |
| `dtype` | `string` | `float32`, then read from model during graph loading when available | Any ONNX tensor dtype | Input data type. Non-float inputs such as `int64` are supported for `npy` calibration data; `img` and `raw` loaders interpret data as `float32` |
| `file_type` | `string` | `img` | `img`, `npy`, `raw` | Calibration file format (see below) |
| `color_format` | `string` | `bgr` | `rgb`, `bgr` | Color channel order for image inputs |
| `mean_value` | `list[float]` | `null` | — | Per-channel mean subtracted during normalization |
| `std_value` | `list[float]` | `null` | — | Per-channel standard deviation used to divide during normalization |
| `preprocess_file` | `string` | `null` | `PT_IMAGENET`, `IMAGENET`, or a custom path | Preprocessing function (see [Custom Preprocessing](#custom-preprocessing)) |
| `data_list_path` | `string` | **required** | — | Path to a text file listing calibration data files, one path per line |

#### `file_type` Details

| Value | Description |
|---|---|
| `img` | Standard image file (JPEG, PNG, BMP, etc.) read with OpenCV |
| `npy` | NumPy `.npy` file containing a single array |
| `raw` | Raw binary file; must contain `float32` data matching `input_shape` |

### Calibration Data List File

`data_list_path` points to a plain-text file with **one file path per line**. Paths may be absolute or relative to the directory containing the list file.

```text
data/calib/ILSVRC2012_val_00002138.JPEG
data/calib/ILSVRC2012_val_00000994.JPEG
data/calib/ILSVRC2012_val_00014467.JPEG
```

For multi-input models, each `input_parameters` entry has its own list file. Files at the same line number across all lists form one calibration batch — the lists must therefore have equal length and consistent ordering.

### Custom Preprocessing

Set `preprocess_file` to one of:

- `"PT_IMAGENET"` – Built-in PyTorch-style ImageNet preprocessing (resize → center-crop → normalize)
- `"IMAGENET"` – Built-in standard ImageNet preprocessing
- `"path/to/script.py:function_name"` – A function in a user-provided Python file

Custom preprocessing functions must have the following signature:

```python
from typing import Sequence
import torch

def preprocess_impl(path_list: Sequence[str], input_parametr: dict) -> torch.Tensor:
    """
    Args:
        path_list: List of file paths for one calibration batch.
        input_parametr: The corresponding entry from calibration_parameters.input_parameters.

    Returns:
        A batched torch.Tensor of shape [batch, C, H, W].
    """
    ...
```

Full example:

```python
from typing import Sequence
import torch
import cv2
import numpy as np

def preprocess_impl(path_list: Sequence[str], input_parametr: dict) -> torch.Tensor:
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

For multi-input models where preprocessing is similar across inputs, the same function can be reused for each entry.

---

## `quantization_parameters`

Controls the quantization strategy and precision. All fields in this section are optional.

| Field | Type | Default | Options | Description |
|---|---|---|---|---|
| `precision_level` | `int` | `0` | `0`–`4` | Global precision level (see below) |
| `finetune_level` | `int` | `1` | `0`–`3` | Aggressiveness of calibration parameter tuning (see below) |
| `analysis_enable` | `bool` | `true` | — | Run post-quantization accuracy analysis |
| `max_percentile` | `float` | `0.9999` | ≥ `0.99` | Percentile clipping threshold (applies when `calibration_type` is `percentile`) |
| `custom_setting` | `list` | `null` | — | Per-subgraph precision overrides (see below) |
| `truncate_var_names` | `list[string]` | `[]` | — | Tensor names used to split the graph into two parts (see below) |
| `ignore_op_types` | `list[string]` | `[]` | — | ONNX operator types to exclude from quantization |
| `ignore_op_names` | `list[string]` | `[]` | — | Specific operator names to exclude from quantization |

### Precision Levels

| Level | Description |
|---|---|
| `0` | Full INT8 quantization (default). Maximum compression; quantization tuning stays within INT8 |
| `1` | Partial INT8 – some sensitive operators are kept at higher precision. Suitable for general Transformer models |
| `2` | Partial INT8 with the most operators kept at higher precision. Best for accuracy-sensitive models |
| `3` | Dynamic quantization – weights are statically quantized; activations are quantized at runtime |
| `4` | FP16 conversion – all floating-point ops are cast to FP16 (no calibration data required) |

### Fine-tune Levels

| Level | Description |
|---|---|
| `0` | No calibration parameter adjustment |
| `1` | May apply lightweight static calibration parameter tuning |
| `2` | Block-wise calibration parameter tuning based on quantization loss |
| `3` | More aggressive block-wise tuning; higher quality but slower |

### `custom_setting`

A list of per-subgraph overrides. Each entry selects a contiguous subgraph by its boundary tensors and applies local quantization settings. All tensors between the boundary input operators and the boundary output operators (inclusive) are covered by the override.

| Field | Type | Description |
|---|---|---|
| `input_names` | `list[string]` | Input tensor names that mark the entry edge of the subgraph (constants may be omitted) |
| `output_names` | `list[string]` | Output tensor names that mark the exit edge of the subgraph |
| `precision_level` | `int` | Precision level to apply to this subgraph |
| `calibration_type` | `string` | Calibration algorithm for this subgraph (same values as the global `calibration_type`) |
| `max_percentile` | `float` | Percentile threshold for this subgraph (same semantics as the global `max_percentile`) |

```json
"custom_setting": [
    {
        "input_names": ["input"],
        "output_names": ["input.12"],
        "precision_level": 2,
        "calibration_type": "default"
    }
]
```

### `truncate_var_names`

Specifies a list of tensor names at which the computation graph is **split into exactly two parts**. The split tensors become output tensors of the first subgraph and input tensors of the second. The tool validates the binary split and raises an error if the result is invalid.

> **YOLO note:** XSlim first tries to fuse supported decode-heavy YOLO post-processing into `spacemit_functions.YoloDecode`. Use `truncate_var_names` as a fallback when the export pattern does not match the fusion pass or when you intentionally want to keep post-processing outside the quantized region.

```json
"truncate_var_names": ["/Concat_5_output_0", "/Transpose_6_output_0"]
```

### `ignore_op_types` and `ignore_op_names`

Operators matching any entry in `ignore_op_types` (by ONNX op type) or `ignore_op_names` (by node name) are excluded from quantization and kept at their original precision.

```json
"ignore_op_types": ["LayerNormalization", "Softmax"],
"ignore_op_names": ["/model/encoder/layer.0/attention/MatMul"]
```

---

## ONNX Function Preservation

XSlim preserves existing ONNX `FunctionProto` definitions from the input model and automatically emits the required `spacemit_functions` import when fused nodes such as `YoloDecode` or `BatchMatMul` are present. No extra configuration is required.

---

## Static Quantization Input Requirements

Static INT8 quantization expects a floating-point ONNX input model. Models that already contain `QuantizeLinear` or `DequantizeLinear` are considered already quantized, so XSlim rejects them with a `ValueError` instead of quantizing the graph a second time.

Use the original floating-point model as the input for static INT8. If you only need model simplification, dynamic quantization, or FP16 conversion, invoke the corresponding CLI mode explicitly.

---

## Operator Coverage Notes

XSlim 2.1.0 expands the internal ONNX executor and quantization socket metadata used by analysis and calibration. The updated coverage includes:

- opset-24 `Pad` with the optional `axes` input;
- comparison and logical operators such as `GreaterOrEqual`, `LessOrEqual`, and `Xor`;
- activation and unary operators such as `Celu`, `Hardmax`, `Mish`, `Softsign`, `ThresholdedRelu`, trigonometric, inverse-trigonometric, hyperbolic, `Round`, `Sign`, `IsInf`, and `IsNaN`;
- additional reduce kernels such as `ReduceL1`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceMin`, `ReduceProd`, and `ReduceSumSquare`, including scalar tensors and axes supplied as inputs.

When a model contains an unsupported ONNX operator, XSlim still reports it during graph loading, simplification, analysis, or quantization so you can decide whether to simplify/export the model differently or exclude the affected subgraph.

---

## Complete Configuration Example

```json
{
    "model_parameters": {
        "onnx_model": "models/my_model.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "calibration_batch_size": 1,
        "calibration_step": 200,
        "calibration_device": "cuda",
        "calibration_type": "default",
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
        "precision_level": 1,
        "finetune_level": 2,
        "analysis_enable": true,
        "ignore_op_types": ["Softmax"],
        "custom_setting": [
            {
                "input_names": ["input"],
                "output_names": ["stem_output"],
                "precision_level": 0
            }
        ]
    }
}
```

## Version 2 compatibility

Set `schema_version: 2` and `precision_policy`. The [JSON Schema](../src/xslim/precision-policy.schema.json) covers the policy object. Other top-level fields are `model_parameters`, `calibration_parameters` and `quantization_parameters`. Keep legacy `precision_level`, `custom_setting`, `truncate_var_names` and ignore lists in legacy configurations. Legacy local level 3 preserves eligible computations in floating point. Check its effective behavior before migrating.

| Field | Contract |
|---|---|
| `model_parameters` | `onnx_model`, `working_dir`, `output_prefix` and optional `opset`. Relative paths resolve from the config file. V2 binds source nodes before rewriting the graph |
| `precision_policy.int8_mode` | `static` and `dynamic` each allow FP16 and FP32 alongside one INT8 mode. `none` is floating point only |
| `default` and `fallback` | The default is required. Ordered fallback applies only to default decisions. An unsupported explicit request fails |
| `profiles` | Named `mode: int8` settings. Static regions support weight, activation and bias controls on eligible operators. Dynamic MatMul needs an immutable 2D right operand and symmetric signed weights, per column by default or per tensor |
| `rules` | Each rule has a unique `id`, `match` and `use`. Use `int8`, `fp16`, `fp32` or a named profile. Intersect all `allowed` sets. `locked: true` protects the strategy and explicit settings |
| `calibration_parameters` | Static route only. Set `source` to `reference` (default) or `progressive`. Actual static regions need readable, nonempty sample lists. V2 also accepts `file_type: "npz"` for preprocessed, named inputs sharing one list. See [static regions](static_region.md) |
| `quantization_parameters` | Static `finetune_level` is 0–3. V2 records `analysis_enable: true` as pending. Supply real inputs to `analyze` separately |

Exact `node_id` or unique `name` beats a `subgraph`, then `name_glob` or constant/attribute selectors, then `op_type` or `op_types`. A subgraph selects nodes along directed paths between named `from` and `to` lists. Glob matching is case-sensitive. Conditions in a match are conjunctive. `constant_inputs` uses zero-based positions of immutable initializers. Unknown fields, empty hits, incompatible equal-priority rules, lock conflicts and structural-only selections fail. Structural nodes inside wider matches appear in the exclusion list. Reinspect after changing the source.

Use `xslim capabilities --json` for operator coverage. V2 requires a floating source below 2 GB serialized that fits in memory. Both INT8 routes require opset 13 or later. Opset conversion must preserve identities. Dynamic U8×S8 MatMul limits K to 66311 for worst-case INT32 accumulation. Nested captures, private domains, two-activation MatMul dynamic quantization and unknown types have restricted coverage. Legacy large model paths remain available.

See [workspaces and replay](agent_workflow.md) and [calibration and attribution](calibration_v2.md).

Inspection reports `conv_weight_elements` for eligible constants. Plan `coverage` includes `int8_nodes`, `int8_conv_weight_elements`, `conv_weight_elements` and `conv_weight_fraction`. The fraction is null for a zero denominator. An INT8 route with no eligible targets reports `no_int8_target` and must be described as floating fallback. See [convolution recipes](knowledge.md). Literal Constant inputs added by opset conversion, such as Split sizes, can become initializers if source identities, domains, order and outputs remain intact. Exactly representable private float scalars consumed only in FP16 can be stored as FP16. Public and mixed-consumer literals retain their source type.

Conversion rejects opset changes that alter FunctionProto definitions before writing. It restores annotations on graphs, nodes, initializers and ports with verified identity.

## Native Torch capabilities

`xslim torch capabilities --json` checks whether the current Python environment can load the default TorchAO frontend and construct both quantizers. Read `result.available`, `versions`, `workflows` and `operators`. If required TorchAO dependencies are missing or incompatible the query succeeds with `available: false`, `reason` and `install`. It does not establish model export, target execution or acceleration. The TorchAO probe is separate from `xslim capabilities`. Use the [Python API](examples.md#torchao) for Torch models independently of ONNX JSON policies.

### Torch QAT parameters

Use these pairs with `xslim.torch.pt2e.XSlimQuantizer(is_qat=True, ...)`. The capability query lists the pairs in `result.qat_qparams`. Plain PTQ rejects both options.

| qparam_init | qparam_update | Behavior |
|---|---|---|
| ema | ema | Original default when both are omitted. Use moving averages with fake quantization. |
| ptq | frozen | Default for ptq initialization. Freeze both weight and activation scales and zero points. |
| ptq | lsq | Train both weight and activation scales with fixed zero points. |

Use `xslim.torch.prepare` and `quantizer.initialize_qat` after calibration. Freeze BN statistics first. This requires an XSlim static observer graph. Converted ONNX inputs, repeated initialization and uncalibrated observers are unsupported. See the [training sequence](examples.md#torchao).

### Torch low-bit configurations

Select W4A8 with `XSlimQuantizer(weight_bits=4, activation_bits=8)` or W4A4 with both set to 4. Both default to 8. Only these three combinations are valid. Use `is_qat=False` for W4 PTQ. W4 QAT requires `is_qat=True, qparam_init="ptq"` and either `frozen` or `lsq`. EMA is unavailable for W4. Check `result.precisions` from `xslim torch capabilities --json` for the strategies per precision. ONNX JSON routes are unchanged.

Weights use symmetric quantization per output channel. Activation inputs use per-tensor affine quantization. INT4 uses [-8, 7] and 16 destination bins for activation histogram calibration. INT8 uses [-128, 127]. LSQ divides the step gradient by sqrt(N × qmax), where qmax is 7 for INT4 and 127 for INT8. W4 keeps compute outputs floating point until the next quantized input edge to avoid extra rounding before bounded activations. Module exclusions still apply.

<a id="v3"></a>
## Migrating to precision policy 3

Use the [ONNX frontend and migration tools](frontends.md) to read old configurations or create v3 files. Direct v2 reads preserve the existing plan format. The `--dynq` and `--fp16` aliases still select whole-model backends. Keep a 2.x environment for exact historical comparisons.

Use `schema_version: 3` with a [precision policy](../src/xslim/precision-policy-v3.schema.json). The top-level fields and file-relative paths follow v2. Remove `int8_mode` and replace bare `int8` with a named profile. The built-ins are `fp32`, `fp16` and `preserve`. The last retains the source operation and port types. An FP32 lock does not undo upstream rounding.

| Profile mode | Eligible operations | Parameters |
|---|---|---|
| `dynamic_int8` | MatMul or Gemm with a constant FP32 matrix B and logical K ≤ 66311 | Dynamic UINT8 activations per tensor or per token, symmetric INT8 weights |
| `weight_only_int8` | Conv, Gemm, MatMul with a matrix weight, ungrouped ConvTranspose | INT8 initializers and standard DQ, floating computation |
| `static_int8` | PPQ regions, integer-domain propagation and activation QDQ around floating operators | Activation, weight, bias and calibration settings checked per operator |

Dynamic profiles accept `activation.granularity` with `per_tensor` (default) or `per_token`. They do not accept static activation calibration fields or bias quantization. Weight-only profiles accept only `weight` options. Default `dtype` is `int8`, `symmetric` is true and `granularity` is `per_channel` along the stored output-channel axis. Use `per_tensor` for a scalar scale. Overridable weights cannot be frozen. Static profiles retain PPQ defaults when fields are omitted.

Rules match the original graph. IDs and unique names outrank subgraphs, which outrank structural filters and then operator types. All matching `allowed` lists intersect by profile name. Locked rules participate at every priority. Conflicts, unmatched rules and unsupported explicit choices fail. Only the default follows `fallback` in order. Calibration is consumed only for selected static regions. `reference` uses the floating baseline. `progressive` observes actual converted predecessors and side paths.

Use standard floating models by default. Existing private domains and functions can be explicitly preserved. Dynamic and weight-only INT8 can stream large external weights. See [deployment boundaries](frontends.md). New graphs built with `xslim.make_onnx_model` default to 26. Existing v3 models keep their source opset, raised to at least 13 for INT8. `model_parameters.opset` is exact. The ORT 1.31.1 target ceiling is 26 and the IR ceiling is 13. Preview opsets require explicit, supported conversion. Omitting the target never silently downgrades. Direct legacy conversion helpers retain their default argument 24. V2 keeps its prior version logic.

### Dynamic profiles in 3.0

An eligible Gemm now follows `dynamic_int8` even when selected by the default. To keep a previously weight-only classifier, explicitly map that Gemm to a `weight_only_int8` profile. Keep v2 for the previous MatMul-only policy. Legacy level 3 still uses its ORT adapter. Start a new v3 workspace after upgrading so that the new coverage and activation granularity are included in the plan and build identities.

Gemm applies `transA` before computing activation ranges and folds `transB` into the constant weight layout. Finite `alpha`, `beta` and the optional broadcast C are applied in FP32. MatMul and Gemm take one range per logical row for `per_token`. On [B, S, K] this produces [B, S, 1] scales. For [M, K] the shape is [M, 1]. Weight granularity is independent. Per-token mode needs opset 14 for empty sequence dimensions. Without an explicit target XSlim raises older inputs to at least 14 when this mode is selected. A lower explicit target fails. Other INT8 profiles retain the previous minimum of 13.

## Installed CLI and deployment validation

`xslim --version` and `xslim.__version__` use the same release identifier. `xslim capabilities --json` includes `result.runtime` (Python, architecture, ONNX, ORT and available providers). Providers shown before registering a plugin do not establish device support. Use `xslim torch capabilities --json` for the native frontend. `available` checks PT2E preparation and `onnx_export_available` also checks the exporter dependency. A successful probe does not guarantee conversion of every model.

Standalone `plan` and `quantize` accept the same optional `--opset N` for v2/v3. It overrides `model_parameters.opset` for this call. Paths in a configuration file remain relative to that file. The versioned conversion rejects an output, plan or report that aliases the source configuration, graph or referenced initializer file.

| `xslim validate` option | Behavior |
|---|---|
| `-i`, `--input` | Required ONNX file. Keep its external data in the declared relative locations. |
| `--sample PATH` | Repeat for preprocessed inputs. NPY accepts one input. NPZ keys must exactly match the runtime inputs. Use nonempty, finite arrays with the expected dtypes and shapes. |
| `--optimization-level` | `disabled`, `basic`, `extended` or `all` (default), using XSlim session settings. |
| `--ep-lib PATH` | Load the SpacemiT default backend. Supply at least one sample. Each distinct input shape must show EP execution. |
| `--cpu-fallback` | `report` (default) records CPU events alongside EP execution. `forbid` requires an EP library and rejects CPU execution. |

The command checks ONNX and opens an ORT session, then executes every supplied case and checks tensor outputs. `model_sha256` covers only the ONNX file. If `external_data` is true, track those weights separately. No sample gives `inference: not_run`. EP profiles use one case per shape. `task_accuracy` and `runtime_precision` remain unverified. The JSON envelope uses exit 2 for invalid arguments, ONNX or samples, 3 for missing EP inputs, and 5 for session, inference or provider failures. Inspect the first error code to locate the failing stage.

## AutoQuant options

`xslim autotune` requires exactly one of `--goal FILE` (new goal 2 workspace) or `--workspace DIR` (existing workspace). The goal must include `performance.warmup`, `iterations` and `repeats`. Use `performance.constraints.max_p50_ms` or `max_p95_ms` to cap latency per shape. See [search and acceptance](agent_workflow.md#autoquant).

| Option | Meaning |
|---|---|
| `-c FILE` | Optional v3 seed. Defaults to the current plan or FP32 with the authorized profiles. The seed itself is always tried. |
| `--profiles LIST` | Comma-separated alternatives. Defaults to the seed's named profiles, FP32 and FP16. Only profiles defined by the seed and authorized by the goal can be applied. |
| `--groups LIST` | Comma-separated group IDs from the plan. Default is all editable groups. |
| `--max-trials N` | Positive cumulative cap, default 12. Workspace budget limits still apply. |
| `--max-model-bytes N` | Optional positive upper bound on the serialized ONNX artifact. |
| `--ep-lib FILE` | Use the specified EP for tuning and timing. Otherwise use CPU diagnostics. |
| `--finalize` | Requires the EP. Freeze the lowest-P50 eligible candidate and run independent acceptance. |
| `-o DIR` | With `--finalize` only. Export a successful delivery to a new directory outside the workspace. |

An automatically generated static seed uses `inputs.calibration`, CPU minmax, batch 1, at most 128 calibration steps and `finetune_level=0`. Use preprocessed NPY or named NPZ for multiple inputs. Supply an explicit policy to customize calibration. Each uncached conversion consumes one full conversion. Each attempted accuracy and timing pair consumes one local or device trial, even if accuracy fails before timing. Reserve one full conversion and one device trial for finalization. `autotune.json` is reserved for the workspace report.

### Static domain propagation

`quantization_parameters.propagate_domains` defaults to `false`. Set `true` for all three rewrites or specify a nonempty array of unique names from `relu`, `relu6` and `residual`, for example `["relu6","residual"]`. Unknown or duplicate names and empty arrays are rejected. Enable it only for extended v3 static INT8 policies. V2 and `operator_set=v2` reject this field. The selection identifies the plan and frozen build. Raw regional calibration may be shared before rewriting. Progressive calibration still checks actual input tensors for reuse. See [static regions](static_region.md).

For AutoQuant, `--search-domains` varies all three decisions. Supply a comma-separated subset to vary only those choices, keeping other seed settings fixed. The equivalent Python keyword is `search_domains=True` or a sequence of names. Omit the option for the existing fixed behavior. Domain search operates on the entire graph and cannot be combined with `--groups`. Locked groups and profile boundaries remain protected. See [search order](agent_workflow.md#domain-search).

### Optional AutoQuant selection settings

| CLI | `xslim.onnx.autotune` | Behavior |
|---|---|---|
| `--latency-tolerance 0.01` | `latency_tolerance=0.01` | Relative P50 margin in [0, 1]. Use 0.01 for 1%. Explicit zero allows only exact latency ties. |
| `--initial-samples 64` | `initial_samples=64` | Positive prefix length up to the number of tuning files. Enables adaptive classification Top-1 and implies a 1% band if omitted. |

Omit both to keep the full-list, minimum-P50 behavior. A margin alone uses the full list and supports all existing metrics. Expansion requires one classification example per NPY or named NPZ file. The list length caps expansion. Size and P95 constraints remain hard limits. See [selection details](agent_workflow.md#adaptive).
