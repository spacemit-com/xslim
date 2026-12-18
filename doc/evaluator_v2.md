# Paired evaluation and local ORT timing

[中文](evaluator_v2_zh.md)

`xslim.evaluator.evaluate_pair(source_path, candidate_path, goal, split="tuning", ep_lib=None)` runs the original float reference on the CPU and compares every requested case with the candidate. `measure(candidate_path, goal, ep_lib=None)` times the candidate on tuning inputs. Both return JSON-compatible reports. Pass resolved file paths through the Python API. CLI workspaces resolve paths relative to the goal file.

## Inputs

`inputs.tuning` and `inputs.validation` are UTF-8 lists. Supply one preprocessed case per line, resolved relative to the list. Set `inputs.format` to `npy` for a single tensor or `npz` for an archive keyed by all model input names. Preserve full dimensions, input dtypes and any batch axis. Repeated evaluation paths, empty or nonfinite arrays, output set/order changes and mismatched output shapes or dtypes are rejected. The data fingerprint covers ordered filenames, file contents, format, preprocessing ID and any labels used by the split. Keep the final validation inputs separate from tuning and calibration.

## Accuracy choices

For numeric goals, `nmse_comparable` identifies whether the worst NMSE can support a paired observation. Measured improvements and regressions count even across the acceptance threshold. A failed exact or near-zero check, or a run without any normalized floating-point measurement, prevents automatic learning from that score. Acceptance still checks every output.

```json
{
  "kind": "numeric",
  "reference": "source_fp32_ort_cpu",
  "non_float": "exact",
  "aggregation": "all_cases_all_outputs",
  "outputs": [
    {"name": "scores", "dtype": "float32", "min_cosine": 0.999,
     "max_nmse": 0.001, "zero_atol": 0.00001}
  ]
}
```

Give a separate contract for every floating output. A case passes if each non-negligible reference output meets **both** cosine and normalized squared error limits. Each file is one case. If the largest absolute reference element does not exceed `zero_atol`, require the maximum absolute difference to be within that tolerance instead. A zero candidate cannot pass cosine against a non-negligible reference. Integer, string and boolean outputs require exact equality. Check `passed` and `failed_outputs`, as `worst_nmse` only summarizes ordinary floating comparisons. Numeric evaluation leaves business accuracy unverified.

```json
{
  "kind": "task",
  "evaluator_id": "classification.top1",
  "metric": "top1",
  "unit": "fraction",
  "direction": "maximize",
  "max_drop": 0.005
}
```

The classification evaluator accepts a single floating `[N, classes]` output. Set `inputs.labels` to a UTF-8 JSON file such as `{"a.npy": 2, "b.npy": [1, 3]}` with a zero-based class for each row. Use distinct sample basenames. The example permits an absolute drop of 0.5 percentage points. All thresholds in the examples are illustrative and must be fixed before evaluating variants.

## COCO detection

Install the optional evaluator with `python -m pip install "xslim[coco]"`. The task expects one decoded floating
YOLO output of shape `[1,84,N]` or `[1,N,84]`, with matching layouts and dtypes in the two graphs.
Each prediction contains pixel-space center x/y, width, height and 80 class probabilities in COCO order.
Raw heads, an extra objectness column, post-NMS outputs and ambiguous N=84 are unsupported.

```json
{
  "inputs": {
    "format": "npy",
    "tuning": "data/tuning.txt",
    "validation": "data/validation.txt",
    "labels": "data/letterbox.json",
    "annotations": "data/instances.json",
    "preprocess_id": "letterbox-rgb114-v1"
  },
  "accuracy": {
    "kind": "task",
    "evaluator_id": "detection.coco_bbox",
    "metric": "bbox_mAP_50_95",
    "direction": "maximize",
    "unit": "fraction",
    "max_drop": 0.005,
    "conf": 0.001,
    "nms": 0.65,
    "max_det": 300
  }
}
```

Write one preprocessed float32 `[1,3,H,W]` NPY per case. Resize with preserved aspect ratio and bilinear
interpolation, center the image, pad with 114, convert to RGB and divide by 255. Supply COCO instances
with all 80 category IDs in `inputs.annotations`. In `inputs.labels`, map each unique NPY basename to
its image ID and `[gain, [left, top], [original_height, original_width]]`. For example, the following
case maps a 360 × 640 image into 640 × 640.

```json
{
  "case-7.npy": {"id": 7, "pre": [1.0, [0, 140], [360, 640]]}
}
```

The evaluator checks dimensions, gain, padding, image IDs and the optional `tensor_sha256` digest
of the decoded tensor in C order. The split fingerprint covers the corresponding image records,
annotations, class mapping, labels, postprocessing settings and inputs. A split needs at least one
non-crowd annotation. Duplicate image IDs are rejected.

The three postprocessing defaults are shown above. Keep all classes scoring strictly above `conf` in
[0, 1), limit candidates to 30,000, apply class-aware NMS at `nms` in [0, 1] and retain at most
`max_det` (1–30,000) predictions per image. Undo letterboxing and clip to image bounds. Discard
degenerate boxes and round COCO box coordinates to three decimals and scores to six.
COCOeval computes bbox AP over IoU 0.50–0.95 with its standard evaluation limits.
`baseline`, `candidate` and `drop` use fractions. `baseline_details` and `candidate_details`
also include AP50, AP75 and detection counts. An individual empty prediction is evaluated as such.
An empty reference for the entire split is invalid. A wholly empty candidate scores zero and fails.

## Device evidence

Without `ep_lib`, the candidate runs on CPU. An accuracy pass refers only to that comparison. The timing report always has `device_verified=false` and `passed=false` in CPU mode. An EP run requires the matching local SpacemiT library and an ORT build with plugin support. A fresh process must register one device. Each declared shape needs real input and a separate profiling run with at least one SpacemiT node. `target.cpu_fallback` accepts `report` or `forbid`. Provider evidence does not establish kernel precision or validate a device alias. The runner is local and performs no remote connection.

`performance` supports single-request inference, `objective=min_p50_ms`, nonnegative `warmup`, positive `iterations` and `repeats`, with optional `constraints.max_p50_ms` and `max_p95_ms`. A separate non-profiled session runs each shape. Measured intervals exclude input loading and warmup. Compute P50/P95 per round then take each median, enforce constraints on every bucket, and report the unweighted mean of bucket P50s and the worst bucket P95 in milliseconds. The reported sample count covers cases used in timed iterations. These measurements do not establish task accuracy.


Numerical checks compare one file at a time by default. For batched outputs set `batch_axis` in each output specification, for example 0, to require each slice to pass independently. This prevents high-amplitude rows from masking errors in other rows. Numerical `sample_count` still counts files.

CPU reference, candidate and EP sessions share QDQ options, with WeightBiasQuantization disabled. Compare the returned session_config and runtime identities before reusing any evaluation or timing. The workspace checks COCO image IDs for overlap with the holdout where labels are available.
