# Local calibration and sensitivity

[中文](calibration_v2_zh.md)

Use `xslim search-local --request search.json --json` and `xslim analyze --request analysis.json --json` on local regions. Python callers can use `run_search(request, base_dir=...)` and `run_analysis(request, base_dir=...)` from `xslim.calibration_v2`. Input files are relative to the request directory. Each input map is one complete batch of named, preprocessed NPY arrays. Keep all incoming edges of a residual region, including integer masks. Keep final validation samples out of both fitting and tuning.

## Reproduce two small checks

Run this script in a scratch directory with XSlim installed. Its synthetic MatMul checks ranking and attribution only. It does not measure task accuracy.

```python
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper, save

node = helper.make_node("MatMul", ["x", "w"], ["out"])
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1])
w = numpy_helper.from_array(np.array([[1], [10]], dtype=np.float32), "w")
graph = helper.make_graph([node], "example", [x], [y], [w])
save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), "op.onnx")
np.save("score.npy", np.array([[64, .4]], np.float32))
inputs = [{"x": "score.npy"}]
p1 = {"scale": 1.0, "zero_point": 0}
p2 = {"scale": .5, "zero_point": 0}
search = {"selection": "operator", "model": "op.onnx", "tuning": inputs,
          "domains": ["x"], "parameters": {"x": [p1, p2]}}
analysis = {"mode": "attribution", "reference": "op.onnx", "inputs": inputs,
            "weight": p1, "activation": p1}
Path("search.json").write_text(json.dumps(search))
Path("analysis.json").write_text(json.dumps(analysis))
```

1. Run `xslim search-local --request search.json --json`. Scale 0.5 gives 68.5, closer to 68 than 64. Change `selection` to `tensor` to see scale 1 win by input MSE.
2. Run `xslim analyze --request analysis.json --json`. These integer weights are exactly representable. The input activation rounds 0.4 to zero and accounts for the local loss.

## Search contracts

- Choose `selection` from `tensor` (one saved tensor), `operator` (one FP32 operator) and `block` (local FP32 graph). The last two use ONNX Runtime CPU with graph optimizations off. Specify `domains` using actual activation names. Each replaces all consumers of that tensor with the same simulated Q/DQ. Supply an already isolated ONNX fragment with a Q/DQ-capable opset, unique tensor names and no nested control flow. All graph outputs participate.
- Supply scalar `parameters` as above, or replace them with `"calibration": [{"x":"fit.npy"}], "candidates": [{"method":"minmax"},{"method":"percentile","value":0.9999},{"method":"mse"},{"method":"kl"}]`. Supply `activation` to select per-tensor int8 (default), uint8 or a symmetric range. Solver parameters are shared only within one observation domain. The v2 collector averages percentile order statistics per batch. MSE and KL score a common grid of histogram clipping ranges. The v2 `default` objective combines normalized MSE and KL on this grid. Legacy conversion keeps its old observer.
- Candidate order defines the initial plan and breaks ties. The objective `output_nmse` averages per-output squared residual energy divided by reference energy (floor 1e-12), aggregated over tuning batches. Non-float outputs must match exactly. The `coordinate_descent` search accepts `locked`, `pairwise` (pairs of domain names), `max_rounds`, `max_trials`, `max_time_s` and `tuning_samples` (number of input maps). The first plan counts as a trial. The time budget covers trial evaluation. A trial that finishes after the deadline still participates in selection. No further trial starts. The report records effective parameters, source methods, selected indices and trial scores. Recheck the chosen settings through the conversion and target execution paths.
- `ActivationCollector` and `select_activation` also support bounded tensor scoring during static calibration. The standalone search compares explicitly supplied tuning data. Raw local gains do not establish device speed or task quality.

## Analysis contracts

`graphwise`, `local`, `isolation` and `sensitivity` need `reference`, `candidate` and `inputs` using aligned ONNX names. Optional `outputs` selects named FP32 observations, including intermediates. Graphwise returns cumulative NMSE. For local and isolation, supply `actual_inputs` in matching order before the region's own input quantization. With F for the float region, Q for its candidate, x for clean and z for actual inputs, upstream is F(z) − F(x), local is Q(z) − F(z), total is Q(z) − F(x). Normalize all three by F(x) energy. A negative cross term indicates cancellation. Isolation also measures Q(x) − F(x). Sensitivity requires `restored`, a map of experiment IDs to independently converted ONNX paths. Gains compare each restoration to the same baseline and can be negative.

`attribution` accepts a single Conv, ConvTranspose, Gemm or MatMul with a constant second input. Provide `weight` scale and zero point (same-length vectors also require `axis`), and optional `activation` and `output` parameters. For dynamic U8 input simulation use `"activation": {"dynamic": true}`, which runs ONNX DynamicQuantizeLinear per batch. Omit activation for weight-only experiments. Keep the bias fixed in all four comparisons. The output Q/DQ effect is measured separately. Optional `candidate` enables a replay discrepancy check. Supply a float region whose preprocessing and folded weights already align with the candidate.
