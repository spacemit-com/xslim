# 局部校准与敏感度分析

[English](calibration_v2.md)

对局部子图执行 `xslim search-local --request search.json --json` 或 `xslim analyze --request analysis.json --json`。在 Python 中可从 `xslim.calibration_v2` 导入 `run_search(request, base_dir=...)` 和 `run_analysis(request, base_dir=...)`。数据路径相对请求文件目录解析。每个输入映射是一批已预处理的具名 NPY 数组。残差旁支和整数 Mask 也应提供。最终验证集不能参与校准和调优。

## 两个可以复跑的最小对照

在安装 XSlim 的临时工作目录执行下列脚本。这里构造的 MatMul 用于检验排名和误差归因，不提供业务精度证据。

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

1. 执行 `xslim search-local --request search.json --json`。scale 为 0.5 时输出为 68.5，比 64 更接近参考值 68。将 `selection` 改为 `tensor` 后，输入 MSE 最小的是 scale 为 1 的候选。
2. 执行 `xslim analyze --request analysis.json --json`。这组整数权重能精确表示，局部损失来自输入的 0.4 舍入到零。

## 搜索约定

- `selection` 支持 `tensor`（单个已采集张量）、`operator`（单个 FP32 算子）、`block`（局部 FP32 子图）。后两种使用关闭图优化的 ORT CPU。`domains` 填写实际的激活张量名，同一张量的所有消费者共享这一处 Q/DQ。传入已经分离的、支持 Q/DQ 的 ONNX 子图，要求张量名唯一且无嵌套控制流。所有图输出参与评分。
- 可直接提供示例中的标量 `parameters`，也可替换为 `"calibration": [{"x":"fit.npy"}], "candidates": [{"method":"minmax"},{"method":"percentile","value":0.9999},{"method":"mse"},{"method":"kl"}]`。在 `activation` 中选择逐张量 int8（默认）、uint8 或对称范围。只有同一观测域才能共享统计。v2 按 batch 计算分位点再平均。MSE 与 KL 在直方图上共用候选裁剪范围，v2 的 `default` 组合归一化的 MSE 和 KL 得分。旧版转换仍使用旧 Observer。
- 每个域的第一个候选构成初始方案，同分保留原选择。`output_nmse` 对每个输出跨调优 batch 累计误差平方和，除以参考能量（下限 1e-12），再对各浮点输出等权求均值。非浮点输出逐值精确匹配。`coordinate_descent` 支持 `locked`、`pairwise`（域名对）、`max_rounds`、`max_trials`、`max_time_s` 和 `tuning_samples`（输入映射个数）。基线计一次试验。搜索时间预算覆盖试验评估。若已开始的试验在截止时间后完成，仍参与本轮选优，随后停止搜索。返回有效参数、来源算法、选中序号和各次得分。入选设置仍需实际转换和目标机验证。
- `ActivationCollector` 与 `select_activation` 还支持静态校准中有限采样的 Tensor 评分。独立搜索使用明确提供的调优数据。局部收益不能证明设备性能或任务精度达标。

## 分析约定

`graphwise`、`local`、`isolation` 和 `sensitivity` 需要 `reference`、`candidate` 与 `inputs`，两张 ONNX 图的观测点名称应对齐。可选 `outputs` 指定 FP32 观测点，包括中间张量。Graphwise 报告累计 NMSE。Local 和 Isolation 还需按相同顺序提供本组输入量化前的 `actual_inputs`。记 F 为浮点区域，Q 为候选区域，x 为干净输入，z 为实际输入。上游、局部及总偏差依次为 F(z) − F(x)、Q(z) − F(z)、Q(z) − F(x)。三项均按 F(x) 的能量归一化。交互项为负说明存在抵消。Isolation 另测 Q(x) − F(x)。Sensitivity 需要 `restored` 声明试验 ID 到已独立转换的模型路径的映射。逐项相对相同基线计算恢复收益，允许负值。

`attribution` 接收单个 Conv、ConvTranspose、Gemm 或 MatMul，要求第二个输入为常量。提供 `weight` 的 scale 和 zero_point（等长向量还须指定 `axis`），可选 `activation` 和 `output` 量化参数。使用 `"activation": {"dynamic": true}` 时逐批调用 ONNX DynamicQuantizeLinear 模拟动态 U8 激活。仅权重量化时省略 activation。四组对照保持 Bias 固定，另外单测输出 Q/DQ 的影响。可选的 `candidate` 用于检查模拟回放与候选图的差异。请提供预处理和折叠权重已对齐的浮点区域。
