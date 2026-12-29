# XSlim 3.0 量化入口与迁移

[English](frontends.md)

| 起点 | Python 入口 | 适用场景 |
|---|---|---|
| 浮点 ONNX 文件或 ModelProto | `xslim.onnx` | 检查、规划、PTQ、混合精度、部署验证和 Agent 搜索 |
| PyTorch 模型和样例输入 | `xslim.torch` | TorchAO PT2E 原生 PTQ 和 QAT、冻结尺度或 LSQ、导出 ONNX |

Agent 调用同一套 ONNX 规划和转换。TorchAO 导出的量化模型可以直接 `validate`，请从浮点模型开始新一轮规划。原始 ONNX 的 ID 与指纹绑定，改变源模型后需要重新规划。

## 先规划再转换

```python
from xslim import onnx as xs

plan = xs.plan("model.onnx", preset="dynamic_int8")
print(plan["coverage"])
model = xs.quantize("model.onnx", output_path="q.onnx", preset="dynamic_int8")
print(xs.validate("q.onnx", ["input.npy"])["inference"])
```

```bash
xslim inspect -i model.onnx --json
xslim plan -i model.onnx --preset dynamic_token --json
xslim quantize -i model.onnx --preset dynamic_token -o token.onnx --json
xslim validate -i token.onnx --sample input.npy --json
xslim analyze -i model.onnx -q token.onnx --report token.report.json --sample input.npy -o layers.md --json
```

命令行用 `-c policy.json` 或 `--preset` 二选一。Python 可用 `xs.quantize(source, config, output_path)`，参数依次是模型、配置和输出。`config` 接受文件路径或字典。`.plan.json` 记录选中和回退的原因，`.report.json` 记录实际改图结果。整图后端在转换时决定覆盖范围，计划显示 `backend_decides`，报告列出导出图算子。用 `xslim capabilities --json` 查看当前构建支持的算子与模式。

| `precision_policy.preset` | 行为 |
|---|---|
| `static_int8` | 对可用区域做静态 INT8。需要在配置中提供校准数据 |
| `static_balanced` | 默认跳过无常量输入的 Add、Mul、Sub 和 Sigmoid |
| `static_conservative` | 默认只选择 Conv、ConvTranspose、Gemm、MatMul |
| `dynamic_int8`、`dynamic_token` | 常量矩阵 MatMul 和 Gemm 逐 Tensor 或逐 Token 动态量化 |
| `weight_only_int8` | INT8 存储权重，DQ 后以浮点计算 |
| `fp16`、`fp32` | 按类型和端口能力转换，或保留浮点基线 |
| `optimize` | 独立标准图简化，移除内部 Identity 并把张量 Constant 转为初始化器 |

量化预设默认回退 FP32。自定义规则优先，显式指定不支持的算子会失败。`preset` 与 `default` 互斥。`match.tensor_range` 使用张量名选中输入边界到输出边界之间的节点，例如 `{"from":["image"],"to":["features"]}`。具名策略、粒度、数值范围和最小 opset 见[配置](configuration_zh.md#v3)。

静态校准示例见 [static.json](../samples/v3/static.json)。每个输入提供真实列表。多输入可显式设置 `calibration_parameters.broadcast_single=true` 复用只有一条数据的输入。`analysis_enable=true` 在独立转换命中静态区域时用最多 16 个校准批次生成 `.analysis.md` 及 JSON 指标。其他路径可独立调用 `xs.analyze` 或 `xslim analyze`，传入已预处理的 NPY、按输入名保存的 NPZ。CLI 另支持 `--data-list`。逐层分析在 CPU 上分组重放确定性推理，列出未匹配项。评测精度和速度时使用未经插桩的模型，单独保留验证集。

## 迁移已有项目

```bash
xslim migrate -c old.json -o compatible.json
xslim migrate -c old.json --mode upgrade -o expanded.json
xslim migrate --goal goal-v1.json --policy policy-v2.json -o goal-v2.json
xslim plan -c compatible.json -i model.onnx --json
```

- 未指定输出名时，文件输入默认生成 `<stem>.q.onnx`，显式 `output_prefix` 生成 `<prefix>.onnx`。仅提供内存模型时默认为当前目录的 `model.q.onnx`。显式传入输出路径可固定文件名。转换会拒绝覆盖源模型和外置权重。
- `xs.migrate(config)` 返回新配置。旧版未标版本的相对路径按执行目录解析，版本化 JSON 按文件目录解析。迁移会固定为绝对路径，跨机器时请调整。旧调用 `xslim.quantize_onnx_model(config, source, output)` 保留参数顺序。直接读取 v2 仍保留 v2 计划和工作区格式。
- 旧版兼容迁移将全局 0、1、2 映射到整图 `ppq`，保留自定义设置、切图重组和原始派发。3 映射到 `ort`，包括可能产生微软域 QAttention 和 DynamicQuantizeLSTM 的转换。4 对应 `float16`，100 对应 `optimizer`。这些后端接受匹配的整图预设，不能附加局部 V3 规则。`skip_onnxsim=true` 会跳过量化前简化。
- v2 兼容迁移把 `int8` 转成具名 profile，保持 `operator_set=v2` 和 `domain_policy=preserve`。例如原先回退 FP16 的 Gemm 不会自动改成动态 INT8。`--mode upgrade` 启用新的算子覆盖，需重新评估精度和耗时。旧版局部 level 3 升级为保留浮点。截断重组、局部 level 2 请使用兼容后端。层级预设描述选择范围，不能保证和整图 PPQ 数值一致。
- `xs.migrate_goal(goal, policy=...)` 从 goal 1 生成 goal 2，只授予给定 v2 策略对应的 profile，默认禁止混用。省略 policy 时只迁移原路线的默认 profile。请给新 goal 指定未使用的工作目录。原工作区、预算记录、补丁和验收结果不迁移。

## 图、存储与部署边界

- 默认采用标准 ONNX。`model_parameters.domain_policy=preserve` 保留原有私有域和局部函数，嵌套图只允许整图原样通过。训练图、稀疏初始化器和已量化源图不进入区域量化。需要专用融合时单独执行 `xslim optimize -i model.onnx -o fused.onnx --domain-policy spacemit`，再检查图和部署依赖。
- `xslim repack -i q.onnx -o packed.onnx --external-data external` 重排存储。默认 `auto`，小图也可以选 `inline`。对带外置权重且展开达到 2,000,000,000 字节的模型，使用文件路径，保持 opset，仅支持动态 INT8、W8 和浮点直通。返回值为带相对引用的图头，需将图和侧文件一起部署。已有同名数据文件时更换输出名。Agent 工作区、逐层分析和区域静态量化仍需可放入内存的小图。
- `static_ppq` 使用 PPQ，`integer_domain` 允许数据以整数形式通过，`activation_qdq` 在浮点算子的激活边界插入 QDQ。实际融合、运行精度和时延取决于执行提供程序。使用 `--ep-lib libonnxruntime_ep_spacemit.so --cpu-fallback forbid --sample input.npy` 验证完整分配。逐 Token 可能需要 CPU 回退。x86-64 上无 VNNI 的 U8×S8 路径可对照 `--x64-quant-precision` 或 `target.x64_quant_precision=true`，检查报告中的会话设置并复测共享权重。
- 逐 Tensor 默认使用标准 DynamicQuantizeLinear。正负极值跨度超出 FP32 时，可在动态 profile 设置 `"activation":{"granularity":"per_tensor","safe_range":true}`。它将输入减半，恢复比例，减少范围计算溢出，但会增加算子并影响融合。它不能消除全张量共享尺度的精度损失，也不保证乘积或最终输出不会溢出。

## 原生 TorchAO

```python
from xslim.torch import XSlimQuantizer, prepare, convert, export_onnx

q = XSlimQuantizer(is_qat=False)
prepared = prepare(model.eval(), (example,), quantizer=q)
for x in calibration:
    prepared(x)
converted = convert(prepared)
export_onnx(converted, (example,), "torch.onnx")
```

每次实验重新载入模型。`convert` 要求已观测有效数据，导出沿用捕获的动态形状约束。W8A8、W4A8、W4A4、PTQ 初始化 QAT、冻结尺度和 LSQ 示例见 [TorchAO](examples_zh.md#torchao)。
