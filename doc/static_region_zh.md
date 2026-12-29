# v2 精度策略的静态量化子图

[English](static_region.md)

当 `precision_policy.int8_mode` 为 `static` 时，XSlim 只将选中的静态子图交给 PPQ。
其余节点可用 FP16 或 FP32。以残差结构 `A → B → D` 和旁路 `A → D` 为例，若 B 为浮点，
静态的 A 和 D 分属两个子图。校准 D 时同时采集浮点原图中 A 和 B 的输出。

## 输入数据

每个模型输入均须在 `calibration_parameters.input_parameters` 中提供真实的 `data_list_path`。
如果配置顺序与模型输入不同，应显式指定输入名。所有列表的行数与样本顺序必须一致。
列表内的路径以该列表所在目录为基准。NPY 数据类型须与模型一致，可以保留 batch 维，
也可以每个文件保存一个去掉 batch 维的样本。图像和 raw 输入沿用现有预处理设置。
raw 输入的非 batch 维度必须具体可知。

在工作区共用校准清单时，每个输入都设置 `file_type` 为 `npz`、`data_list_path` 为目标文件中
`inputs.calibration` 指向的同一份清单。每个归档应包含全部模型输入，按名称存放预处理后的张量，
保留数据类型与完整维度，省略 `preprocess_file`。

`calibration_step` 限制校准批次数。空列表、非有限值和不完整尾批会报错。存在多个区域时，
XSlim 关闭图优化并使用 CPU ONNX Runtime，每批执行一次参考图的必要前缀，采集所需子图输入。
转换期间，仅将所需边界的原精度数据暂存至临时文件，请预留相应磁盘空间。报告记录实际批次数。

## 支持的量化配置

静态算子不能将同时出现在图输入中的初始化器固化为常量。默认策略不适用时按配置顺序回退，
不支持的显式规则在规划时直接报错。运行时 Bias 保留 FP32，INT32 Bias 必须是不可覆盖的初始化器。

- 静态子图的数据边界为 FP32。支持标准域中具有常量权重的 Conv、ConvTranspose、Gemm、
  MatMul，以及 Add、Sub、Mul、Relu。ConvTranspose 要求各边填充量一致，缺省为零，
  暂不支持显式输出形状和自动填充。
- 权重支持有符号对称 INT8，粒度为逐张量或逐通道。分组 ConvTranspose 仅支持逐张量。
  Bias 默认保持 FP32。显式请求 INT32 时，Bias 须为常量且能用该方式表示。
- 激活支持逐张量有符号或无符号 INT8，无符号仅支持非对称量化。配置内自动校准支持
  `selection: "tensor"`。算子或区块级选型请先用独立调优数据运行 `search-local`，
  再将选中的具体方法写入转换配置。同一共享激活量化域的显式配置冲突会报错。

## 报告与校验

每个区域记录源节点下标、有序输入输出、实际量化参数和适用的逐域选型结果。
`reused_tensor` 标识被复用的上游激活，原有重复的 QuantizeLinear 和 DequantizeLinear 对会被移除。
每个区域独立处理共享的源权重。若区域中间输出还要供外部使用，XSlim 会限制本区域的激活融合和
均衡，保护该可观察端口。

这些检查覆盖导出的 ONNX 图。业务精度与目标机实际执行效果需独立验证。

## 校准来源

`calibration_parameters.source` 默认为 `reference`。在浮点源上一次采集多个区域的边界，适合初筛。设为 `progressive` 后按区域依赖顺序逐段转换，用已经回填的上游和实际 FP16 岛采集下一段的输入。该模式会重复执行所需前缀，成本较高。检查报告的 `calibration_source`，在相同调优数据上比较两种候选的效果。

## V3 扩展

[静态预设](frontends_zh.md) 在原有 PPQ 区域外支持 12 类整数域算子和 17 类激活边界 QDQ 算子。使用 `xslim capabilities --json` 查看列表。整数域共用标量尺度和零点。索引、形状和归一化参数保留原类型。MaxPool 带索引或归一化算子带额外输出时不采用此扩展。新增边界可能改变融合，须重新检查实际执行提供程序和指标。

### 检查 MaxPool 回退

在 x86-64、ORT 1.31.1 和 SpacemiT EP 2.1.0-a5 的 ResNet50 导出图上，扩展静态策略使一个 INT8 MaxPool 回退到 CPU。确认分配后，在 `precision_policy.rules` 加入下列规则保留该池化的浮点计算，实测输入形状通过了 `validate --cpu-fallback forbid`。

```json
{"id":"keep_pool","match":{"op_type":"MaxPool"},"use":"preserve","locked":true}
```

只想调整单个池化时，把 `op_type` 匹配改为唯一的节点名。模型没有匹配节点时省略这条规则。请在实际设备、目标库和输入形状下重新验证。
