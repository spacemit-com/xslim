# XSlim 文档

中文 | [English](README.md)

[两个量化入口、V3 预设和旧配置迁移](frontends_zh.md)

XSlim 面向 SpacemiT 硬件，支持对浮点 ONNX 模型做训练后量化。你可以通过 Python API、命令行和 JSON 策略直接转换，也可以让 Agent 在精度、时延和预算约束下调优。

## 从这里开始

- [部署前检查](examples_zh.md#validate)验证 ONNX 加载、输入输出和 SpacemiT EP 回退。
- [原生 PyTorch INT8 / INT4 PTQ 和 QAT](examples_zh.md#torchao) 使用默认安装的 TorchAO 接口。
- [安装与快速开始](../README_zh.md)介绍基础转换、版本与兼容性。已有 2.1.x 配置仍可直接使用。
- [3.0 Agent 工作流](agent_workflow_zh.md)从第一次会话讲到数据准备、工作区、板端验收、独立复现和故障排查。

## 按任务查找

| 要做的事 | 参考文档 |
|---|---|
| 在 dsh、Codex 或 Claude Code 中启用技能 | [安装方式与宿主发现](../plugins/README_zh.md) |
| 设置候选精度、锁定规则和回退顺序 | [配置参考](configuration_zh.md) · [使用示例](examples_zh.md) |
| 准备输入、目标文件和精度策略 | [样本准备](../samples/README_zh.md) · [v2 样例](../samples/v2/) |
| 划分静态子图，确定边界输入 | [静态子图与校准数据](static_region_zh.md) |
| 定位误差并筛选校准参数 | [精度调优](accuracy_tuning_zh.md) · [校准与归因](calibration_v2_zh.md) |
| 选择业务或数值验收，检查设备证据 | [评测与目标设备](evaluator_v2_zh.md) |
| 匹配 Recipe、保留反例与评审共享贡献 | [配方与本地经验库](knowledge_zh.md) |

配置参考也涵盖旧版精度等级、解码融合、ONNX Function 保留、算子兼容性和已量化模型的重复量化保护。
