# XSlim

中文 | [English](README.md)

[![版本](https://img.shields.io/github/v/tag/spacemit-com/xslim?sort=semver&label=%E7%89%88%E6%9C%AC&color=blue)](https://github.com/spacemit-com/xslim/releases)
[![许可证](https://img.shields.io/badge/许可证-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/)

**XSlim** 是 [SpacemiT](https://www.spacemit.com) 推出的离线（Post-Training）量化工具，集成了已经调整好的适配芯片的量化策略，使用 JSON 配置文件调用统一接口实现 ONNX 模型量化。

---

- [特性](#特性)
- [安装](#安装)
- [Agent 模式](#agent-模式)
- [快速开始](#快速开始)
- [文档](#文档)
- [示例](#示例)
- [更新日志](#更新日志)
- [参与贡献](#参与贡献)
- [许可证](#许可证)

## 特性

- [**Agent 模式**](#agent-模式)支持在 dsh、Codex 和 Claude Code 中按精度、时延和预算约束调优，并可独立复现交付模型
- **INT8 / FP16 / 动态量化** — 多种精度级别满足不同部署场景
- **JSON 驱动配置** — 简洁的声明式量化设定
- **Python API 与命令行** — 可作为库调用或通过命令行使用
- **自定义预处理** — 支持自定义预处理函数
- **更完整的 ONNX 算子覆盖** — 支持在包含常见算术、激活、比较、规约、Dropout 以及 opset-24 `Pad` 形态的模型上运行 Graphwise Analysis 与量化
- **自动 YOLO Decode 融合** — 将受支持的 YOLO 解码后处理子图融合为单个 `spacemit_functions.YoloDecode` 节点
- **感知 ONNX Function 的导出链路** — 自动保留内嵌 `FunctionProto` 定义并补齐所需的自定义域导入
- **GridSample 兼容性** — 将 ONNX 的 `linear` 和 `cubic` 模式映射为 PyTorch 执行器所需的模式名
- **保留输出形状** — 对 ONNX 形状推断后仍未确定的维度，恢复其原始维度信息
- **基于 ONNX** — 构建在 ONNX 生态系统之上

## 安装

```bash
python -m pip install xslim
```

或从源码安装：

```bash
git clone https://github.com/spacemit-com/xslim.git
cd xslim
python -m pip install .
```

本地开发建议使用可编辑安装：

```bash
python -m pip install -e .
```

构建元数据统一定义在 `pyproject.toml` 中，导入包位于标准的 `src/` 布局下。如需在本地构建源码包和 wheel：

```bash
python -m pip install --upgrade build
python -m build
```

## Agent 模式

用浏览器打开本地源码中的 [XSlim 与 Agent 模式交互指南](docs/index_zh.html)，可以按项目约束生成提示词，切换静态 INT8、动态 INT8 与浮点路线，对照查看逐算子精度和配置。[完整工作流](doc/agent_workflow_zh.md)涵盖工程准备、数据要求、验收、复现和故障排查。

从 2.2.0 开发版开始，你可以在 **dsh、Codex 或 Claude Code** 中用自然语言给出精度和性能要求、目标设备与时间预算。Agent 通过共享技能 `xslim-tune` 选择量化方案，根据实测结果调整敏感层。XSlim CLI 负责转换、评测并保存复现所需的文件。

### 在模型工程中启用

从包含 `plugins/` 的 XSlim 源码根目录运行以下命令。将 `PROJECT` 改为已有的模型工程目录。

```bash
PROJECT=../my-model
python -m pip install .
xslim capabilities --json
python plugins/install.py --host codex --project "$PROJECT"
```

将 `codex` 替换为 `dsh`、`claude` 或 `all` 可选择其他宿主。安装器只把技能复制到目标工程。请在该工程中重新打开会话，并确认宿主能通过 `PATH` 找到 `xslim`。原生插件安装和技能发现问题见[插件指南](plugins/README_zh.md)。

### 给 Agent 一个量化目标

准备浮点 ONNX、真实样本和部署时的预处理方式。有标签时一并提供标签与评测规则。下面是一个分类任务的示例请求。

> 请用 `xslim-tune` 优化 `model.onnx`。`data/` 中有预处理后的校准集、调优集、独立验证集和分类标签。目标是 K3 上的 SpacemiT EP ORT Default，4 线程。相对 FP32 的 Top-1 下降最多 0.5 个百分点，P95 延迟不超过 25 ms。请在 1 小时内尽量降低 P50 延迟，列出各方案的精度、时延和模型大小，交付达标模型和复现命令。

- Agent 分别评测静态 INT8、动态 INT8 和浮点方案。每个 INT8 方案都可混合 FP16 和 FP32。静态 INT8 需要校准数据。
- 可以参考[分类目标](samples/v2/goal-task.json)、[数值一致性目标](samples/v2/goal-numeric.json)或 [COCO 检测目标](samples/v2/goal-coco.json)准备数据。COCO 评测需安装 `python -m pip install ".[coco]"`，详见[样本准备](samples/README_zh.md)。
- 优先用业务指标验收。缺少业务评测条件时，可在真实输入上比较候选模型与 FP32 的输出，报告会注明“业务精度未验证”。
- 板端验收需在目标机上通过 `--ep-lib` 指定匹配的 EP 库。仅有主机测量结果时，板端性能仍待验证。只有 `delivered` 表示整体验收通过。

### 查看进度与复现

在模型工程中用 `status` 查看工作区 `run` 的进度，用 `compare` 对比候选方案。验收并导出到 `delivery` 后，保留原始 ONNX、清单及其引用的冻结文件，即可用 `replay` 脱离 Agent 重建模型。

```bash
xslim status --workspace run --json
xslim compare --workspace run --json
xslim replay --manifest delivery/manifest.json -i model.onnx -o rebuilt.onnx --json
```

详见[工作区、验收和交付流程](doc/agent_workflow_zh.md)及[结构配方和离线知识库](doc/knowledge_zh.md)。保密项目可在启动宿主前设置 `XSLIM_KNOWLEDGE_MODE=isolated`，关闭跨任务本地知识复用。

## 快速开始

### Python API

使用 `xslim.inspect_model(source)` 查看模型结构，用 `xslim.plan_model(source, config)` 预览精度计划。`xslim.quantize_onnx_model` 同时支持旧配置和 [v2 精度策略](doc/configuration_zh.md)。

```python
import xslim

# 使用 JSON 配置文件
xslim.quantize_onnx_model("config.json")

# 使用字典
config = {
    "model_parameters": {
        "onnx_model": "model.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [{
            "mean_value": [123.675, 116.28, 103.53],
            "std_value": [58.395, 57.12, 57.375],
            "color_format": "rgb",
            "preprocess_file": "PT_IMAGENET",
            "data_list_path": "./calib_img_list.txt"
        }]
    }
}
xslim.quantize_onnx_model(config)

# 也可以直接传入模型路径和输出路径
xslim.quantize_onnx_model("config.json", "input.onnx", "output.onnx")
```

### 命令行

```bash
# 安装后的标准命令入口
xslim --config config.json

# 模块入口仍然可用
python -m xslim --config config.json

# 指定输入和输出模型路径
xslim -c config.json -i input.onnx -o output.onnx

# 动态量化（无需配置文件）
xslim -i input.onnx -o output.onnx --dynq

# FP16 转换（无需配置文件）
xslim -i input.onnx -o output.onnx --fp16

# 将默认 ai.onnx opset 转换到指定版本
xslim -i input.onnx -o output.onnx --opset 20

# 仅模型精简（无需配置文件）
xslim -i input.onnx -o output.onnx
```

在无配置文件的动态量化和 FP16 转换流程中，可用逗号分隔的算子类型或名称排除指定算子：

```bash
xslim -i input.onnx -o output.onnx --dynq --ignore_op_types Softmax,LayerNormalization
xslim -i input.onnx -o output.onnx --fp16 --ignore_op_names /model/head/MatMul
```

静态 INT8 量化要求输入模型仍为浮点模型。若模型中已经包含 `QuantizeLinear` 或 `DequantizeLinear`，XSlim 会明确报错并停止，避免对已量化图再次量化。

对于受支持的 YOLO 导出模型，无需额外开关：XSlim 会在模型精简阶段尝试把 decode 密集的后处理融合成 `spacemit_functions.YoloDecode`，并在导出模型时保留对应的 ONNX `FunctionProto`。

## 文档

- [配置参考](doc/configuration_zh.md) — 所有 JSON 配置选项的完整说明
- [使用示例](doc/examples_zh.md) — INT8、FP16、动态量化、自定义预处理等场景的分步指南
- [精度调优指南](doc/accuracy_tuning_zh.md) — 如何诊断并提升量化后的模型精度

## 示例

请查看 [samples](samples/) 目录，包含 ResNet-18、MobileNet V3、BERT 等模型的可运行示例。YOLO 专项用法请参考示例文档与精度调优指南。

## 更新日志

完整的已发布版本记录请查阅 [Releases](https://github.com/spacemit-com/xslim/releases) 页面。

## 参与贡献

欢迎贡献！请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 了解分支命名、PR 标题、代码风格和验证要求，
然后提交 [Issue](https://github.com/spacemit-com/xslim/issues) 或发起
[Pull Request](https://github.com/spacemit-com/xslim/pulls)。

## 许可证

本项目采用 [Apache License 2.0](LICENSE) 许可证。
