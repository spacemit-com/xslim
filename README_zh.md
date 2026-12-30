# XSlim

中文 | [English](README.md)

[![版本](https://img.shields.io/github/v/tag/spacemit-com/xslim?sort=semver&label=%E7%89%88%E6%9C%AC&color=blue)](https://github.com/spacemit-com/xslim/releases)
[![许可证](https://img.shields.io/badge/许可证-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.11-blue.svg)](https://www.python.org/)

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

- [原生 PyTorch](doc/examples_zh.md#torchao) 默认提供 TorchAO 前端，使用独立的 XSlimQuantizer 对 Conv2d 和 Linear 进行 W8A8、W4A8 和 W4A4 的 PTQ 与 QAT。可用 PTQ 结果初始化 QAT，冻结或学习量化步长（LSQ）。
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

v3 的标准 ONNX 动态 INT8 支持常量 B 的 MatMul 和 Gemm。激活可选[逐张量与逐 Token](doc/examples_zh.md#dynamic-token)，无需校准。

3.0 要求 Python ≥3.11、ONNX ≥1.22.0 且 <1.23、ONNX Runtime ≥1.31.1 且 <1.32。仍需 Python 3.9/3.10 的用户请保留原 2.x 环境。新建图用 `xslim.make_onnx_model(graph)` 默认输出 opset 26。已有模型的版本选择和迁移规则见 [v3 配置](doc/configuration_zh.md#v3)。用 [v3 样例](samples/v3/) 可按消费边组合静态 INT8、动态 INT8、仅权重 INT8 和 FP16。

默认安装包含 TorchAO 和 ONNXScript。XSlim 3.0 要求 `torch==2.8.*`、`torchvision==0.23.*`、`torchao==0.13.0` 和 `onnxscript==0.7.2`。若其他项目需要不同的 PyTorch 版本，请使用独立环境。运行 `xslim torch capabilities --json` 检查 PT2E 和 ONNX 导出。原有 `xslim[torchao]` 安装命令仍可使用。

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

### 检查已安装的工具链

```bash
xslim --version
xslim capabilities --json
xslim validate -i model.onnx --sample input.npy --json
```

`validate` 可独立检查原始 ONNX 或转换产物。省略样本时只检查图与会话加载。提供预处理后的 NPY 或 NPZ 可验证实际推理。参见[部署前检查](doc/examples_zh.md#validate)，了解如何定位 SpacemiT EP 回退。

## Agent 模式

使用 XSlim 3.0 时，你可以在 **dsh、Codex 或 Claude Code** 中用自然语言给出精度和性能要求、目标设备与时间预算。Agent 通过共享技能 `xslim-tune` 选择量化方案，根据实测结果调整敏感层。XSlim CLI 负责转换、评测并保存复现所需的文件。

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

- v2 分别评测静态和动态 INT8。[v3 目标](samples/v3/goal.json)可授权在同一图中组合静态、动态和仅权重 INT8。两版都支持混合浮点区域，选中静态区域后需要校准数据。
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

### AutoQuant 自动混合精度搜索

准备[目标文件](samples/v3/autoquant.json)、浮点模型和独立数据集，运行 `xslim autotune --goal autoquant.json --json`。按调优集精度、实测延迟和模型大小比较候选。[查看续跑及设备验收](doc/agent_workflow_zh.md#autoquant)。

静态模型支持 `xslim autotune --search-domains`，可独立比较 ReLU、ReLU6 和残差量化域传播。[运行示例](doc/examples_zh.md)。

在延迟接近时，可启用[性能等价区间与分类自适应扩样](doc/agent_workflow_zh.md#adaptive)。

### Python API

从[两套公开入口与迁移指南](doc/frontends_zh.md)选择流程。已有浮点 ONNX 用 `xslim.onnx`。原生 PyTorch 用 `xslim.torch` 的 `XSlimQuantizer`、`prepare`、`convert` 和 `export_onnx`。

```python
from xslim import onnx as xs

plan = xs.plan("model.onnx", preset="dynamic_int8")
print(plan["coverage"])
xs.quantize("model.onnx", output_path="int8.onnx", preset="dynamic_int8")
xs.validate("int8.onnx", ["input.npy"])
```

```bash
xslim plan -i model.onnx --preset dynamic_token --json
xslim quantize -i model.onnx --preset dynamic_token -o token.onnx --json
xslim migrate -c config.json -o compatible.json
```

### 兼容命令

`xslim.quantize_onnx_model(config, source, output)` 仍可使用。以下无配置命令调用原整图后端，输出覆盖和算子域可能与上方 V3 预设不同。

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
