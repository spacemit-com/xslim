# XSlim

中文 | [English](README.md)

[![版本](https://img.shields.io/github/v/tag/spacemit-com/xslim?sort=semver&label=%E7%89%88%E6%9C%AC&color=blue)](https://github.com/spacemit-com/xslim/releases)
[![许可证](https://img.shields.io/badge/许可证-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/)

**XSlim** 是 [SpacemiT](https://www.spacemit.com) 推出的离线（Post-Training）量化工具，集成了已经调整好的适配芯片的量化策略，使用 JSON 配置文件调用统一接口实现 ONNX 模型量化。

---

- [特性](#特性)
- [安装](#安装)
- [快速开始](#快速开始)
- [文档](#文档)
- [示例](#示例)
- [更新日志](#更新日志)
- [参与贡献](#参与贡献)
- [许可证](#许可证)

## 特性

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

## 快速开始

### Python API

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

## 2.2.0 开发版

安装当前源码后执行 `xslim capabilities --json`。新的 Python 入口 `xslim.inspect_model(source)`、`xslim.plan_model(source, config)` 支持结构识别与精度预览，`xslim.quantize_onnx_model` 接受 v2 策略。保留旧入口及原有命令。每个候选选择静态 INT8、动态 INT8 或纯浮点，按组保留 FP16、FP32。精度与设备验收分别记录。

- [从配置到工作区复现](doc/agent_workflow_zh.md)
- [dsh、Codex 与 Claude Code 的项目安装](plugins/README_zh.md)
- [结构配方与离线知识库](doc/knowledge_zh.md)

使用 [COCO 检测目标](samples/v2/goal-coco.json) 时以 `python -m pip install ".[coco]"` 安装评测依赖。见[样本准备](samples/README_zh.md)和[部分卷积静态量化](doc/knowledge_zh.md)。
