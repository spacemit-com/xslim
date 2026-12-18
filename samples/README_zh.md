# 量化示例

中文 | [English](README.md)

本目录包含 XSlim 的可运行量化示例。

## 准备工作

下载示例模型和校准数据：

```bash
bash download_data.sh
```

## 使用方法

通过命令行运行量化：

```bash
python -m xslim -c resnet18.json
python -m xslim -c mobilenet_v3_small.json
python -m xslim -c resnet18_custom_preprocess.json
python -m xslim -c bertsquad.json
python -m xslim -c mobilenet_v3_small_fp16.json
python -m xslim -c mobilenet_v3_small_dyn_quantize.json
```

或使用 Python API（参见 `demo.py`）：

```python
import xslim

xslim.quantize_onnx_model("resnet18.json")
```

## 示例配置说明

| 配置文件 | 说明 |
|---|---|
| `resnet18.json` | ResNet-18 INT8 量化 |
| `mobilenet_v3_small.json` | MobileNet V3 Small INT8 量化（含子图自定义设置） |
| `resnet18_custom_preprocess.json` | 使用自定义预处理函数的 INT8 量化 |
| `bertsquad.json` | BERT-SQuAD INT8 量化（numpy 输入） |
| `mobilenet_v3_small_fp16.json` | MobileNet V3 Small FP16 转换 |
| `mobilenet_v3_small_dyn_quantize.json` | MobileNet V3 Small 动态量化 |

## 说明

- 静态 INT8 示例要求输入为浮点 ONNX 模型。若模型已包含 `QuantizeLinear` 或 `DequantizeLinear`，请改用原始浮点导出模型。
- XSlim 2.1.0 提升了对现代 ONNX 导出模型的兼容性，包括 opset-24 `Pad`、标量规约 Tensor、axes 输入形式的规约算子、更多比较/逻辑算子以及常见激活/一元算子。

## v2 设计样例

[v2](v2/) 中的 float、dynamic、static JSON 对应三个独立候选。替换模型名、节点规则、输入名称和数据清单，按实际模型设置目标。goal-task 使用带标签的分类准确率，goal-numeric 使用逐输出一致性。示例不附模型或真实样本。详见[运行说明](../doc/agent_workflow_zh.md)。

## 生成检测评测输入

从仓库根目录执行。设置实际 COCO 子集路径并使用新输出目录。

```bash
python -m pip install ".[coco]"
python samples/v2/prepare_coco.py --images "$IMAGES" --annotations "$ANNOTATIONS" --output data --calibration 32 --tuning 68 --side 640 --seed 220
```

将 [goal-coco.json](v2/goal-coco.json) 复制到 data 旁边，设置实际模型及 inputs.annotations。脚本不复制原始标注，输出 NPY、切分清单和 letterbox.json。示例 500 张图片保留 400 张验收，请核对类别覆盖与数据来源。
