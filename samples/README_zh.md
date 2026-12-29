# 量化示例

中文 | [English](README.md)

[两个量化入口、V3 预设和旧配置迁移](../doc/frontends_zh.md)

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

## TorchAO

从仓库根目录安装 `python -m pip install .`。为每个模型提供对应的本地 torchvision 权重。清单每行是图片路径、空格、从 0 开始的 ImageNet 类别，路径相对于清单。校准不使用标签。传入独立的 `--train train.txt` 启用一轮 QAT，省略该选项得到 PTQ。示例禁用随机深度和 Dropout，冻结 BN，按各权重的官方预处理导出单张推理的 ONNX（W8 用 opset 18，W4 用 21）。输出路径必须未占用。

```bash
python samples/torchao_int8.py --model resnet50 --weights resnet50-11ad3fa6.pth --calibration calib.txt --output r50.onnx
python samples/torchao_int8.py --model mobilenet_v2 --weights mobilenet_v2-7ebf99e0.pth --calibration calib.txt --train train.txt --output mobile-qat.onnx
python samples/torchao_int8.py --model efficientnet_v2_s --weights efficientnet_v2_s-dd5fe13b.pth --calibration calib.txt --train train.txt --output eff-qat.onnx
```

使用同一份训练清单分别执行两条命令。W8A8 省略 `--qat-strategy` 保留原先的 EMA 训练，省略 `--train` 和策略则执行普通 PTQ。

```bash
python samples/torchao_int8.py --model resnet50 --weights resnet50-11ad3fa6.pth --calibration calib.txt --train train.txt --qat-strategy frozen --output r50-frozen.onnx
python samples/torchao_int8.py --model resnet50 --weights resnet50-11ad3fa6.pth --calibration calib.txt --train train.txt --qat-strategy lsq --output r50-lsq.onnx
```

低位宽使用同一脚本。W4 的训练必须显式选择冻结或 LSQ。运行时注意 [INT4 优化级别](../doc/examples_zh.md#torchao)。

```bash
python samples/torchao_int8.py --model resnet50 --precision w4a8 --weights resnet50-11ad3fa6.pth --calibration calib.txt --output r50-w4a8.onnx
python samples/torchao_int8.py --model mobilenet_v2 --precision w4a4 --weights mobilenet_v2-7ebf99e0.pth --calibration calib.txt --train train.txt --qat-strategy frozen --output mobile-w4a4.onnx
python samples/torchao_int8.py --model efficientnet_v2_s --precision w4a8 --weights efficientnet_v2_s-dd5fe13b.pth --calibration calib.txt --train train.txt --qat-strategy lsq --output eff-w4a8.onnx
```

## v3 策略

从项目根目录执行 `python -m xslim quantize -c samples/v3/dynamic.json -i model.onnx -o dynamic.onnx`。[混合分类模型与目标配置](v3/) 需要真实清单及匹配的算子类型。详见[策略示例](../doc/examples_zh.md#v3)和[工作区命令](../doc/agent_workflow_zh.md#v3)。

在相同 Gemm 和 MatMul 投影上对比动态激活粒度时，可以将[逐张量](v3/dynamic.json)配置替换为[逐 Token](v3/dynamic_token.json)。请固定输入、opset 和预处理，分别指定输出路径。详见[对照命令](../doc/examples_zh.md#dynamic-token)。

使用 [AutoQuant 分类目标](v3/autoquant.json) 做混合精度搜索。输入数据和命令见[调优说明](../doc/agent_workflow_zh.md#autoquant)。

配套使用 [domain-goal.json](v3/domain-goal.json) 和 [static.json](v3/static.json)，[独立搜索 ReLU、ReLU6 和残差传播](../doc/examples_zh.md)。
