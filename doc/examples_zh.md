# 使用示例

中文 | [English](examples.md)

常见 XSlim 量化场景的分步示例。下列 ONNX 示例均假设您已安装 XSlim（`python -m pip install xslim`）并已准备好 ONNX 模型。

可运行版本的示例请参阅 [samples](../samples/) 目录。

---

## 1. 基础 INT8 量化（ResNet-18）

对图像分类模型进行 INT8 量化的最简方式。

**配置文件**（`resnet18.json`）：

```json
{
    "model_parameters": {
        "onnx_model": "models/resnet18.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [
            {
                "mean_value": [103.94, 116.78, 123.68],
                "std_value": [57.0, 57.0, 57.0],
                "color_format": "bgr",
                "preprocess_file": "PT_IMAGENET",
                "data_list_path": "./calib_data/img_list.txt"
            }
        ]
    }
}
```

**命令行运行：**

```bash
python -m xslim -c resnet18.json
```

**Python API 运行：**

```python
import xslim

xslim.quantize_onnx_model("resnet18.json")
```

量化后的模型将写入 `./output/resnet18.q.onnx`。

---

## 2. 子图精度控制（MobileNet V3）

使用 `custom_setting` 对特定子图应用不同的精度级别。当模型的前几层对量化误差敏感时，此方法非常有效。

**配置文件**（`mobilenet_v3_small.json`）：

```json
{
    "model_parameters": {
        "onnx_model": "models/mobilenet_v3_small.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [
            {
                "mean_value": [103.94, 116.78, 123.68],
                "std_value": [57.0, 57.0, 57.0],
                "color_format": "bgr",
                "preprocess_file": "PT_IMAGENET",
                "data_list_path": "./calib_data/img_list.txt"
            }
        ]
    },
    "quantization_parameters": {
        "custom_setting": [
            {
                "input_names": ["input"],
                "output_names": ["input.12"],
                "precision_level": 2
            }
        ]
    }
}
```

**要点：**
- 从 Tensor `input` 到 `input.12` 的子图使用 `precision_level: 2`（部分 INT8，最高精度）。
- 模型其余部分使用默认的 `precision_level: 0`（全 INT8）。
- 可使用 [Netron](https://netron.app) 查看模型中的 Tensor 名称。

---

## 3. 多输入 NLP 模型（BERT-SQuAD）

对于具有多个非图像输入的模型（如 NLP 模型），将 `file_type` 设置为 `npy`，并为每个输入提供独立的校准数据列表。

**配置文件**（`bertsquad.json`）：

```json
{
    "model_parameters": {
        "onnx_model": "models/bertsquad.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [
            {
                "file_type": "npy",
                "data_list_path": "quant_dataset/unique_ids_raw_output.txt"
            },
            {
                "file_type": "npy",
                "data_list_path": "quant_dataset/segment_ids.txt"
            },
            {
                "file_type": "npy",
                "data_list_path": "quant_dataset/input_mask.txt"
            },
            {
                "file_type": "npy",
                "data_list_path": "quant_dataset/input_ids.txt"
            }
        ]
    },
    "quantization_parameters": {
        "finetune_level": 2,
        "precision_level": 2
    }
}
```

**要点：**
- 每个 `input_parameters` 条目按 ONNX 模型输入顺序对应一个模型输入。
- `file_type: "npy"` 从 `.npy` 文件加载校准数据。
- `precision_level: 2` 保留更多层的高精度，推荐用于 Transformer 模型。
- `finetune_level: 2` 启用逐块量化参数校准。

---

## 4. FP16 转换

将所有浮点运算转换为 FP16，无需校准数据。

**配置文件**（`mobilenet_v3_small_fp16.json`）：

```json
{
    "model_parameters": {
        "onnx_model": "models/mobilenet_v3_small.onnx",
        "working_dir": "./output"
    },
    "quantization_parameters": {
        "precision_level": 4
    }
}
```

**或通过命令行直接运行（无需配置文件）：**

```bash
python -m xslim -i models/mobilenet_v3_small.onnx -o output/mobilenet_fp16.onnx --fp16
```

---

## 5. 动态量化

权重静态量化，激活值在运行时量化，无需准备校准数据集。

**配置文件**（`mobilenet_v3_small_dyn_quantize.json`）：

```json
{
    "model_parameters": {
        "onnx_model": "models/mobilenet_v3_small.onnx",
        "working_dir": "./output"
    },
    "quantization_parameters": {
        "precision_level": 3
    }
}
```

**或通过命令行直接运行（无需配置文件）：**

```bash
python -m xslim -i models/mobilenet_v3_small.onnx -o output/mobilenet_dynq.onnx --dynq
```

---

## 6. 自动 Decode 融合的 YOLO 检测模型

对于受支持的 YOLO 导出模型，XSlim 可以把 decode 密集的后处理融合成单个 `spacemit_functions.YoloDecode` 节点，并在模型里保留对应的 ONNX `FunctionProto`。无需额外开关，直接从常规检测模型 INT8 配置起步即可。

**配置文件**（`yolo_int8.json`）：

```json
{
    "model_parameters": {
        "onnx_model": "models/yolov8n.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "calibration_step": 500,
        "input_parameters": [
            {
                "color_format": "rgb",
                "mean_value": [0.0, 0.0, 0.0],
                "std_value": [255.0, 255.0, 255.0],
                "data_list_path": "./calib_data/img_list.txt"
            }
        ]
    },
    "quantization_parameters": {
        "precision_level": 1,
        "finetune_level": 2
    }
}
```

**命令行运行：**

```bash
python -m xslim -c yolo_int8.json
```

**要点：**
- 检测模型建议从 `precision_level: 1` 与 `finetune_level: 2` 起步。
- 当 decode 模式匹配成功时，XSlim 会把后处理子图改写为 `spacemit_functions.YoloDecode`，并在导出时保留所需的 ONNX `FunctionProto`。
- 若要确认融合是否触发，可用 [Netron](https://netron.app) 打开导出模型，查看大段 decode 子图是否已被 `YoloDecode` 替代。
- 如果导出图仍保留 bbox / cls 的 concat 密集后处理，可把 `truncate_var_names` 作为回退方案；详见精度调优指南。

---

## 7. 自定义预处理

当内置的 `PT_IMAGENET` 或 `IMAGENET` 预设不符合您的处理流程时，可使用自定义预处理函数。

**预处理脚本**（`preprocess.py`）：

```python
from typing import Sequence
import torch
import cv2
import numpy as np

def preprocess_impl(path_list: Sequence[str], input_parametr: dict) -> torch.Tensor:
    """
    Args:
        path_list: 一个校准 batch 的文件路径列表。
        input_parametr: calibration_parameters.input_parameters 中对应的条目。
    Returns:
        形状为 [batch, C, H, W] 的批量 torch.Tensor。
    """
    batch_list = []
    mean_value = input_parametr["mean_value"]
    std_value = input_parametr["std_value"]
    input_shape = input_parametr["input_shape"]
    for file_path in path_list:
        img = cv2.imread(file_path)
        img = cv2.resize(img, (input_shape[-1], input_shape[-2]), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32)
        img = (img - mean_value) / std_value
        img = np.transpose(img, (2, 0, 1))
        img = torch.from_numpy(img)
        img = torch.unsqueeze(img, 0)
        batch_list.append(img)
    return torch.cat(batch_list, dim=0)
```

**配置文件**（`resnet18_custom_preprocess.json`）：

```json
{
    "model_parameters": {
        "onnx_model": "models/resnet18.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [
            {
                "mean_value": [103.94, 116.78, 123.68],
                "std_value": [57.0, 57.0, 57.0],
                "color_format": "bgr",
                "preprocess_file": "./preprocess.py:preprocess_impl",
                "data_list_path": "./calib_data/img_list.txt"
            }
        ]
    }
}
```

**要点：**
- `preprocess_file` 遵循 `"path/to/script.py:function_name"` 格式。
- 函数接收文件路径列表和完整的 `input_parameters` 条目（dict 类型）。
- 函数必须返回形状为 `[batch, C, H, W]` 的批量 `torch.Tensor`。
- 对于多输入模型，若各输入的预处理逻辑相近，可直接复用同一函数。

---

## 8. Python API

上述所有场景均可通过 Python API 代替命令行驱动。

```python
import xslim
import onnx

# 通过 JSON 配置文件
xslim.quantize_onnx_model("resnet18.json")

# 通过 Python 字典
config = {
    "model_parameters": {
        "onnx_model": "models/resnet18.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "input_parameters": [{
            "mean_value": [103.94, 116.78, 123.68],
            "std_value": [57.0, 57.0, 57.0],
            "color_format": "bgr",
            "preprocess_file": "PT_IMAGENET",
            "data_list_path": "./calib_data/img_list.txt"
        }]
    }
}
xslim.quantize_onnx_model(config)

# 在调用时覆盖模型路径（字符串路径）
xslim.quantize_onnx_model("resnet18.json", "input.onnx", "output.onnx")

# 传入已加载的 onnx.ModelProto；函数返回量化后的 ModelProto
onnx_model = onnx.load("models/resnet18.onnx")
quantized_model = xslim.quantize_onnx_model("resnet18.json", onnx_model)
```

---

## 9. 静态量化输入检查

静态 INT8 量化应从原始浮点 ONNX 模型开始。若输入模型已经包含 `QuantizeLinear` 或 `DequantizeLinear` 等 ONNX 量化节点，XSlim 会拒绝该模型，避免重复量化。

**推荐流程：**

```bash
# ✅ 从浮点模型执行静态 INT8 量化
python -m xslim -c resnet18.json

# ✅ 动态量化或 FP16 转换可显式运行，且不需要校准数据
python -m xslim -i models/mobilenet_v3_small.onnx -o output/mobilenet_dynq.onnx --dynq
python -m xslim -i models/mobilenet_v3_small.onnx -o output/mobilenet_fp16.onnx --fp16
```

如果在这些无配置文件转换模式中需要排除已知敏感算子，可传入逗号分隔的算子类型或名称：

```bash
python -m xslim -i input.onnx -o output.onnx --dynq --ignore_op_types Softmax,LayerNormalization
python -m xslim -i input.onnx -o output.onnx --fp16 --ignore_op_names /model/head/MatMul
```

---

## 使用建议

- **校准样本数量**：通常 100–300 个样本即可。更多样本可提高校准质量，但会增加耗时。
- **精度级别选择**：从 `precision_level: 0` 开始。若精度下降，依次尝试 `1` 或 `2`。仅当 INT8 质量不满足要求时才使用 `4`（FP16）。
- **Transformer 模型**：建议使用 `precision_level: 1` 或 `2`，结合 `finetune_level: 2` 以获得最佳效果。
- **YOLO 模型**：建议从 `precision_level: 1` 与 `finetune_level: 2` 起步。若输出模型中已经出现 `spacemit_functions.YoloDecode`，说明自动 decode 融合已生效；否则可考虑回退到 `truncate_var_names`。
- **查看 Tensor 名称**：使用 [Netron](https://netron.app) 可视化 ONNX 计算图，找到用于 `custom_setting`、`truncate_var_names` 或验证 YOLO 融合结果的 Tensor / 节点名称。
- **算子覆盖**：XSlim 2.1.0 增强了对 opset-24 `Pad`、标量规约输入、axes 输入形式规约算子、比较/逻辑算子以及现代 ONNX 导出常见激活/一元算子的支持。

## v2 独立转换与实验

多输入工作区可用 `np.savez("case.npz", x=x, mask=mask)` 保存每批预处理数据，键名使用真实 ONNX 输入名。把归档逐行写入 `inputs.calibration` 指向的清单。静态配置的 `calibration_parameters.input_parameters` 分别填写 `x` 和 `mask`，两项都用 `file_type: "npz"` 和相同的 `data_list_path`。详见[静态子图输入](static_region_zh.md)。

将 [float.json](../samples/v2/float.json) 放在自己的 model.onnx 旁，先检查计划，再转换。结合[工作区指南](agent_workflow_zh.md)进行版本绑定、试验、验收和脱离 Agent 的复现。

```bash
xslim inspect -i model.onnx --json
xslim plan -c float.json --json
xslim quantize -c float.json -o converted.onnx --json
```

[COCO 检测样例](../samples/v2/goal-coco.json)配合[切分脚本](../samples/v2/prepare_coco.py)使用。见[评测输入与框解码约定](evaluator_v2_zh.md)。

## TorchAO

原生 PyTorch 接口接受 FP32 模型和示例输入元组，用 `torch.export.export(strict=True)` 捕获。每个候选重新加载模型，捕获图可能与原模型共享参数。下面的例子假定校准迭代器返回输入张量。PTQ 使用 eval 模式。QAT 的 train 回调在 prepare 后创建优化器，计算任务损失并反向传播。关闭 observer 后仍保留伪量化。


```python
import torch
from xslim.torch import XSlimQuantizer, prepare, convert
from torchao.quantization.pt2e import disable_observer

def int8(model, example, calibration, train=None):
    qat = train is not None
    quantizer = XSlimQuantizer(is_qat=qat)
    prepared = prepare(model.train(qat), (example,), quantizer=quantizer, freeze_bn=qat)
    with torch.no_grad():
        for x in calibration:
            prepared(x)
    if qat:
        prepared.apply(disable_observer)
        train(prepared)
    return convert(prepared), quantizer.decisions
```

卷积（包括分组和深度卷积）与全连接使用有符号 INT8。权重按输出通道对称量化，激活按张量仿射量化，范围均为 [-128, 127]。偏置和图输入输出保留浮点。残差加法与分叉输出不强制共享参数。用 `exclude_modules=("classifier",)` 排除一个模块及子模块。检查 `decisions` 确认标注命中，实际执行精度还需 profiling。

TorchAO 0.13 的训练态 Conv-BN 融合会重写 BN 参数。默认 QAT 只接受标准训练态 Conv-BN（数值 padding，eps=1e-5，momentum=0.1）。带字符串 padding 的 Conv-BN 需要冻结统计量。`freeze_bn=True` 使用原始统计量和 eps 先折叠 Conv-BN，适合预训练模型的短程微调。若必须继续更新非默认 BN 的统计量，该路径不适用。含共享卷积参数或多消费者的危险折叠会报错。捕获前处理随机深度等依赖训练状态的控制流，导出图切换到 eval 不能恢复任意分支。完整示例见 [三个分类模型](../samples/README_zh.md#torchao)。

### PTQ 初始化 QAT

沿用上面的导入。先用直方图统计激活范围，按输出通道统计权重范围，校准时不做伪量化。若有 Dropout 或随机深度，在进入 prepare 前按模型要求关闭。下面使用分类任务损失。

```python
q = XSlimQuantizer(is_qat=True, qparam_init="ptq", qparam_update="lsq")
prepared = prepare(model.train(), (example,), quantizer=q, freeze_bn=True)
with torch.no_grad():
    for x in calibration:
        prepared(x)
q.initialize_qat(prepared)
optimizer = torch.optim.SGD(prepared.parameters(), lr=1e-5, momentum=0.9)
for x, labels in train_loader:
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(prepared(x), labels)
    loss.backward()
    optimizer.step()
converted = convert(prepared)
```

将 `qparam_update` 改为 `"frozen"` 即可冻结步长，普通网络权重仍会训练。在创建优化器之前必须调用一次 `initialize_qat`，原地切换伪量化并注册 LSQ 步长。只调用 `disable_observer` 不会完成这个切换。不要再次启用已冻结的观察器。保存恢复时，先在目标模型上完成相同阶段的初始化，再加载同策略的训练状态。

### 导出 W4A8 和 W4A4

沿用上面的导入，把 activation_bits 改成 8 即可使用 W4A8。QAT 按前面的训练流程传入相同位宽，校准后调用 `initialize_qat`，只能在 `convert` 后导出。

```python
from xslim.torch import XSlimQuantizer, export_onnx

q = XSlimQuantizer(weight_bits=4, activation_bits=4)
p = prepare(model.eval(), (example,), quantizer=q)
with torch.no_grad():
    for x in calibration:
        p(x)
converted = convert(p)
export_onnx(converted, (example,), "w4a4.onnx", input_names=["image"])
```

PyTorch 用 INT8 张量保存 4 位码。普通 torch.onnx.export 可能丢失 A4 限幅。此处的 `export_onnx` 读取转换图中的实际范围，对 W4 使用 opset 21，将权重和相关零点编码成 INT4，A4 的 Q/DQ 也用 INT4 零点。W8A8 继续用 opset 18。当前支持单文件、静态、同位宽策略的转换图。输出路径必须未被占用。

ORT 1.31.1 CPU 上的 W4A4 模型建议显式使用下方优化级别。默认高级优化可能把 INT4 传播至不支持的池化算子，或在 Clip 融合时报错。实际内核精度须通过 profiling 确认。在 XSlim 对比中还应禁用偏置重写以保留原始 FP32 偏置。下方代码与本次实验的 CPU 评测设置一致。

```python
import onnxruntime as ort

options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1
options.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
options.add_session_config_entry("session.qdqisint8allowed", "1")
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
options.add_session_config_entry("session.inter_op.allow_spinning", "0")
session = ort.InferenceSession("w4a4.onnx", options, providers=["CPUExecutionProvider"])
```

<a id="v3"></a>
## 标准动态 INT8 和混合策略

在仓库根目录执行以下命令。动态样例优先使用动态 MatMul，不适用时尝试仅权重 INT8，再回退 FP32。此配置无需校准。若只对比动态激活，请从 fallback 中移除 `compact`。

```bash
xslim plan -c samples/v3/dynamic.json -i model.onnx --json
xslim quantize -c samples/v3/dynamic.json -i model.onnx -o output/dynamic.onnx --json
```

```python
import xslim
plan = xslim.onnx.plan("model.onnx", "samples/v3/dynamic.json")
print(plan["coverage"], plan["target_opset"])
xslim.onnx.quantize("model.onnx", "samples/v3/dynamic.json", "output/python.onnx")
```

使用[混合样例](../samples/v3/mixed.json)时，将 JSON 复制到分类模型旁。示例要求输入名为 `image`，图中包含 Conv、常量 B 的 MatMul、Gemm 和 Add。将预处理后的 NPY 放在 `data/` 下，文件相对路径按行写入 `data/calibration.txt`。按实际模型调整规则与名称，执行 `xslim quantize -c mixed.json -o mixed.onnx --json`。查看 `mixed.plan.json` 中的决策和 `mixed.report.json` 中的实际算子、INT8 编码存储与校准证据。另见 [Agent 示例](agent_workflow_zh.md#v3)。

<a id="dynamic-token"></a>
## 动态 Gemm 和逐 Token 激活

```bash
xslim quantize -c samples/v3/dynamic.json -i model.onnx -o tensor.onnx --json
xslim quantize -c samples/v3/dynamic_token.json -i model.onnx -o token.onnx --json
```

两个示例仅改变激活粒度。都对符合条件的 Gemm 和 MatMul 使用动态 INT8，依次回退至仅权重和 FP32。同一个模型也可以按规则为投影选择不同粒度。

```json
{
  "schema_version": 3,
  "precision_policy": {
    "default": "fp32",
    "profiles": {
      "whole": {"mode": "dynamic_int8", "activation": {"granularity": "per_tensor"}},
      "rows": {"mode": "dynamic_int8", "activation": {"granularity": "per_token"}}
    },
    "rules": [
      {"id": "attention", "match": {"op_type": "MatMul", "constant_inputs": [1]}, "use": "rows"},
      {"id": "classifier", "match": {"op_type": "Gemm"}, "use": "whole"}
    ]
  }
}
```

检查计划中的 `dynamic_activations` 计数，以及实现报告中的 `source_op_type`、`activation_granularity`、`activation_scale` 和 `activation_zero_point`。后两项是运行时计算的图张量名称。请在部署环境核对分区。逐 Token 增加归约、逐行量化和整数零点补偿，可能无法复用逐张量融合，并触发 CPU 回退。

<a id="validate"></a>
## 部署前验证

在源码根目录准备符合条件的浮点模型和预处理输入。规划和转换使用相同的目标版本，核对计划摘要与转换结果中的摘要一致后再读取报告。

```bash
xslim plan -c samples/v3/dynamic.json -i model.onnx --opset 24 --json
xslim quantize -c samples/v3/dynamic.json -i model.onnx -o out/model.onnx --opset 24 --json
xslim validate -i out/model.onnx --json
xslim validate -i out/model.onnx --sample input.npy --json
```

多输入模型可为每组样本准备一个按输入名保存数组的 NPZ。需要在目标机检查多个形状时，将 `SPACEMIT_EP_LIB` 指向本机安装的插件库，使用未经插桩的交付模型执行。

```bash
xslim validate -i encoder.onnx --sample short.npz --sample long.npz \
  --ep-lib "$SPACEMIT_EP_LIB" --cpu-fallback report --json
```

逐个形状查看 `result.partitions`。部署要求禁止回退时再用 `--cpu-fallback forbid` 检查。若怀疑优化器影响加载，可用 `--optimization-level basic` 做对照诊断，最终仍按实际部署设置验收。任务精度和延迟请用工作区评测流程验证。

## AutoQuant

将[目标示例](../samples/v3/autoquant.json)复制到项目目录，准备示例中指定的模型、数据列表和标签。以下两种写法任选一种。首次使用需要新工作区。

```bash
xslim autotune --goal autoquant.json --profiles whole,rows,compact,fp32 --max-trials 8 --json
```

```python
from xslim import onnx as xs

result = xs.autotune(goal="autoquant.json", profiles=["whole", "rows", "compact", "fp32"], max_trials=8)
if result.get("selected"):
    print(result["model"], result["pareto"])
else:
    print(result["state"], result.get("stop_reason"))
```

### 对比激活量化域传播

沿用 [V3 静态样例](../samples/v3/static.json) 的文件布局，预先准备模型和校准数据。两个产物保留同一套偏置与激活类型。用 `xslim validate -i after.onnx --ep-lib ./libonnxruntime_ep_spacemit.so --sample input.npy --cpu-fallback forbid` 核对 EP 分配，对 before.onnx 也执行相同检查。

```python
import json
from pathlib import Path
from xslim import onnx as xs

folder = Path("samples/v3").resolve()
cfg = json.loads((folder / "static.json").read_text())
cfg["calibration_parameters"]["input_parameters"][0]["data_list_path"] = str(folder / "data/calibration.txt")
cfg["quantization_parameters"]["analysis_enable"] = False
for flag, name in [(False, "before"), (True, "after")]:
    cfg["quantization_parameters"]["propagate_domains"] = flag
    xs.quantize(folder / "model.onnx", cfg, name + ".onnx")
print(json.loads(Path("after.report.json").read_text())["domain_propagation"])
```

### 自动搜索静态模型的量化域传播策略

将[目标文件](../samples/v3/domain-goal.json)和[初始静态配置](../samples/v3/static.json)复制到同一项目目录，分别命名为 `goal.json` 和 `static.json`。准备模型、标签和三份数据列表。以下示例任选一种新建工作区。在该初始配置下，`--profiles static` 固定精度。若只搜索激活饱和改写，使用 `--search-domains relu,relu6`。

```bash
xslim autotune --goal goal.json -c static.json --profiles static --search-domains --max-trials 8 --ep-lib ./libonnxruntime_ep_spacemit.so --json
```

```python
from xslim import onnx as xs

result = xs.autotune(goal="goal.json", config="static.json", profiles=["static"],
                     search_domains=["relu", "relu6", "residual"], max_trials=8,
                     ep_lib="./libonnxruntime_ep_spacemit.so")
print(result["state"], result.get("selected_domains"), result.get("model"))
```

### 在最快方案的 1% 延迟范围内复选

沿用上面的域搜索文件，并准备至少 64 张独立图片组成的调优列表。池中有 1,000 张时，两个接近的方案可依次评测 64、128、256、512、1,000 张。此时需额外预留 8 次试验。以下两种入口任选一种来新建工作区。

```bash
xslim autotune --goal goal.json -c static.json --profiles static --search-domains --latency-tolerance 0.01 --initial-samples 64 --max-trials 8 --ep-lib ./libonnxruntime_ep_spacemit.so --json
```

```python
from xslim import onnx as xs

result = xs.autotune(goal="goal.json", config="static.json", profiles=["static"],
                     search_domains=True, max_trials=8, latency_tolerance=0.01,
                     initial_samples=64, ep_lib="./libonnxruntime_ep_spacemit.so")
print(result.get("best_latency"), result.get("selected"), result.get("selection"))
```
