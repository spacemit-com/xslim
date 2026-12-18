# 配置参考

中文 | [English](configuration.md)

旧版 JSON 配置包含三个顶层字段。新精度策略见文末 v2 配置。除特殊标注外，所有字段均为**可选**。

## 顶层结构

```json
{
    "model_parameters": { ... },
    "calibration_parameters": { ... },
    "quantization_parameters": { ... }
}
```

---

## `model_parameters`

控制 ONNX 模型的输入/输出路径及预处理。

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `onnx_model` | `string` | — | 输入 ONNX 模型文件路径 |
| `output_prefix` | `string` | 模型文件名去后缀（输出追加 `.q.onnx`） | 输出文件名前缀 |
| `working_dir` | `string` | `onnx_model` 所在目录 | 输出模型及中间文件的写入目录 |
| `skip_onnxsim` | `bool` | `false` | 设为 `true` 可跳过量化前的 ONNX 模型简化 |
| `opset` | `int` | 保持输入模型原有默认 ai.onnx opset | 在精简、量化和导出期间把默认 ai.onnx opset 转换到目标版本 |

### 示例

```json
"model_parameters": {
    "onnx_model": "models/resnet18.onnx",
    "output_prefix": "resnet18_int8",
    "working_dir": "./output"
}
```

> `opset` 是命令行 `--opset` 参数的 JSON 等价写法。若目标运行时要求固定的默认 ai.onnx opset 版本，可在这里直接指定。

---

## `calibration_parameters`

控制校准数据的加载方式及量化范围的计算。

| 字段 | 类型 | 默认值 | 可选值 | 说明 |
|---|---|---|---|---|
| `calibration_step` | `int` | `500` | 10–1000 | 最大校准迭代步数（dataloader 的 batch 次数），实际使用样本数约为 `calibration_step * batch_size` |
| `calibration_batch_size` | `int` | `1` | ≥ `1` | 每个校准 batch 加载的样本数量，实际使用样本数约为 `calibration_step × calibration_batch_size` |
| `calibration_device` | `string` | `cuda` | `cuda`、`cpu` | 校准推理设备，自动检测，无 GPU 时回退到 `cpu` |
| `calibration_type` | `string` | `default` | `default`、`kl`、`minmax`、`percentile`、`mse` | 激活值范围计算所用的观测算法 |
| `input_parameters` | `list` | **必填** | — | 每个输入的校准设置，每个模型输入对应一项（见下方） |

### 校准类型说明

| 值 | 说明 |
|---|---|
| `default` | 使用芯片推荐算法（通常为 `kl` 或 `percentile`） |
| `kl` | KL 散度最小化 |
| `minmax` | 使用观测到的最小值和最大值 |
| `percentile` | 按 `max_percentile` 截断激活范围，抑制异常值 |
| `mse` | 最小化原始激活值与量化激活值之间的均方误差 |

> **建议：** 优先使用 `default`。若精度不足，可尝试 `percentile` 或 `minmax`。

### `input_parameters`（每个输入）

列表中每项对应一个模型输入，顺序与 **ONNX 模型的输入列表顺序一致**。

| 字段 | 类型 | 默认值 | 可选值 | 说明 |
|---|---|---|---|---|
| `input_name` | `string` | 从模型中读取 | — | 输入 Tensor 名称 |
| `input_shape` | `list[int]` | 从模型中读取 | — | 输入 shape，符号 batch 维默认为 `1` |
| `dtype` | `string` | 初始为 `float32`，加载模型后可从模型中读取 | 任意 ONNX Tensor dtype | 输入数据类型。`npy` 校准数据支持 `int64` 等非浮点输入；`img` 与 `raw` 加载器按 `float32` 解释数据 |
| `file_type` | `string` | `img` | `img`、`npy`、`raw` | 校准文件格式（见下方） |
| `color_format` | `string` | `bgr` | `rgb`、`bgr` | 图片输入的色彩通道顺序 |
| `mean_value` | `list[float]` | `null` | — | 归一化时逐通道减去的均值 |
| `std_value` | `list[float]` | `null` | — | 归一化时逐通道除以的标准差 |
| `preprocess_file` | `string` | `null` | `PT_IMAGENET`、`IMAGENET` 或自定义路径 | 预处理函数（见[自定义预处理](#自定义预处理)） |
| `data_list_path` | `string` | **必填** | — | 列出校准数据文件路径的文本文件路径，每行一个 |

#### `file_type` 说明

| 值 | 说明 |
|---|---|
| `img` | 标准图像文件（JPEG、PNG、BMP 等），使用 OpenCV 读取 |
| `npy` | 包含单个数组的 NumPy `.npy` 文件 |
| `raw` | 原始二进制文件；必须为与 `input_shape` 匹配的 `float32` 数据 |

### 校准数据列表文件

`data_list_path` 指向一个纯文本文件，**每行一个校准文件路径**。路径可以是绝对路径，也可以是相对于列表文件所在目录的相对路径。

```text
data/calib/ILSVRC2012_val_00002138.JPEG
data/calib/ILSVRC2012_val_00000994.JPEG
data/calib/ILSVRC2012_val_00014467.JPEG
```

对于多输入模型，每个 `input_parameters` 条目都有各自的列表文件。所有列表中**同一行号**的文件共同构成一个校准 batch，因此各列表的长度和顺序必须保持一致。

### 自定义预处理

`preprocess_file` 可设置为以下值之一：

- `"PT_IMAGENET"` — 内置 PyTorch 风格的 ImageNet 预处理（resize → center-crop → normalize）
- `"IMAGENET"` — 内置标准 ImageNet 预处理
- `"path/to/script.py:function_name"` — 用户自定义 Python 文件中的具体函数

自定义预处理函数必须符合以下签名：

```python
from typing import Sequence
import torch

def preprocess_impl(path_list: Sequence[str], input_parametr: dict) -> torch.Tensor:
    """
    Args:
        path_list: 一个校准 batch 的文件路径列表。
        input_parametr: calibration_parameters.input_parameters 中对应的条目。

    Returns:
        形状为 [batch, C, H, W] 的批量 torch.Tensor。
    """
    ...
```

完整示例：

```python
from typing import Sequence
import torch
import cv2
import numpy as np

def preprocess_impl(path_list: Sequence[str], input_parametr: dict) -> torch.Tensor:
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

对于多输入模型，若各输入的预处理逻辑相近，可以直接复用同一个预处理函数。

---

## `quantization_parameters`

控制量化策略和精度。本节所有字段均为可选。

| 字段 | 类型 | 默认值 | 可选值 | 说明 |
|---|---|---|---|---|
| `precision_level` | `int` | `0` | `0`–`4` | 全局精度级别（见下方） |
| `finetune_level` | `int` | `1` | `0`–`3` | 量化参数校准的激进程度（见下方） |
| `analysis_enable` | `bool` | `true` | — | 是否运行量化后精度分析 |
| `max_percentile` | `float` | `0.9999` | ≥ `0.99` | percentile 截断阈值（当 `calibration_type` 为 `percentile` 时生效） |
| `custom_setting` | `list` | `null` | — | 子图量化设置覆盖列表（见下方） |
| `truncate_var_names` | `list[string]` | `[]` | — | 用于将计算图二分的 Tensor 名称（见下方） |
| `ignore_op_types` | `list[string]` | `[]` | — | 不参与量化的 ONNX 算子类型 |
| `ignore_op_names` | `list[string]` | `[]` | — | 不参与量化的特定算子名称 |

### 精度级别

| 级别 | 说明 |
|---|---|
| `0` | 全 INT8 量化（默认）。压缩率最高，调优也限制在 INT8 范围内 |
| `1` | 部分 INT8 — 部分敏感算子保持较高精度。适用于一般 Transformer 模型 |
| `2` | 部分 INT8，保留最多高精度算子。适用于对精度要求严格的模型 |
| `3` | 动态量化 — 权重静态量化，激活值在运行时量化 |
| `4` | FP16 转换 — 所有浮点算子转换为 FP16（无需校准数据） |

### 微调级别

| 级别 | 说明 |
|---|---|
| `0` | 不进行任何量化参数调整 |
| `1` | 可能进行轻量级静态量化参数校准 |
| `2` | 根据量化损失进行逐块量化参数校准 |
| `3` | 更激进的逐块校准，质量更高但耗时更长 |

### `custom_setting`

子图量化设置覆盖列表。每项通过边界 Tensor 选定连续子图，并应用局部量化设置。覆盖范围包括边界输入算子与边界输出算子之间的所有量化算子（含边界）。输入边可以不写常量 Tensor。

| 字段 | 类型 | 说明 |
|---|---|---|
| `input_names` | `list[string]` | 标记子图入边的 Tensor 名称（常量可省略） |
| `output_names` | `list[string]` | 标记子图出边的 Tensor 名称 |
| `precision_level` | `int` | 应用于该子图的精度级别 |
| `calibration_type` | `string` | 该子图的校准算法（与全局 `calibration_type` 取值相同） |
| `max_percentile` | `float` | 该子图的 percentile 截断阈值（与全局 `max_percentile` 语义相同） |

```json
"custom_setting": [
    {
        "input_names": ["input"],
        "output_names": ["input.12"],
        "precision_level": 2,
        "calibration_type": "default"
    }
]
```

### `truncate_var_names`

指定一组 Tensor 名称，工具将以此为界把计算图**严格切分为两部分**。被切分的 Tensor 同时成为前半子图的输出和后半子图的输入。工具会检验切分结果是否合法，若无法二分则报错。

> **YOLO 提示：** XSlim 会先尝试把受支持的 YOLO decode 密集后处理融合成 `spacemit_functions.YoloDecode`。只有当导出图形态不匹配融合规则，或你明确希望把后处理留在量化区域之外时，再使用 `truncate_var_names` 作为回退方案。

```json
"truncate_var_names": ["/Concat_5_output_0", "/Transpose_6_output_0"]
```

### `ignore_op_types` 与 `ignore_op_names`

匹配 `ignore_op_types`（按 ONNX 算子类型）或 `ignore_op_names`（按节点名称）的算子将被排除在量化范围之外，保持原始精度。

```json
"ignore_op_types": ["LayerNormalization", "Softmax"],
"ignore_op_names": ["/model/encoder/layer.0/attention/MatMul"]
```

---

## ONNX Function 保留

XSlim 会保留输入模型里已有的 ONNX `FunctionProto` 定义；当模型中出现 `YoloDecode`、`BatchMatMul` 等融合后的 `spacemit_functions` 节点时，也会自动补齐所需 import。无需额外配置。

---

## 静态量化输入模型要求

静态 INT8 量化要求输入 ONNX 模型仍为浮点模型。若模型中已经包含 `QuantizeLinear` 或 `DequantizeLinear`，XSlim 会认为该模型已经量化，并抛出 `ValueError`，避免对同一计算图重复量化。

请使用原始浮点模型作为静态 INT8 输入。若只需要模型精简、动态量化或 FP16 转换，请显式使用对应的命令行模式。

---

## 算子覆盖说明

XSlim 2.1.0 扩展了分析与校准阶段使用的 ONNX 执行器和量化 socket 元数据覆盖范围，主要包括：

- 带可选 `axes` 输入的 opset-24 `Pad`；
- `GreaterOrEqual`、`LessOrEqual`、`Xor` 等比较与逻辑算子；
- `Celu`、`Hardmax`、`Mish`、`Softsign`、`ThresholdedRelu`、三角函数、反三角函数、双曲函数、`Round`、`Sign`、`IsInf`、`IsNaN` 等激活与一元算子；
- `ReduceL1`、`ReduceLogSum`、`ReduceLogSumExp`、`ReduceMin`、`ReduceProd`、`ReduceSumSquare` 等规约算子，并支持标量 Tensor 与通过输入 Tensor 传入 axes 的形式。

若模型中仍包含暂不支持的 ONNX 算子，XSlim 会在图加载、精简、分析或量化阶段报告问题，便于你调整导出方式、先行简化模型，或排除受影响子图。

---

## 完整配置示例

```json
{
    "model_parameters": {
        "onnx_model": "models/my_model.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "calibration_batch_size": 1,
        "calibration_step": 200,
        "calibration_device": "cuda",
        "calibration_type": "default",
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
        "precision_level": 1,
        "finetune_level": 2,
        "analysis_enable": true,
        "ignore_op_types": ["Softmax"],
        "custom_setting": [
            {
                "input_names": ["input"],
                "output_names": ["stem_output"],
                "precision_level": 0
            }
        ]
    }
}
```

## 2.2.0 开发版的 v2 配置

新配置在顶层声明 `schema_version: 2` 与 `precision_policy`。可从 [JSON Schema](../src/xslim/precision-policy.schema.json) 查看策略字段。完整转换配置只接受这两个键和 `model_parameters`、`calibration_parameters`、`quantization_parameters`。不混用旧版 `precision_level`、`custom_setting`、`truncate_var_names` 和忽略列表。迁移时请核对旧版的局部 level 3，其语义是让可调整项保留浮点，不能直接映射为动态 INT8。

| 字段 | 约定 |
|---|---|
| `model_parameters` | `onnx_model`、`working_dir`、`output_prefix` 和可选的 `opset`。文件配置的相对路径按配置所在目录解析。v2 在原始图上绑定规则，使用独立的图改写路径 |
| `precision_policy.int8_mode` | `static` 或 `dynamic` 均可混合 `fp16` 和 `fp32`。`none` 只允许浮点。单个模型不混用两种 INT8 路线 |
| `default`、`fallback` | 默认策略必填。仅当默认策略不适用时才按声明的次序尝试回退。显式指定不支持的精度时拒绝转换 |
| `profiles` | 为 `mode: int8` 的参数组合命名。静态路线支持选定算子的权重、激活和 Bias 设置。动态路径只支持常量右输入二维 MatMul 的有符号对称权重，默认逐列，也可逐张量 |
| `rules` | 每条规则需要唯一 `id`、`match` 与 `use`。`use` 为 `int8`、`fp16`、`fp32` 或 profile 名。`allowed` 取各命中集合的交集。`locked: true` 保护策略和显式参数 |
| `calibration_parameters` | 仅静态路线可设 `source` 为 `reference`（默认）或 `progressive`。实际静态区域需要非空、可读取的真实输入列表。v2 也可用 `file_type: "npz"` 从同一份清单按名称读取已预处理的输入。详见[静态子图](static_region_zh.md) |
| `quantization_parameters` | 静态 `finetune_level` 为 0–3。v2 的 `analysis_enable: true` 在报告中标记待分析，执行 `analyze` 时另给真实数据 |

精确 `node_id` 或唯一 `name` 优先于 `subgraph`，然后是 `name_glob`、常量输入或属性条件，最后为 `op_type` 或 `op_types`。`subgraph` 使用 `from` 和 `to` 两组节点名，取两端之间有向路径的交集范围。通配符区分大小写，同一 match 下的条件同时满足。`constant_inputs` 是从 0 开始的位置，只认不可覆盖的 initializer。未知字段、空命中、同级策略冲突、违反锁和仅命中结构端口均报错。混合范围内的结构节点列入排除清单。节点 ID 与源图绑定，模型变化后请重新生成。

使用 `xslim capabilities --json` 查看当前算子集合。v2 要求可载入内存且序列化大小低于 2 GB 的浮点源图。静态与动态路线最低 opset 13。转换 opset 若改变节点身份则拒绝。动态 U8×S8 MatMul 按 INT32 最坏累加范围限制 K ≤ 66311。嵌套图捕获、非标准域、双激活 MatMul 和不明类型不自动启用低精度。需要旧版大模型路径时仍可使用旧配置。

另见[工作区、目标与复现](agent_workflow_zh.md)和[校准与归因](calibration_v2_zh.md)。

`inspect` 对可用的常量卷积记录 `conv_weight_elements`。`plan` 的 `coverage` 含 `int8_nodes`、`int8_conv_weight_elements`、`conv_weight_elements` 和 `conv_weight_fraction`。最后一项分母为零时返回 null。静态或动态路线未选择任何 INT8 节点时状态为 `no_int8_target`，应按浮点回退报告。详见[卷积配方](knowledge_zh.md)。opset 升级新增的字面量 Constant 可转为 initializer，例如 Split 的长度输入，仍需验证原节点身份、域、顺序与输出。精确可表示且只供 FP16 使用的私有浮点标量常量可直接以 FP16 存储，公共或多精度共享的常量保留原类型。

若 opset 升级导致模型的 FunctionProto 定义变化，转换会在写入前拒绝。对身份不变的图、节点、初始化权重与端口，保留说明文字和元数据。
