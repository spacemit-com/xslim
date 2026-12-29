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
| `opset` | `int` | 旧配置入口至少升至 24，v2/v3 规则见下文 | 在精简、量化和导出期间把默认 ai.onnx opset 转换到目标版本 |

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

## 兼容的 v2 配置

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

## 原生 Torch 能力查询

`xslim torch capabilities --json` 仅检查当前解释器能否加载默认安装的 TorchAO 前端并构造 PTQ 和 QAT 标注器。查看 `result.available`、`versions`、`workflows` 和 `operators`。必需的 TorchAO 依赖缺失或不兼容时，查询仍成功，`available` 为 false，并返回 `reason` 和 `install`。此结果不能证明某个模型可导出、可在目标板执行或获得加速。该探测独立于 `xslim capabilities`。Torch 量化从 [Python API](examples_zh.md#torchao) 进入，不经 ONNX JSON 策略。

### Torch QAT 参数

通过 `xslim.torch.pt2e.XSlimQuantizer(is_qat=True, ...)` 使用下表中的组合。能力查询返回的 `result.qat_qparams` 列出可用组合。原生 PTQ 不接受这两个参数。

| qparam_init | qparam_update | 行为 |
|---|---|---|
| ema | ema | 两项都省略时的原有行为，移动平均观察器和伪量化同时启用 |
| ptq | frozen | 单独指定 ptq 时的默认值，校准后锁定权重和激活的步长与零点 |
| ptq | lsq | 权重和激活的步长可训练，零点固定 |

PTQ 初始化使用 `xslim.torch.prepare` 和校准后的 `quantizer.initialize_qat`。有 BN 时先冻结统计量。只接受已校准的 XSlim 静态量化观察器图，不能传入已经转换的 ONNX。重复初始化或遗漏校准会报错。详见 [训练顺序](examples_zh.md#torchao)。

### Torch 低位宽配置

`XSlimQuantizer(weight_bits=4, activation_bits=8)` 选择 W4A8。两个参数都设为 4 得到 W4A4，默认值均为 8。只接受这三种组合。W4 的 PTQ 用 `is_qat=False`，QAT 要求 `is_qat=True, qparam_init="ptq"`，更新方式为 `frozen` 或 `lsq`。不支持 W4 的 EMA 路线。以 `xslim torch capabilities --json` 的 `result.precisions` 查询各精度允许的训练策略，不改变 ONNX JSON 路线。

权重为逐输出通道对称量化，计算层激活输入为逐张量仿射量化。INT4 使用有符号范围 [-8, 7]，激活直方图按 16 个目标码计算，INT8 使用 [-128, 127]。LSQ 每个步长的梯度缩放分母为 sqrt(N × qmax)，其中 INT4 用 7、INT8 用 127。W4 保持计算层输出为浮点，直到下一个需要量化的输入边，避免在有界激活之前额外舍入。显式排除模块的语义不变。

<a id="v3"></a>
## 迁移到 v3 精度策略

使用 [ONNX 入口与迁移工具](frontends_zh.md) 读取旧配置或生成 V3 文件。直接读取 v2 保留原计划格式。旧版 `--dynq` 和 `--fp16` 仍走整图后端。精确复现历史环境请保留原 2.x 依赖。

新配置使用 `schema_version: 3` 和 [精度策略](../src/xslim/precision-policy-v3.schema.json)，顶层字段和相对路径解析沿用 v2。去掉 `int8_mode`，将裸 `int8` 换成命名 profile。内置 `fp32`、`fp16` 和 `preserve`。后者保留原操作及端口类型。锁定 FP32 无法消除上游的舍入误差。

| profile 模式 | 适用算子 | 参数 |
|---|---|---|
| `dynamic_int8` | B 为 FP32 常量矩阵且逻辑 K ≤ 66311 的 MatMul 或 Gemm | 运行时按张量或逐 Token 量化 UINT8 激活，对称 INT8 权重 |
| `weight_only_int8` | Conv、Gemm、二维权重 MatMul、无分组 ConvTranspose | INT8 常量经标准 DQ 恢复，浮点计算 |
| `static_int8` | PPQ 计算区域、整数域传播与浮点算子边界 QDQ | 激活、权重、偏置和校准，按算子校验 |

动态 profile 的 `activation.granularity` 可选 `per_tensor`（默认）或 `per_token`，不接受静态校准或偏置量化选项。仅权重 profile 只接受 `weight` 选项。默认 `dtype` 为 `int8`、`symmetric` 为 true、`granularity` 为 `per_channel`，按存储布局的输出通道量化。改为 `per_tensor` 可使用标量尺度。可覆盖权重不能当常量冻结。静态选项省略时沿用 PPQ 默认策略。

规则绑定原图。节点 ID 和唯一名称优先，其次为子图、结构条件、算子类型。所有命中规则的 `allowed` 按 profile 名取交集，锁定规则始终参与决策。规则冲突、空匹配、显式选择不支持时均报错。仅默认策略能按 `fallback` 顺序回退。存在已选静态区域时才读取校准样本。`reference` 使用浮点基线，`progressive` 使用已转换前驱和旁路的实际输出。

默认使用标准浮点图。局部函数和私有域可显式保留，动态及仅权重 INT8 支持外置大模型，具体限制见[部署边界](frontends_zh.md)。`xslim.make_onnx_model` 新建图默认使用 26。v3 处理已有图时保留源 opset，使用 INT8 时至少为 13。`model_parameters.opset` 指定精确版本，ORT 1.31.1 的目标上限为 26，IR 上限为 13。预览版本须显式请求且能够完成转换，默认不降级。直接调用旧转换函数时默认实参仍为 24，v2 沿用原版本规则。

### 3.0 动态策略迁移

符合条件的 Gemm 会命中 `dynamic_int8`，包括由默认策略选中的节点。若要保持此前的仅权重分类头，请显式将该 Gemm 绑定到 `weight_only_int8`。v2 动态策略仍限 MatMul，旧 level 3 沿用 ORT 适配器。升级后请新建 v3 工作区，确保计划与构建摘要包含新的覆盖范围与激活粒度。

Gemm 先执行 `transA` 再统计激活，`transB` 离线并入权重布局，有限的 `alpha`、`beta` 以及可选广播输入 C 在 FP32 中处理。逐 Token 模式按最后一维 K 对每个逻辑行独立统计。[B, S, K] 的尺度形状为 [B, S, 1]，[M, K] 为 [M, 1]。权重粒度单独设置。为保留空序列维度，实际选用逐 Token 时最低 opset 为 14。不指定目标时会按需自动升级，显式指定低版本则报错。其他 INT8 策略仍最低为 13。

## 安装检查与部署验证

`xslim --version` 与 `xslim.__version__` 使用同一版本号。`xslim capabilities --json` 的 `result.runtime` 列出 Python、架构、ONNX、ORT 和可用执行提供者。插件注册前的列表无法证明目标设备可用。原生前端用 `xslim torch capabilities --json` 检查。`available` 表示 PT2E 准备能力，`onnx_export_available` 还会检查导出依赖。探测通过不保证每个模型都能转换。

独立的 `plan` 和 `quantize` 对 v2/v3 支持相同的 `--opset N` 参数，单次覆盖 `model_parameters.opset`。配置中的相对路径仍以配置文件所在目录为准。版本化转换会阻止输出模型、计划和报告覆盖输入配置、原图及其引用的初始化器文件。

| `xslim validate` 参数 | 行为 |
|---|---|
| `-i`、`--input` | 必填的 ONNX 文件。外部权重需保留在图中声明的相对位置。 |
| `--sample PATH` | 支持重复传入预处理样本。单输入可用 NPY，多输入用键名与运行时输入完全一致的 NPZ。数组应非空、数值有限，且类型和形状匹配。 |
| `--optimization-level` | 支持 `disabled`、`basic`、`extended` 和默认的 `all`，使用 XSlim 会话设置。 |
| `--ep-lib PATH` | 注册 SpacemiT 默认后端，须提供至少一个样本。每种输入形状都需要 EP 执行证据。 |
| `--cpu-fallback` | 默认 `report` 记录 EP 和 CPU 执行事件。`forbid` 需指定 EP 库，并且禁止 CPU 回退。 |

命令先检查 ONNX 结构并创建 ORT 会话，再逐个执行样本并检查输出张量。`model_sha256` 仅覆盖 ONNX 文件。若 `external_data` 为 true，请另行记录外部权重的摘要。无样本时 `inference` 为 `not_run`。EP 分区按每种形状抽取一个样本。`task_accuracy` 和 `runtime_precision` 始终标为未验证。JSON 协议中，参数、图或样本错误返回 2，缺少 EP 输入返回 3，会话、推理或分区验证失败返回 5。查看首条错误码可定位失败阶段。

## AutoQuant 参数

`xslim autotune` 需要指定 `--goal FILE`（以目标版本 2 新建工作区）或 `--workspace DIR`（已有工作区），二选一。目标文件必须包含 `performance.warmup`、`iterations` 和 `repeats`。可以通过 `performance.constraints.max_p50_ms` 或 `max_p95_ms` 限制每种形状的延迟。详见[搜索和验收](agent_workflow_zh.md#autoquant)。

| 选项 | 含义 |
|---|---|
| `-c FILE` | 可选 V3 初始策略。默认使用当前计划，或采用 FP32 初始方案和目标授权的 profile。初始方案始终参与比较。 |
| `--profiles LIST` | 逗号分隔的候选项。默认使用初始策略中的具名 profile、FP32 和 FP16。具名 profile 必须在策略中定义并获目标授权。 |
| `--groups LIST` | 逗号分隔的计划组 ID。默认搜索全部可编辑组。 |
| `--max-trials N` | 累计候选上限，正整数，默认 12。工作区预算同时生效。 |
| `--max-model-bytes N` | 可选的 ONNX 文件字节数上限，正整数。 |
| `--ep-lib FILE` | 在指定 EP 上调优和测量。省略时使用 CPU 做诊断。 |
| `--finalize` | 必须指定 EP。冻结满足条件且 P50 最低的候选，执行独立验收。 |
| `-o DIR` | 仅与 `--finalize` 配合使用。验收通过后导出到工作区外的新目录。 |

自动生成的静态配置采用 `inputs.calibration`，CPU minmax，batch 为 1，最多 128 步，`finetune_level=0`。输入使用预处理好的 NPY，多输入使用带名称的 NPZ。自定义校准需显式传入策略。每次未命中缓存的转换扣一次完整转换预算。每个进入评测的候选扣一次本地或设备试验预算，精度未通过而跳过计时的也计入。为最终验收预留一次完整转换和一次设备试验。工作区内 `autotune.json` 保留给搜索报告。

### 静态量化域传播

`quantization_parameters.propagate_domains` 默认 `false`，取 `true` 时启用全部三种改写，也可以用非空数组独立指定 `relu`、`relu6`、`residual`，例如 `["relu6","residual"]`。重复项、未知名称和空数组会被拒绝。仅扩展 V3 静态 INT8 策略可以启用。v2 和 `operator_set=v2` 配置不接受此字段。开关组合参与计划和冻结产物的身份校验。图改写之前的区域校准结果可复用，渐进校准仍按实际输入判断是否需要重算。详见[静态区域](static_region_zh.md)。

在 AutoQuant 中，`--search-domains` 搜索全部三种决策，也可用逗号分隔要搜索的名称，其他选项沿用初始设置。Python 对应参数为 `search_domains=True` 或名称序列。省略参数时维持原有固定行为。该搜索作用于整张图，不能与 `--groups` 同用。已有锁和 profile 边界仍然生效。详见[搜索顺序](agent_workflow_zh.md#domain-search)。

### AutoQuant 可选复选参数

| CLI | `xslim.onnx.autotune` | 含义 |
|---|---|---|
| `--latency-tolerance 0.01` | `latency_tolerance=0.01` | P50 相对容差，范围 [0, 1]。0.01 表示 1%，显式指定 0 仅允许延迟完全相同。 |
| `--initial-samples 64` | `initial_samples=64` | 正整数，不超过调优文件数。开启分类 Top-1 自适应扩样，省略容差时默认 1%。 |

两项均省略时保持原行为，使用完整调优集并选最低 P50。只设容差时仍用全量调优集，支持原有全部指标。扩样要求每份 NPY 或命名 NPZ 仅含一条分类样本，调优文件总数就是扩样上限。体积和 P95 等约束仍须满足。详见[复选机制](agent_workflow_zh.md#adaptive)。
