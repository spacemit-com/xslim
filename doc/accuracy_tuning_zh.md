# 量化模型精度调优指南

中文 | [English](accuracy_tuning.md)

本文介绍在使用 XSlim 进行模型量化时，如何系统地排查和提升量化后的模型精度。

---

## 目录

1. [量化方案选择](#1-量化方案选择)
2. [调优流程概览](#2-调优流程概览)
3. [第一步：检查输入预处理](#3-第一步检查输入预处理)
4. [第二步：调整校准数据集数量](#4-第二步调整校准数据集数量)
5. [第三步：调整 precision_level 与 finetune_level](#5-第三步调整-precision_level-与-finetune_level)
6. [第四步：解读 Graphwise Analysis 报告](#6-第四步解读-graphwise-analysis-报告)
7. [第五步：基于分析结果进行定向调优](#7-第五步基于分析结果进行定向调优)
8. [常见问题与速查表](#8-常见问题与速查表)

---

## 1. 量化方案选择

XSlim 支持以下量化方案，推荐按以下优先级依次尝试：

| 优先级 | 方案 | `precision_level` | 说明 |
|:---:|---|:---:|---|
| 1 | **静态 INT8 量化** | `0`–`2` | 权重与激活值均静态量化，压缩率最高，推理速度最快。**首选方案。** |
| 2 | **动态量化** | `3` | 权重静态量化，激活值在运行时量化。无需校准数据，适合激活值分布不稳定的模型（如某些 NLP 模型）。 |
| 3 | **FP16 转换** | `4` | 所有浮点算子转为 FP16，无需校准数据。精度损失最小，但压缩率和推理加速低于 INT8。 |

> **建议：** 优先充分调优静态 INT8 量化。仅当 INT8 精度无法满足需求时，再考虑动态量化或 FP16。

### 快速对比

| 方案 | 需要校准数据 | 精度损失风险 | 推理加速 | 典型适用场景 |
|---|:---:|:---:|:---:|---|
| 静态 INT8 | ✅ 需要 | 中 | ⭐⭐⭐⭐ | 图像分类、目标检测、大多数 CNN |
| 动态量化 | ❌ 不需要 | 低–中 | ⭐⭐⭐ | LSTM、部分 Transformer |
| FP16 | ❌ 不需要 | 极低 | ⭐⭐ | 精度敏感、无法提供校准数据 |

---

## 2. 调优流程概览

```
准备模型与校准数据
        │
        ▼
  [步骤 1] 检查输入预处理
        │ 预处理与推理一致？
        ▼
  [步骤 2] 校准数据集数量是否充足？
        │
        ▼
  [步骤 3] 调整 precision_level / finetune_level
        │
        ▼
  [步骤 4] 开启 analysis_enable，解读 Graphwise 报告
        │ 发现高误差层？
        ▼
  [步骤 5] 用 custom_setting 对问题层定向调优
        │
        ▼
      精度满足要求？ ──是──▶ 完成
              │
             否
              ▼
        尝试更高 precision_level 或切换方案
```

---

## 3. 第一步：检查输入预处理

**输入预处理不一致是量化精度损失最常见的原因之一。** 校准时的预处理必须与模型在实际推理时所接受的输入完全一致，否则校准出的量化参数将无法反映真实的激活值分布，导致精度大幅下降。

### 必查项

| 检查项 | 说明 |
|---|---|
| **数值范围** | 校准数据的像素值范围（如 `[0, 255]` 还是 `[0.0, 1.0]`）必须与模型训练时一致 |
| **归一化参数** | `mean_value` 和 `std_value` 必须与训练时的归一化参数完全匹配 |
| **颜色通道顺序** | `color_format` 必须与模型训练时一致（OpenCV 默认读取为 BGR；PyTorch 通常使用 RGB） |
| **图像缩放策略** | 缩放方式（如 `INTER_AREA` 还是 `INTER_LINEAR`）、裁剪位置（center crop vs. resize）必须与训练时一致 |
| **数据类型** | 通常为 `float32`；`int64` 等整型输入（NLP 模型的 token id 等）无需归一化 |

### 内置预处理预设

| `preprocess_file` 值 | 说明 |
|---|---|
| `"PT_IMAGENET"` | PyTorch 风格 ImageNet 预处理：resize(256) → center-crop(224) → normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) |
| `"IMAGENET"` | 标准 ImageNet 预处理（BGR 通道，适用于 Caffe 等框架） |
| `"path/to/script.py:function_name"` | 用户自定义预处理函数（见[自定义预处理](configuration_zh.md#自定义预处理)） |

> **提示：** 若模型来自 PyTorch 并使用 `torchvision.transforms`，`"PT_IMAGENET"` 通常是正确选择。若来自其他框架，请使用自定义预处理函数并仔细核对参数。

### 常见错误示例

```json
// ❌ 错误：训练时用 RGB，校准时用 BGR（默认）
"color_format": "bgr"

// ✅ 正确：与训练保持一致
"color_format": "rgb"
```

```json
// ❌ 错误：均值写成了 0-1 范围，但图像已缩放到 0-255
"mean_value": [0.485, 0.456, 0.406],
"std_value": [0.229, 0.224, 0.225]

// ✅ 正确：均值与输入数值范围一致（0-255 像素）
"mean_value": [123.675, 116.28, 103.53],
"std_value": [58.395, 57.12, 57.375]
```

---

## 4. 第二步：调整校准数据集数量

校准数据集的数量直接影响激活值范围统计的质量，进而影响量化精度。

### 数量建议

| 场景 | 推荐数量（图片张数） | `calibration_step` 参考值（batch_size=1） |
|---|:---:|:---:|
| 快速验证 | 50–100 | 50–100 |
| 一般场景（CNN、分类） | 100–500 | 100–500 |
| 复杂模型（Transformer、检测） | 500–1000 | 500–1000 |
| 精度要求极高 | ≥ 1000 | ≥ 1000 |

> **注意：** `calibration_step` 为 dataloader 的 batch 迭代次数，实际样本数约为 `calibration_step × batch_size`。默认值为 `500`。

### 校准数据的质量要求

- **多样性**：校准数据应覆盖模型实际推理时的典型输入分布，而非只包含单一类别或场景。
- **代表性**：从验证集或测试集中随机采样，避免使用训练数据中的重复样本。
- **真实性**：校准数据应尽量接近真实部署场景的数据，例如实际采集的图片而非合成图片。

### 数量不足的典型症状

- 精度在不同运行之间波动较大（校准数据随机性导致）
- Graphwise 报告中部分层的 `F.Hist` 分布极度不均匀（仅有少数 bin 有值）

---

## 5. 第三步：调整 precision_level 与 finetune_level

确认预处理正确、校准数据充足后，通过调整这两个参数可以系统性地提升精度。

### `precision_level`（精度级别）

| 级别 | 量化策略 | 适用场景 |
|:---:|---|---|
| `0` | 全 INT8（默认） | 大多数 CNN（ResNet、MobileNet、EfficientNet 等） |
| `1` | 部分 INT8，少量敏感层保持高精度 | 一般 Transformer 模型、含 Attention 的模型 |
| `2` | 部分 INT8，更多层保持高精度 | 精度敏感模型、复杂 Transformer |
| `3` | 动态量化 | 激活值分布变化大的模型，无校准数据场景 |
| `4` | FP16 | 对精度极为敏感，或完全无法提供校准数据 |

**调优建议：**
1. 从 `precision_level: 0` 开始；
2. 若精度不足，尝试 `precision_level: 1`；
3. 仍不足，尝试 `precision_level: 2`；
4. INT8 方案不可接受时，考虑 `precision_level: 3`（动态）或 `4`（FP16）。

### `finetune_level`（微调级别）

| 级别 | 行为 | 耗时 | 适用场景 |
|:---:|---|:---:|---|
| `0` | 不进行量化参数调整 | 最短 | 快速验证、精度要求宽松 |
| `1` | 轻量级静态量化参数校准（默认） | 短 | 大多数场景的默认选择 |
| `2` | 逐块量化参数校准 | 中 | 精度敏感模型、Transformer |
| `3` | 更激进的逐块校准 | 长 | 对精度要求极高的场景 |

**调优建议：**
- 一般模型：使用默认的 `finetune_level: 1`；
- Transformer / NLP 模型：推荐 `finetune_level: 2`；
- 精度要求极高时：尝试 `finetune_level: 3`（注意耗时显著增加）。

### 推荐组合

| 模型类型 | 推荐配置 |
|---|---|
| CNN 图像分类（ResNet、MobileNet 等） | `precision_level: 0`, `finetune_level: 1` |
| 目标检测（YOLO、SSD 等） | `precision_level: 1`, `finetune_level: 2` |
| Transformer / BERT / ViT | `precision_level: 1` 或 `2`, `finetune_level: 2` |
| LSTM / RNN | `precision_level: 3`（动态量化） |
| 精度极敏感（无法接受任何精度损失） | `precision_level: 4`（FP16） |

> **YOLO 提示：** 对 Ultralytics 风格导出的 YOLO ONNX，建议先用 `precision_level: 1`、`finetune_level: 2` 起步。XSlim 现在会优先尝试把受支持的 decode 分支融合成 `spacemit_functions.YoloDecode`；如果导出图仍保留 concat 密集后处理，或融合未触发，再继续参考下方[方法六](#方法六使用-truncate_var_names-截断-yolo-后处理) 作为回退方案。

---

## 6. 第四步：解读 Graphwise Analysis 报告

XSlim 量化完成后默认会自动运行 Graphwise Analysis（由 `analysis_enable: true` 控制），并将报告输出到工作目录，文件名为 `<output_prefix>_report.md`。

### 报告结构

报告为 Markdown 表格，**按量化误差从高到低排序**，每行对应一个算子的一个 Tensor（输入或输出）：

| 列名 | 含义 | 健康参考值 |
|---|---|:---:|
| `Op` | 算子名称与类型，格式为 `算子名[算子类型]` | — |
| `Var` | Tensor 名称（`[Constant]` 标注表示权重参数） | — |
| `SNR` | 信噪比（量化噪声 / 信号，越低越好）。**红色标注（> 0.1）表示误差偏高** | `< 0.1` |
| `MSE` | 均方误差（越低越好） | 越小越好 |
| `Cosine` | 余弦相似度（量化值与浮点值的方向一致性，越高越好）。**红色标注（< 0.99）表示相似度偏低** | `> 0.99` |
| `Q.MinMax` | 量化后 Tensor 的最小值、最大值 | — |
| `F.MinMax` | 浮点（原始）Tensor 的最小值、最大值 | — |
| `F.Hist` | 浮点值的分布直方图（32 个 bin，用逗号分隔的计数） | — |

### 关键指标解读

#### SNR（信噪比）

SNR = 量化误差的能量 / 原始信号的能量。**SNR 越高，该 Tensor 的量化误差越大。**

- `SNR < 0.01`：量化误差极小，无需关注；
- `0.01 ≤ SNR < 0.1`：误差在可接受范围内；
- `SNR ≥ 0.1`（报告中标红）：误差较高，该算子是重点调优对象。

#### Cosine 相似度

衡量量化值与浮点值在方向上的一致性。

- `Cosine > 0.999`：方向高度一致，量化质量好；
- `0.99 ≤ Cosine ≤ 0.999`：轻微偏差；
- `Cosine < 0.99`（报告中标红）：方向偏差明显，该算子需要重点关注。

#### F.MinMax 与 Q.MinMax

- 若两者相差悬殊（如浮点范围 `[-100, 100]`，量化范围 `[-5, 5]`），说明存在**范围截断**，可能导致精度损失；
- 可尝试调整 `calibration_type`（如换用 `minmax`）或调整 `max_percentile`（如从 `0.9999` 调高至 `0.99999`）。

#### F.Hist（分布直方图）

- 若直方图严重不均匀（大量数据集中在少数几个 bin），说明激活值分布存在大量异常值，建议使用 `percentile` 校准类型并适当调低 `max_percentile`；
- 若直方图过于稀疏（许多 bin 为 0），可能是校准数据不足，应增加 `calibration_step`。

### 报告示例解读

```markdown
| Op | Var | SNR | MSE | Cosine | Q.MinMax | F.MinMax | F.Hist |
|---|---|---|---|---|---|---|---|
| /model/layer4/conv[Conv] | /layer4/conv/output | <font color="red">0.1523</font> | 0.0312 | <font color="red">0.9743</font> | -3.21, 3.18 | -15.32, 12.87 | 0,0,2,8,45,... |
| /model/layer1/conv[Conv] | /layer1/conv/output | 0.0045 | 0.0003 | 0.9998 | -1.02, 1.05 | -1.05, 1.08 | 3,12,55,... |
```

上例说明：
- `layer4/conv` 的 SNR 为 `0.1523`（标红），Cosine 为 `0.9743`（标红），**是精度损失的主要来源**；
- `layer4/conv` 的浮点范围 `[-15.32, 12.87]` 远大于量化范围 `[-3.21, 3.18]`，说明存在严重的范围截断；
- `layer1/conv` 的各项指标均正常，无需处理。

---

## 7. 第五步：基于分析结果进行定向调优

通过 Graphwise 报告定位到高误差算子后，可使用以下方法进行定向调优。

### 方法一：提升局部精度（`custom_setting`）

对报告中 SNR/Cosine 异常的算子所在子图，提升其 `precision_level`：

```json
"quantization_parameters": {
    "precision_level": 0,
    "custom_setting": [
        {
            "input_names": ["problem_layer_input_tensor"],
            "output_names": ["problem_layer_output_tensor"],
            "precision_level": 2
        }
    ]
}
```

> **提示：** 使用 [Netron](https://netron.app) 打开 ONNX 模型，找到问题算子的输入/输出 Tensor 名称。

### 方法二：调整校准类型（`calibration_type` / `max_percentile`）

当报告显示 F.MinMax 与 Q.MinMax 差距大（范围截断）时：

- 若激活分布有异常值（F.Hist 呈长尾分布），使用 `percentile` 并适当降低 `max_percentile`：

```json
"calibration_parameters": {
    "calibration_type": "percentile"
},
"quantization_parameters": {
    "max_percentile": 0.9995
}
```

- 若激活分布接近均匀或正态，可尝试 `minmax`：

```json
"calibration_parameters": {
    "calibration_type": "minmax"
}
```

也可以通过 `custom_setting` 仅对问题子图使用不同的校准策略：

```json
"quantization_parameters": {
    "custom_setting": [
        {
            "input_names": ["problem_layer_input"],
            "output_names": ["problem_layer_output"],
            "calibration_type": "percentile",
            "max_percentile": 0.9995
        }
    ]
}
```

### 方法三：排除敏感算子（`ignore_op_types` / `ignore_op_names`）

当某类算子（如 `Softmax`、`LayerNormalization`）在报告中一致出现高误差，可将其排除在量化范围之外：

```json
"quantization_parameters": {
    "ignore_op_types": ["Softmax", "LayerNormalization"]
}
```

或排除特定名称的算子：

```json
"quantization_parameters": {
    "ignore_op_names": ["/model/encoder/layer.0/attention/MatMul"]
}
```

### 方法四：提升 finetune_level

当报告中多个层出现中等程度的误差（`0.01 < SNR < 0.1`）但没有特别突出的问题层时，提升 `finetune_level` 往往能整体改善精度：

```json
"quantization_parameters": {
    "finetune_level": 2
}
```

### 方法五：优先使用自动 `YoloDecode` 融合

对于受支持的 YOLO 导出模型，XSlim 可以把 decode 密集的后处理子图替换为单个 `spacemit_functions.YoloDecode` 节点，并在模型中保留对应的 ONNX `FunctionProto`。这已经成为优先方案，因为它既能保留单模型图内的后处理，又能避开 bbox / cls 宽范围 `Concat` 常见带来的量化精度损失。

推荐起步配置：

```json
"quantization_parameters": {
    "precision_level": 1,
    "finetune_level": 2
}
```

可按以下方式确认融合是否触发：

1. 用 Netron 打开精简后或量化后的模型。
2. 检查大段 decode 子图是否已经被 `spacemit_functions.YoloDecode` 替代。
3. 确认导出模型里带有 `spacemit_functions` import，以及对应的 ONNX `FunctionProto` 定义。
4. 如果后处理仍然展开为原先的 concat 密集图，再继续使用方法六。

该融合主要覆盖常见的 YOLO decode 结构，包括直接 decode 分支，以及先拆分 bbox / cls 再重新组合的导出形态。若导出器插入了额外插件、不同的 reshape 顺序或完全不同的 decode 流程，XSlim 可能无法命中模式，此时截断仍是更稳妥的回退方案。

### 方法六：使用 `truncate_var_names` 截断 YOLO 后处理

当自动 `spacemit_functions.YoloDecode` 融合没有触发时，YOLO 模型通常还需要一个额外的回退专项检查：很多检测头导出的后处理子图里，会把 bbox 分支和 conf / cls 分支通过 `Concat` 合并。这两类 Tensor 的量化 scale 往往相差很大，如果强行共用同一套 INT8 动态范围，哪怕主干网络量化正常，也可能导致检测精度明显下降。

这个现象在 [Ultralytics](https://github.com/ultralytics/ultralytics) 导出的 ONNX 模型中比较常见。例如部分 YOLOv8 导出模型会在 `/model.22/...` 这组 Tensor 附近进入后处理路径。此时更稳妥的做法，是在进入后处理 `Concat` 之前使用 `truncate_var_names` 把图截断，让 XSlim 只量化主干和检测头预测部分，后处理保持浮点执行。

```json
"quantization_parameters": {
    "precision_level": 1,
    "finetune_level": 2,
    "truncate_var_names": [
        "/model.22/Reshape_output_0",
        "/model.22/Reshape_1_output_0",
        "/model.22/Reshape_2_output_0"
    ]
}
```

针对 Ultralytics YOLO ONNX 的推荐调优流程：

1. 从 Ultralytics 导出 ONNX 后，用 Netron 打开模型。
2. 找到检测头输出、且尚未进入 decode / concat 密集后处理的 Tensor。
3. 将这些 Tensor 名称填入 `truncate_var_names`，把图切成“预测网络”和“后处理网络”两段。
4. 以 `precision_level: 1`、`finetune_level: 2` 重新量化，再检查截断前子图的 Graphwise 报告。
5. 如果截断前仍有局部热点，再结合 `custom_setting` 做定向调优，但尽量不要把 concat 密集的 YOLO 后处理重新纳入量化区域。

> **提示：** 不同 YOLO 版本、不同导出参数下 Tensor 名称会变化。`"/model.22/..."` 只是 Ultralytics 模型里的常见起点，最终仍应以你自己的 ONNX 图为准。如果输出模型里已经存在融合后的 `spacemit_functions.YoloDecode` 节点，通常就不需要再使用 `truncate_var_names`。

### 综合调优示例

以下配置结合了上述多种方法，适用于精度要求较高的 CNN 模型：

```json
{
    "model_parameters": {
        "onnx_model": "models/my_model.onnx",
        "working_dir": "./output"
    },
    "calibration_parameters": {
        "calibration_step": 500,
        "calibration_type": "percentile",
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
        "precision_level": 0,
        "finetune_level": 2,
        "max_percentile": 0.9999,
        "analysis_enable": true,
        "ignore_op_types": ["Softmax"],
        "custom_setting": [
            {
                "input_names": ["problem_layer_input"],
                "output_names": ["problem_layer_output"],
                "precision_level": 2,
                "calibration_type": "minmax"
            }
        ]
    }
}
```

---

## 8. 常见问题与速查表

### 精度问题速查

| 现象 | 可能原因 | 建议操作 |
|---|---|---|
| 量化后精度大幅下降（>5%） | 预处理不一致 | 仔细核查 `mean_value`、`std_value`、`color_format` 是否与训练一致 |
| 量化后精度小幅下降（1–5%） | 校准数据不足或分布不均 | 增加 `calibration_step`，确保数据多样性 |
| 量化后精度小幅下降 | `precision_level` 过低 | 尝试 `precision_level: 1` 或 `2` |
| 量化后精度小幅下降 | 校准范围不准 | 尝试 `calibration_type: "percentile"` 或 `"kl"` |
| YOLO 在 decode / 后处理附近精度明显下降 | decode 路径没有融合成功，或 bbox 与 conf 分支仍共享宽范围 concat | 先确认是否已经生成 `spacemit_functions.YoloDecode`；若没有，再用 `truncate_var_names` 截断后处理，让 YOLO 后处理保留浮点 |
| 静态 INT8 在校准前失败并提示 `QuantizeLinear` / `DequantizeLinear` | 输入模型已经是量化模型 | 使用原始浮点 ONNX 模型；不要对已经量化过的模型再次执行静态 INT8 |
| 图加载或分析阶段在某个 ONNX 算子处失败 | 导出模型使用了当前执行器或 socket 覆盖范围之外的算子 | 优先重新导出或精简模型；必要时围绕受影响区域使用 `ignore_op_types`、`ignore_op_names` 或 `custom_setting` |
| Graphwise 报告中某层 SNR 极高 | 该层激活值范围异常 | 对该子图使用 `custom_setting`，尝试 `precision_level: 2` 或 `minmax` 校准 |
| Graphwise 报告中多层 Cosine < 0.99 | 全局量化误差较高 | 提升 `finetune_level` 至 `2` 或 `3` |
| INT8 精度无论如何都无法满足需求 | 模型对量化极为敏感 | 使用 `precision_level: 3`（动态量化）或 `4`（FP16） |

### 参数选择速查

| 目标 | 推荐设置 |
|---|---|
| 最大压缩率 | `precision_level: 0`, `finetune_level: 1` |
| 最佳 INT8 精度 | `precision_level: 2`, `finetune_level: 3`, `calibration_step: 1000` |
| Transformer 模型 INT8 | `precision_level: 1`, `finetune_level: 2`, `calibration_type: "default"` |
| 无校准数据 | `precision_level: 3`（动态）或 `precision_level: 4`（FP16） |
| 最快调优速度 | `precision_level: 0`, `finetune_level: 0`, `calibration_step: 100` |

### 2.1.0 算子兼容性说明

- 静态 INT8 会在输入模型已经包含 `QuantizeLinear` 或 `DequantizeLinear` 时提前停止，避免误对模型重复量化。
- Graphwise Analysis 与校准阶段支持更多现代 ONNX 导出形态，包括 opset-24 `Pad`、规约算子的标量 Tensor 输入、通过输入 Tensor 传入 axes、`GreaterOrEqual`、`LessOrEqual`、`Xor`，以及 `Celu`、`Hardmax`、`Mish`、`Softsign`、`ThresholdedRelu`、`IsInf`、`IsNaN` 等常见激活/一元算子。
- 若仍遇到不支持的算子，请优先尝试以更标准的 ONNX 图重新导出或精简模型；只有当该区域不影响量化关键路径时，再使用定向排除或子图精度覆盖。

---

## 参考文档

- [配置参考](configuration_zh.md) — 所有 JSON 配置字段的完整说明
- [使用示例](examples_zh.md) — 常见量化场景的分步示例

## v2 实验

优先使用标签和任务指标。无标签时用真实样本对比 FP32，并注明业务精度未验证。先定位上游扰动和本层误差，再对敏感组做权重、激活和输出归因。使用 [Tensor、Operator 和 Block 对照](calibration_v2_zh.md)筛选候选，在同一父计划上验证恢复收益。最终留出集不参与搜索。参阅[验收协议](evaluator_v2_zh.md)和[本地经验库](knowledge_zh.md)。

## 原生 Torch QAT 对照

用完全相同的校准输入、训练起点、批次顺序、优化器和独立验证集比较 `frozen` 与 `lsq`。冻结的是量化步长，模型参数在两条路径都参与更新。INT8 LSQ 的 scale 梯度乘以 `1/sqrt(N*127)`，N 对激活是当前张量的元素个数，对权重是单个输出通道的元素个数。使用浮点正步长，非正值在下一次使用前投影到正数。激活和权重的零点保持固定。检查 `calculate_qparams()` 和导出图中的真实 scale，原始观察器只保留校准统计。短程训练时激活的梯度可能很小，建议分别报告权重和激活的更新数，不要只比较单次训练损失。

### W4 部署验证

在每条目标边核对实际代码范围和导出类型，特别要用超出校准范围的输入验证 A4 的饱和。先比较伪量化、转换后的 PT2E 和 ORT。若精度接近随机，检查首层、深度卷积、激活截断、梯度是否为零以及分类输出并列数。16 步微调不足以代表收敛效果。若尝试保留敏感层浮点，需单列为混合精度实验。

## 对比 v3 策略

固定浮点源模型、opset、任务样本、预处理、形状、批次边界和 ORT 选项。动态 MatMul 和 Gemm 的逐张量模式每次统计整张输入，改变组批可能影响结果。逐 Token 模式按逻辑行独立统计。仅权重 DQ 保持浮点激活计算。归因前核对各模式覆盖和实际优化算子。从 3.0 开始，v3 能直接对 Gemm 分类头做动态量化。请使用同一源图并确认两种方案覆盖相同的投影。

静态区域接收已量化前缀时，可以对照参考和渐进校准。独立验证集不参与校准或 profile 搜索。请在未改动的部署图上确认分区，增加累加器观测输出可能使融合失效。输出有限、CPU 回退或 EP 接管均无法证明内核精度。固定线程与预热，交替多轮测量 P50、P95。

### 在 x86 上核对 INT8 点积

部分不支持 VNNI 的 x86 CPU 在计算 U8 × S8 时会对中间的成对乘积和做饱和处理，即使最终结果能用 INT32 表示，也可能出现偏差。请用相同输入与独立参考结果对照。在 ORT 1.31.1 中，可以单独建立 CPU 会话并将 `session.x64quantprecision` 设为 `1`，再次检查模型加载和输出。该改写可能与共享权重的初始化器冲突。XSlim 保留运行时默认值，请随结果记录实际会话选项。

### 解读逐层分析

独立的 [ONNX 入口](frontends_zh.md) 可在 V3 静态转换后用最多 16 个校准批次自动生成报告。独立诊断可运行 `xslim analyze -i model.onnx -q q.onnx --report q.report.json --sample tuning.npy -o layers.md --json`。比较 MSE、余弦相似度、信噪比或范围直方图前，检查省略项、样本数和零参考情形。调整策略后用独立数据复测任务指标，并记录优化级别、执行提供程序和 CPU 回退。

逐 Tensor 的 DynamicQuantizeLinear 要求激活的正负跨度可以用 FP32 表示。正负极值都有限但结果出现非有限数时，可在 `granularity=per_tensor` 下尝试 `activation.safe_range=true`。额外缩放可能改变融合，需要复测精度和延迟。在 x86-64 上使用 `xslim validate --x64-quant-precision` 显式请求 ORT 精度选项。保留关闭该选项的对照，并验证共享权重和部署会话兼容性。

### AutoQuant

[自动搜索](agent_workflow_zh.md#autoquant)使用调优集判断候选是否过关。任务指标采用相对 FP32 的下降量，数值指标采用最差 NMSE 并逐输出检查阈值。声明精度上限时注意样本分辨率，例如 64 张图的 Top-1 错一张就差 1.5625 个百分点。比较不同策略时固定数据和计时参数，独立验证集只用于验收。没有任务标签时需注明业务精度未验证。

### 检查量化域传播

在调优集上单独对比 `propagate_domains` 开关。关注 ReLU6 之前的粗粒度舍入及残差分支重新量化带来的误差。两次实验使用相同校准样本、精度规则和 EP 会话。对照报告中的 `domain_propagation.actions` 与实际模型，分别记录任务精度、P50、P95 和 CPU 回退。最后用独立验证集验收。

### 自动比较量化域组合

各个组合使用相同的校准和调优样本。实测延迟最低的方案可能比另一个可行方案精度低。封存前查看 `best_accuracy`、`pareto` 和每次实际命中数。延迟接近时，用相同输入交错复测两份产物。不要根据留出集分数调整排名。

### 何时增加调优样本

AutoQuant 将其他入围者分别与当前最优方案逐张对照。设 `d` 为两者只有一方预测正确的样本数。若正确数领先不超过 `1.96 × sqrt(d)`，且数据和预算足够，则再扩一轮。零分歧且同分也会触发扩样。这是控制评测成本的启发式规则，多次观察和多候选比较时尤其不能把它当作置信保证。用完整个调优池后，候选的差异仍可能来自随机波动。应报告实际调优规模和指标分辨率，保留独立验证集。
