# 成对评测与本机 ORT 测量

[English](evaluator_v2.md)

`xslim.evaluator.evaluate_pair(source_path, candidate_path, goal, split="tuning", ep_lib=None)` 在 CPU 执行原始浮点参考，逐个用例比较候选模型。`measure(candidate_path, goal, ep_lib=None)` 在调优输入上计时。二者均返回可序列化为 JSON 的报告。Python 接口使用已解析的路径，CLI 工作区按目标文件所在目录解析。

## 输入数据

`inputs.tuning` 和 `inputs.validation` 指向 UTF-8 文件清单，每行一个已预处理的用例路径，按清单所在目录解析。单输入使用 `inputs.format=npy`，多输入使用 `npz`，归档中的键为模型全部输入名。保留完整形状、输入类型与批次维。重复的评测路径、空数组、非有限值、输出名称或顺序变化、输出形状或类型不一致均拒绝。数据指纹包含有序文件名、文件内容、格式、预处理 ID 和本次切分使用的标签。最终验证输入与调优和校准输入分离。

## 精度选择

数值评测中的 `nmse_comparable` 表示最差 NMSE 能否作为配对证据。即使跨越验收阈值，仍可记录有效的改善和退化。整数精确匹配失败、近零输出绝对误差超限或缺少可归一化的浮点测量时，该分数不参与自动经验提炼。验收仍逐个检查全部输出。

```json
{
  "kind": "numeric",
  "reference": "source_fp32_ort_cpu",
  "non_float": "exact",
  "aggregation": "all_cases_all_outputs",
  "outputs": [
    {"name": "scores", "dtype": "float32", "min_cosine": 0.999,
     "max_nmse": 0.001, "zero_atol": 0.00001}
  ]
}
```

逐个声明浮点输出的比较规则。每个文件作为一个用例，每项正常参考输出均需**同时**通过余弦和归一化平方误差门槛。参考绝对值最大值不超过 `zero_atol` 时，改为检查最大绝对差是否在该容差内。参考非零而候选零范数时，余弦条件不通过。整数、字符串和布尔值精确比较。`worst_nmse` 只汇总正常浮点比较，判定须读取 `passed` 和 `failed_outputs`。数值模式下业务精度未验证。

```json
{
  "kind": "task",
  "evaluator_id": "classification.top1",
  "metric": "top1",
  "unit": "fraction",
  "direction": "maximize",
  "max_drop": 0.005
}
```

分类评测要求单个浮点输出，形如 `[N, classes]`。`inputs.labels` 指向 UTF-8 JSON 文件，例如 `{"a.npy": 2, "b.npy": [1, 3]}`，按样本文件名为每一行提供从零开始的类别。文件名不可歧义。示例允许下降 0.5 个百分点。上述阈值仅供演示，须在试验开始前确定。

## COCO 检测

使用 `python -m pip install "xslim[coco]"` 安装可选依赖。要求参考与候选具有同样布局和类型的单个
YOLO 浮点输出，形状为 `[1,84,N]` 或 `[1,N,84]`。每个预测需给出已解码的中心坐标、宽、高（均为
输入图像像素单位），以及按 COCO 顺序排列的 80 项类别概率。暂不支持未解码检测头、额外的
objectness 列、已执行 NMS 的输出及布局无法区分的 N=84。

```json
{
  "inputs": {
    "format": "npy",
    "tuning": "data/tuning.txt",
    "validation": "data/validation.txt",
    "labels": "data/letterbox.json",
    "annotations": "data/instances.json",
    "preprocess_id": "letterbox-rgb114-v1"
  },
  "accuracy": {
    "kind": "task",
    "evaluator_id": "detection.coco_bbox",
    "metric": "bbox_mAP_50_95",
    "direction": "maximize",
    "unit": "fraction",
    "max_drop": 0.005,
    "conf": 0.001,
    "nms": 0.65,
    "max_det": 300
  }
}
```

每个样本提供一个已预处理的 float32 `[1,3,H,W]` NPY 文件。先用双线性插值等比例缩放，
居中并填充 114，转 RGB 后除以 255。`inputs.annotations` 指向包含完整 80 个类别 ID 的 COCO
实例标注。用 `inputs.labels` 将唯一 NPY 文件名映射到图像 ID 和
`[缩放系数, [左侧填充, 上侧填充], [原高, 原宽]]`。下例将 360 × 640 的原图填充为 640 × 640。

```json
{
  "case-7.npy": {"id": 7, "pre": [1.0, [0, 140], [360, 640]]}
}
```

评测器校验图像尺寸、缩放系数、填充量、图像 ID 及可选的 `tensor_sha256`（解码后张量按 C 顺序
排列的字节摘要）。当前切分的数据指纹覆盖所选图像记录、标注、类别映射、标签、后处理设置和
输入。每个切分须有非群体目标，拒绝重复图像 ID。

示例使用默认后处理参数。保留概率严格大于 `conf` 的所有类别，`conf` 范围为 [0, 1)。
候选上限为 30,000，按类别执行 NMS，`nms` 范围为 [0, 1]。每张图最多保留 `max_det` 项
（1–30,000）。去掉填充并还原至原图坐标，裁剪边界并去除退化框，COCO 框坐标保留三位小数，
分数保留六位小数。COCOeval 按官方默认评测上限计算 IoU 0.50–0.95 的 bbox AP。
`baseline`、`candidate` 和 `drop` 均以比例表示。`baseline_details` 和 `candidate_details`
另含 AP50、AP75 和检测框数量。单图无预测仍参与评测。整个切分的参考预测全空时报错，
候选预测全空时计零分并判为未通过。

## 设备证据

未提供 `ep_lib` 时在 CPU 执行候选模型。精度通过仅代表当前比较。CPU 计时报告始终为 `device_verified=false` 和 `passed=false`。运行目标 EP 要求本机有匹配的 SpacemiT 动态库并使用支持插件的 ORT。在干净进程中注册唯一设备，要求每种声明形状均有真实输入，且单独的 profiling 运行至少有一个实际由 SpacemiT 接管的节点。`target.cpu_fallback` 支持 `report` 与 `forbid`。节点接管证据不能证明内核计算精度，也不能验证设备别名。当前只在本机执行，不发起远程连接。

`performance` 支持单请求推理、`objective=min_p50_ms`、非负的 `warmup`、正整数 `iterations` 与 `repeats`，可选 `constraints.max_p50_ms` 和 `max_p95_ms`。独立的非 profiling 会话对每种形状执行，计时排除读取输入与预热。每轮计算 P50/P95，分桶取各轮同一分位数的中位数。所有桶都满足门槛才算满足约束。汇总以毫秒为单位，P50 为各桶 P50 的等权平均，P95 为各桶 P95 的最大值。样本数仅覆盖实际计时使用的用例。性能记录不能证明业务精度。


数值评测默认每个文件作为一个比较单元。含多个样本的输出应在各项输出规范中指定 `batch_axis`，例如 0，要求每个切片独立达标，防止高幅值样本掩盖其他样本的误差。`sample_count` 在数值模式仍表示文件数。

CPU 参考和候选与 EP 共用 QDQ 会话设置，显式关闭 WeightBiasQuantization。评测和测时返回 session_config。复用旧结果前核对这些设置及运行库。工作区还会按 COCO 图像 ID 检查留出集与其他有标注切分的重叠。
