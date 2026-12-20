---
type: Diagnosis
title: 同一份 INT8 ONNX 在两个评测入口上的 AP 不同
description: 在改校准算法之前先固定 ORT 会话选项，特别是 WeightBiasQuantization。
tags: [ort, qdq, yolo, coco, session, bias]
status: draft
---

# 如何定位

先核对模型、输入、标签与后处理的内容摘要，随后在同一 ORT 版本、线程数和输入上比较原始输出。
若 FP32 一致而 QDQ 候选不同，逐项对照 `session.qdqisint8allowed`、
`optimization.disable_specified_optimizers` 和线程设置。先看首个数值偏差，再比较任务指标。

# 对照与限制

一次 XSlim 2.2.0 开发版实验中，YOLOv8n 混合模型摘要前缀 `89e99bc8c034` 在 ORT CPU 1.24.3 的同一张
640 输入上，相比基准会话，使用默认选项有 383632 个输出元素不同。仅对照排除 WeightBiasQuantization
后该输入的差异为零。68 张 COCO 调优图上的 bbox mAP50–95 从 44.1959 对齐至 44.6362。
单独调整 QDQ 许可与线程空转选项未消除该输入差异。基准采用与目标 EP 一致的 QDQ 优化约定。

该观察仅说明会话配置会影响可比性，不证明某个开关能提高其他模型的精度。运行库、后端或配置发生变化时
重新建立对照。保留 `session_config` 和运行库身份，禁止跨环境抄用旧测量。
