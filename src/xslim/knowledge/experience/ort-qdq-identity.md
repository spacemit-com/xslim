---
type: Diagnosis
title: Different AP from the same INT8 ONNX in two evaluation paths
description: Check ORT session settings, especially WeightBiasQuantization, before recalibration.
tags: [ort, qdq, yolo, coco, session, bias]
status: draft
---

# Diagnosis

Check the model, inputs, labels and postprocessing digests. Compare raw outputs on the same ORT version,
thread count and sample. If FP32 agrees but QDQ differs, isolate `session.qdqisint8allowed`,
`optimization.disable_specified_optimizers` and threading options one at a time before comparing task scores.

# Evidence and limits

On one 640 input with a mixed YOLOv8n artifact (SHA-256 prefix `89e99bc8c034`), ORT CPU 1.24.3
default options differed from the reference session at 383632 output elements. Disabling only
WeightBiasQuantization removed the difference on that input. With aligned options the 68-image
COCO tuning bbox mAP50–95 matched the reference at 44.6362, versus 44.1959 with default options.
The QDQ permission and thread spinning switches alone did not resolve the discrepancy on the probe.
The benchmark used the target EP's QDQ optimization contract.

This observation concerns comparability. It provides no general accuracy guarantee. After a runtime,
backend or configuration change, repeat the controlled comparison and record `session_config` and
runtime identity alongside both measurements.
