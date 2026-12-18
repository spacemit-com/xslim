---
type: Optimization
title: Screen convolution weights when broad static INT8 degrades task quality
description: Compare FP16 and selected INT8 convolutions, scoring task quality, model size and target latency separately.
tags: [static_int8, conv-budget, fp16, yolo, mobilenet, letterbox, top1, coco]
status: draft
---

# When to try it

If broad static quantization loses accuracy or creates many regions and casts, keep FP32, FP16 and
the original static control. Use `base/conv-budget` to rank constant convolutions by weight element
count. Try a small prefix and increase coverage within budget. Record actual nodes, Q/DQ, weight
coverage and model bytes. Weight coverage alone cannot establish FLOPs, fusion or target latency.

# Evidence and limits

XSlim 2.2.0 development build, ORT CPU 1.24.3, four threads. Source SHA-256 prefixes for YOLO11n,
YOLO12n and YOLOv8n were `adf603fc8598`, `4e87e224cf40` and `138e8882c5d1`.
The 500-image COCO subset used annotation digest prefix `8d4e580ebab0`. Sort by image ID,
shuffle with Python Random(220), then use 32 images for calibration, 68 for tuning and 400 for
validation. Use 640 RGB letterbox, confidence 0.001, class-aware NMS 0.65 and 300 detections per
image. Use FP32 reference activations, MinMax and finetune_level 0.

At target fraction 0.75, the three graphs selected 26, 31 and 21 convolutions, with FP16 preferred
elsewhere. On the held-out split, the generic static baseline changed bbox mAP50–95 by −8.17,
−7.54 and −6.13 percentage points relative to FP32. The partial variants changed the metric by
−0.02, +0.00 and −0.38 points. These are observations on this subset and protocol only.

MobileNetV2 (`312df65a05c2`) illustrates the limit. Sort the ImageNet subset (label digest prefix
`0bacbd301552`) by sample index and shuffle with the same seed for a 64/136/800 split.
Use RGB, short edge 256 and center crop 224. Fraction 0.35 selected three convolutions and lost
one correct prediction on 136 tuning images. Restoring individual projections led to a two-Conv
candidate. Five held-out predictions became correct and three became incorrect. A net gain of
2/800 does not establish a general accuracy improvement.

# Check on another model

Fix the data, thresholds and runtime. Compare the original, FP16, generic static and partial candidates.
Check decoded xywh and class probabilities before scoring detectors. Try single-group recovery for
sensitive classifier projections. Freeze the choice before validation. Measure against FP16 on target
when speed matters. Treat the observed fractions as trial points. Direct transfer can fail.

# Device comparison

K3 Pico ITX, ORT 1.31.1, SpacemiT EP 2.1.0-a3 Default, four EP workers, one request at a time.
Use the first 30 tuning cases in a fixed order. Warm up five times and report the median P50 of
three rounds with 30 calls per round. Times cover inference only, in milliseconds.

| Model | FP16 | Partial static | Size reduction vs FP16 |
|---|---:|---:|---:|
| YOLO11n | 26.08 | 26.44 | 35.3% |
| YOLO12n | 33.05 | 36.02 | 35.1% |
| YOLOv8n | 22.19 | 23.95 | 35.9% |
| MobileNetV2 | 3.65 | 3.68 | 7.8% |

FP16 was faster in all rounds on YOLO12n and YOLOv8n. The ordering changed across rounds
on the other two. Choose the comparison based on size or latency goals, then verify it on the
target. Parameter, Cast and quantized node counts alone cannot explain kernel time. These four
subset measurements do not guarantee improvements on other models.
