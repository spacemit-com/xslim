# XSlim Documentation

[中文版](README_zh.md) | English

Welcome to the XSlim documentation. This directory contains detailed guides for using XSlim.

## Contents

- [Configuration Reference](configuration.md) – Full description of all JSON configuration fields
- [Examples](examples.md) – Step-by-step examples for common quantization scenarios
- [Accuracy Tuning Guide](accuracy_tuning.md) – How to tune quantization accuracy for static INT8, dynamic quantization, and FP16, including Graphwise Analysis interpretation

## Overview

XSlim is a Post-Training Quantization (PTQ) tool that converts ONNX models into quantized forms optimized for SpacemiT hardware. It supports INT8, FP16, and dynamic quantization, all driven by a simple JSON configuration file.

The current documentation also covers 2.1.0 behavior for automatic YOLO decode fusion, ONNX Function preservation, expanded ONNX operator coverage, opset-24 `Pad`, scalar reduce tensors, axes-input reduce operators, and the static INT8 guard that rejects models already containing `QuantizeLinear` or `DequantizeLinear`.

For a quick introduction, see the [project README](../README.md).

## 2.2.0

Open [the interactive guide to XSlim and Agent Mode](../docs/index.html) in a browser from your local checkout.

- [Workspaces and replay](agent_workflow.md)
- [Static regions](static_region.md)
- [Calibration and attribution](calibration_v2.md)
- [Evaluation and target measurements](evaluator_v2.md)
- [Recipes and local knowledge](knowledge.md)
