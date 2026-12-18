---
type: Pitfall
title: Tensor reconstruction and operator output can rank scales differently
description: Retain competing ranges for sensitive projections.
tags: [static_int8, calibration, matmul]
status: draft
---

# Scope

When an activation feeds a projection, compare shortlisted scales at the operator output on the same inputs. Avoid pruning every candidate except the smallest tensor MSE.

# Counterexample

For input [64, 0.4], weights [1, 10]ᵀ, signed INT8, zero point 0 and nearest rounding, the FP32 output is 68. Scale 1 reconstructs [64, 0] with MSE 0.08 and output 64. Scale 0.5 reconstructs [63.5, 0.5] with MSE 0.13 and output 68.5. The lower tensor MSE has the larger output error.

# Verification

Hold weights and upstream activations fixed. Compare both tensor and operator loss on tuning samples. Recheck the selected combination on the full model. This numerical example makes no device or task accuracy claim.
