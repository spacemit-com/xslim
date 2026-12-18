# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Numerical helpers for controlled, local Q/DQ experiments."""

import numpy as np


def finite(value):
    array = np.asarray(value)
    if not array.size or array.dtype.kind != "f" or not np.isfinite(array).all():
        raise ValueError("Expected a non-empty finite floating-point array")
    return array


def limits(dtype):
    if dtype not in ("int8", "uint8"):
        raise ValueError("Expected int8 or uint8")
    info = np.iinfo(dtype)
    return info.min, info.max


def fake_quantize(values, params):
    """Simulate ONNX Q/DQ with a scalar or a channel vector, without changing the input."""
    array = finite(values)
    minimum, maximum = limits(params.get("dtype", "int8"))
    scales = np.asarray(params["scale"])
    if scales.dtype.kind not in "iuf":
        raise ValueError("Quantization scale must be numeric")
    scales = scales.astype(np.float32)
    if scales.ndim > 1 or not scales.size or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Expected positive finite scalar or vector scale")
    offsets = np.asarray(params["zero_point"])
    if offsets.shape != scales.shape or offsets.dtype.kind not in "iu" or np.any(offsets < minimum) or np.any(offsets > maximum):
        raise ValueError("Mismatched or out-of-range integer zero_point")
    offsets = offsets.astype(np.float32)
    if scales.ndim:
        axis = params.get("axis")
        if type(axis) is not int or not -array.ndim <= axis < array.ndim or array.shape[axis] != scales.size:
            raise ValueError("Channel axis must match scale length")
        shape = [1] * array.ndim
        shape[axis] = -1
        scales, offsets = scales.reshape(shape), offsets.reshape(shape)
    codes = np.clip(np.rint(array.astype(np.float32) / scales) + offsets, minimum, maximum)
    return ((codes - offsets) * scales).astype(array.dtype)


def _outputs(value):
    return value if isinstance(value, dict) else {"output": value}


def output_loss(references, candidates, *, normalization=None):
    """Element-weighted NMSE within each output, then equal weight across outputs."""
    totals = {}
    count = 0
    for count, candidate in enumerate(candidates, 1):
        if count > len(references):
            raise ValueError("More candidate batches than reference batches")
        left, right = _outputs(references[count - 1]), _outputs(candidate)
        if not left or left.keys() != right.keys() or (count > 1 and left.keys() != totals.keys()):
            raise ValueError("Inconsistent output names")
        for key, ref in left.items():
            expected, actual = np.asarray(ref), np.asarray(right[key])
            if expected.shape != actual.shape or not expected.size:
                raise ValueError(f"Invalid output shape for {key}")
            if expected.dtype.kind == "f":
                x = finite(expected).astype(np.float64)
                diff = finite(actual).astype(np.float64) - x
                energy = x if normalization is None else _outputs(normalization[count - 1])[key].astype(np.float64)
                totals.setdefault(key, np.zeros(2))[:] += [(diff ** 2).sum(), (energy ** 2).sum()]
            elif expected.dtype != actual.dtype or not np.array_equal(expected, actual):
                raise ValueError(f"Non-floating output changed for {key}")
            else:
                totals[key] = None
    if not count or count != len(references):
        raise ValueError("Expected matched non-empty reference and candidate batches")
    nmse = {k: float(v[0] / max(v[1], 1e-12)) for k, v in totals.items() if v is not None}
    if not nmse or not np.isfinite(list(nmse.values())).all():
        raise ValueError("Expected finite output errors for at least one floating output")
    return {"nmse": sum(nmse.values()) / len(nmse), "outputs": nmse}
