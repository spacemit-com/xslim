# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Shared, bounded statistics and per-domain activation parameter selection."""

import math

import numpy as np

from ..defs import OBSERVER_FLOATING_MSE_FETCHES, OBSERVER_MIN_SCALE_THRESHOLD, OBSERVER_PERCENTILE
from .numerics import fake_quantize, finite, limits, output_loss


def _methods(activation):
    method = activation.get("calibration", "default")
    if method == "auto":
        candidates = activation.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("auto calibration needs a non-empty candidates array")
    elif method == "percentile":
        candidates = [{"method": method, "value": activation.get("max_percentile", OBSERVER_PERCENTILE)}]
    else:
        candidates = [{"method": method}]
    for c in candidates:
        if not isinstance(c, dict) or c.get("method") not in ("minmax", "percentile", "mse", "kl", "default"):
            raise ValueError(f"Invalid calibration candidate {c!r}")
        if c["method"] == "percentile":
            if set(c) != {"method", "value"} or type(c["value"]) not in (int, float) or not .99 <= c["value"] <= 1:
                raise ValueError("Expected percentile value in [0.99, 1]")
        elif set(c) != {"method"}:
            raise ValueError("Only percentile accepts a value")
    return candidates


def _histogram_solvers(histogram, bounds, make_params):
    """Score one common range grid by reconstruction loss and histogram KL divergence."""
    counts = histogram[histogram > 0].astype(np.float64)
    p = counts / counts.sum()
    low, high = bounds
    width = (high - low) / histogram.size
    centers = low + (np.flatnonzero(histogram) + .5) * width
    table = []
    # Extend both clipped tails into the edge codes and reconstruct a uniform
    # distribution over each code's non-empty bins. Include the full range.
    for factor in np.linspace(1, 256 / histogram.size, histogram.size // 32):
        params = make_params(low * factor, high * factor)
        scale, zp = params
        code = np.clip(np.rint(centers / scale) + zp, 0, 255).astype(np.int32)
        projected = (np.bincount(code, weights=p) / np.bincount(code).clip(min=1))[code]
        kl = max(0., float(np.dot(p, np.log(p / projected))))
        mse = float(np.dot(p, ((code - zp) * scale - centers) ** 2))
        table.append((mse, kl, params))
    # Normalize the two terms before combining them in the v2 default objective.
    mse_max, kl_max = np.max([row[:2] for row in table], axis=0)
    objectives = {
        "mse": lambda v: (v[0], v[1]),
        "kl": lambda v: (v[1], v[0]),
        "default": lambda v: v[0] / max(mse_max, 1e-30) + v[1] / max(kl_max, 1e-30),
    }
    return {name: min(table, key=score)[2] for name, score in objectives.items()}


class ActivationCollector:
    """Call observe on calibration batches. For histogram methods, replay once after begin_histogram."""

    def __init__(self, activation, *, sample_limit=8192, seed=0):
        if not isinstance(activation, dict):
            raise ValueError("Expected an activation profile")
        self.methods = _methods(activation)
        self.selection = activation.get("selection", "tensor")
        self.dtype = activation.get("dtype", "int8")
        self.symmetric = activation.get("symmetric", False)
        if activation.get("granularity", "per_tensor") != "per_tensor" or type(self.symmetric) is not bool:
            raise ValueError("Expected per_tensor activations and boolean symmetric flag")
        self.qmin, _ = limits(self.dtype)
        if self.selection not in ("tensor", "operator", "block"):
            raise ValueError("Expected tensor, operator or block selection")
        if type(sample_limit) is not int or sample_limit <= 0:
            raise ValueError("Expected a positive integer sample limit")
        self._sample_limit = sample_limit
        self._rng = np.random.default_rng(seed)
        self._samples = np.empty(0, dtype=np.float32)
        self._keys = np.empty(0)
        self._quantiles = {c["value"]: np.zeros(2) for c in self.methods if "value" in c}
        self._minimum, self._maximum = math.inf, -math.inf
        self._count = self._batches = 0
        self._sum = self._squared_sum = 0.
        self._second_pass = False
        self._histogram = None

    def observe(self, value):
        flat = finite(value).ravel()
        if self._second_pass:
            if self._histogram is not None:
                self._histogram += np.histogram(flat, bins=self._histogram.size, range=self._bounds)[0]
            return
        self._minimum = min(self._minimum, float(flat.min()))
        self._maximum = max(self._maximum, float(flat.max()))
        self._count += flat.size
        self._batches += 1
        self._sum += flat.sum(dtype=np.float64)
        self._squared_sum += np.square(flat, dtype=np.float64).sum()
        if self._quantiles:
            # Same zero-based order statistics as XSlim's per-batch kthvalue.
            indices = np.array([[int(flat.size * (1 - p)), min(int(flat.size * p), flat.size - 1)]
                                for p in self._quantiles])
            values = np.partition(flat, np.unique(indices))[indices]
            for p, pair in zip(self._quantiles, values):
                self._quantiles[p] += pair
        # Keep the highest uniform random priorities independent of batch splits.
        for start in range(0, flat.size, self._sample_limit):
            part = flat[start:start + self._sample_limit]
            keys = np.concatenate((self._keys, self._rng.random(part.size)))
            samples = np.concatenate((self._samples, part.astype(np.float32)))
            if keys.size > self._sample_limit:
                keep = np.argpartition(keys, -self._sample_limit)[-self._sample_limit:]
                keys, samples = keys[keep], samples[keep]
            self._keys, self._samples = keys, samples

    def begin_histogram(self):
        if self._second_pass or not self._count:
            raise ValueError("Expected one complete first pass before the histogram pass")
        self._second_pass = True
        self._bounds = min(self._minimum, 0.), max(self._maximum, 0.)
        if self._minimum != self._maximum and any(c["method"] in ("kl", "mse", "default") for c in self.methods):
            self._histogram = np.zeros(OBSERVER_FLOATING_MSE_FETCHES, dtype=np.int64)
        return self._histogram is not None

    def _params(self, low, high):
        # Work in offset-binary space. Translate the zero point once at the API boundary.
        low, high = min(float(low), 0.), max(float(high), 0.)
        if self.symmetric:
            high = max(-low, high)
            low = -high
        step = max((high - low) / 255., OBSERVER_MIN_SCALE_THRESHOLD)
        return float(np.float32(step)), 128 if self.symmetric else min(255, round(-low / step))

    def parameters(self):
        if not self._count:
            raise ValueError("No calibration samples")
        if not self._second_pass:
            self.begin_histogram()
        histogram = self._histogram
        if histogram is not None and histogram.sum() != self._count:
            raise ValueError("Incomplete or inconsistent histogram replay")
        full = self._params(*self._bounds)
        solutions = {} if histogram is None else _histogram_solvers(histogram, self._bounds, self._params)
        unique = {}
        for candidate in self.methods:
            key = candidate["method"]
            if key == "percentile":
                params = self._params(*(self._quantiles[candidate["value"]] / self._batches))
            else:
                params = solutions.get(key, full)
            unique.setdefault(params, []).append(dict(candidate))
        return [{"scale": s, "zero_point": zp + self.qmin, "dtype": self.dtype, "sources": sources}
                for (s, zp), sources in unique.items()]

    def select(self, *, tuning=None, replay=None):
        params = self.parameters()
        if self.selection != "tensor" and (replay is None or tuning is None):
            raise ValueError("Operator and block selection require tuning data and a replay function")
        if self.selection == "tensor" and replay is not None:
            raise ValueError("Tensor selection does not accept operator replay")
        batches = list(tuning) if tuning is not None else [self._samples]
        apply = replay if replay is not None else lambda x: x
        reference = [apply(x) for x in batches]
        scores = []
        for p in params:
            loss = output_loss(reference, (apply(fake_quantize(x, p)) for x in batches))
            scores.append({**p, **loss})
        best = min(scores, key=lambda s: s["nmse"])
        mean = float(self._sum / self._count)
        stats = {"elements": self._count, "sample_count": self._samples.size, "batches": self._batches,
                 "min": self._minimum, "max": self._maximum, "mean": mean,
                 "variance": max(0., float(self._squared_sum / self._count - mean ** 2)),
                 "histogram_count": 0 if self._histogram is None else int(self._histogram.sum())}
        return {**best, **best["sources"][0], "scores": scores, "statistics": stats, "selection": self.selection}


def select_activation(batches, activation, *, tuning=None, replay=None):
    """Fit one domain, then evaluate each distinct set of Q/DQ parameters in the selected scope."""
    collector = ActivationCollector(activation)
    for batch in batches:
        collector.observe(batch)
    if collector.begin_histogram():
        for batch in batches:
            collector.observe(batch)
    return collector.select(tuning=tuning, replay=replay)
