# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Bounded output-driven search over explicit activation domains."""

import itertools
import math
from pathlib import Path
from time import monotonic

import numpy as np
import onnx

from .numerics import fake_quantize, output_loss
from .replay import expose, load_inputs, qdq_session, run, session, validate_request
from .statistics import ActivationCollector


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def search_block(options, evaluate, *, locked=(), pairwise=(), max_rounds=1, max_trials=32, max_time_s=None,
                 on_trial_start=None):
    """Try one coordinate or requested pair at a time. Index zero always defines the baseline."""
    start = monotonic()
    _positive(max_trials, "max_trials")
    _positive(max_rounds, "max_rounds")
    if max_time_s is not None and (type(max_time_s) not in (int, float) or not math.isfinite(max_time_s) or max_time_s <= 0):
        raise ValueError("max_time_s must be finite and positive")
    if not options or not all(options.values()):
        raise ValueError("At least one candidate is required per domain")
    if not isinstance(pairwise, (list, tuple)):
        raise ValueError("Expected a list of domain pairs")
    if not isinstance(locked, (tuple, list)) or not set(locked) <= options.keys():
        raise ValueError("Invalid locked domains")
    groups = [(k,) for k in options if k not in locked]
    for pair in pairwise:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= options.keys():
            raise ValueError("Expected two distinct known domains per pair")
        if not set(pair).intersection(locked):
            groups.append(tuple(pair))

    cache = {}
    best = tuple(0 for _ in options)
    hits = 0

    def params(key):
        return {k: options[k][i] for k, i in zip(options, key)}

    def record(key):
        if on_trial_start is not None:
            on_trial_start()
        report = evaluate(params(key))
        if not math.isfinite(report["nmse"]):
            raise ValueError("Non-finite trial loss")
        cache[key] = dict(report, indices=dict(zip(options, key)))

    def result(reason):
        return {**cache[best], "selected": params(best), "options": options, "baseline_nmse": baseline_nmse,
                "trial_count": len(cache), "cache_hits": hits, "trials": list(cache.values()), "stop_reason": reason}

    def overdue():
        return max_time_s is not None and monotonic() - start >= max_time_s

    record(best)
    baseline_nmse = cache[best]["nmse"]
    if overdue():
        return result("max_time_s")
    for _ in range(max_rounds):
        initial = best
        for group in groups:
            base = dict(zip(options, best))
            for indices in itertools.product(*(range(len(options[key])) for key in group)):
                base.update(zip(group, indices))
                trial = tuple(base.values())
                if trial in cache:
                    hits += 1
                    continue
                if overdue():
                    return result("max_time_s")
                if len(cache) >= max_trials:
                    return result("max_trials")
                record(trial)
                if cache[trial]["nmse"] < cache[best]["nmse"]:
                    best = trial
                if overdue():
                    return result("max_time_s")
        if best == initial:
            return result("no_improvement")
    return result("max_rounds")


def _explicit(params):
    if not isinstance(params, list) or not params:
        raise ValueError("Expected non-empty domain parameters")
    selected = {}
    for param in params:
        if not isinstance(param, dict) or set(param) - {"scale", "zero_point", "dtype"}:
            raise ValueError("Expected scalar scale, zero_point and optional dtype")
        dtype, scale, zp = param.get("dtype", "int8"), param.get("scale"), param.get("zero_point")
        if type(scale) not in (int, float) or type(zp) is not int:
            raise ValueError("Expected scalar scale and integer zero_point")
        fake_quantize(np.zeros(1, dtype=np.float32), param)
        if dtype != params[0].get("dtype", "int8"):
            raise ValueError("Use a fixed dtype per domain")
        selected[(float(np.float32(scale)), zp)] = {"scale": float(np.float32(scale)), "zero_point": zp, "dtype": dtype}
    return list(selected.values())


def _fit_options(root, request, domains, model):
    if "parameters" in request:
        if any(k in request for k in ("calibration", "activation", "candidates")):
            raise ValueError("Choose explicit parameters or candidate fitting")
        if not isinstance(request["parameters"], dict) or set(request["parameters"]) != set(domains):
            raise ValueError("Parameters must cover exactly the requested domains")
        return {d: _explicit(request["parameters"][d]) for d in domains}

    activation = request.get("activation", {})
    validate_request(activation, ("dtype", "symmetric", "granularity"))
    batches = load_inputs(root, request.get("calibration"))
    if model is None and any(d not in batches[0] for d in domains):
        raise ValueError("Tensor calibration inputs must contain the observed domain")
    collectors = {d: ActivationCollector({**activation, "calibration": "auto", "candidates": request.get("candidates")})
                  for d in domains}
    observer = expose(model, domains) if model is not None else None
    for stage in range(2):
        if stage:
            needs_histogram = [c.begin_histogram() for c in collectors.values()]
            if not any(needs_histogram):
                break
        for batch in batches:
            observed = run(observer, batch, domains) if observer is not None else batch
            for d, collector in collectors.items():
                collector.observe(observed[d])
    return {d: c.parameters() for d, c in collectors.items()}


def run_search(request, *, base_dir=None, on_trial_start=None):
    """Search one saved Tensor or a local ONNX graph, without acquiring a validation set."""
    validate_request(request, ("selection", "model", "calibration", "tuning", "domains", "activation", "parameters",
                               "algorithm", "pairwise", "objective", "max_rounds", "max_trials", "max_time_s",
                               "locked", "block_id", "candidates", "tuning_samples"))
    scope = request.get("selection")
    if scope not in ("tensor", "operator", "block"):
        raise ValueError("Expected tensor, operator or block selection")
    if request.get("algorithm", "coordinate_descent") != "coordinate_descent":
        raise ValueError("Only coordinate_descent with optional pairwise search is supported")
    if request.get("objective", "output_nmse") != "output_nmse":
        raise ValueError("Expected output_nmse")
    domains = request.get("domains")
    if (not isinstance(domains, list) or not domains or not all(isinstance(d, str) and d for d in domains)
            or len(set(domains)) != len(domains)):
        raise ValueError("Expected unique activation tensor names in domains")
    root = Path(base_dir or ".")
    samples = request.get("tuning")
    if isinstance(samples, list) and "tuning_samples" in request:
        samples = samples[:_positive(request["tuning_samples"], "tuning_samples")]
    tuning = load_inputs(root, samples)
    if scope == "tensor":
        if len(domains) != 1 or any(domains[0] not in batch for batch in tuning):
            raise ValueError("Tensor scoring needs a single observed tuning domain")
        model = None
    else:
        if not isinstance(request.get("model"), str) or not request["model"]:
            raise ValueError("Operator and block search require a model path")
        model = onnx.load(str(root / request["model"]))
        if scope == "operator" and sum(n.op_type != "Constant" for n in model.graph.node) != 1:
            raise ValueError("Operator scoring needs a single-operation ONNX region")
    options = _fit_options(root, request, domains, model)
    if model is None:
        name = domains[0]
        reference = [batch[name] for batch in tuning]

        def evaluate(params):
            return output_loss(reference, (fake_quantize(x, params[name]) for x in reference))
    else:
        fp_session = session(model)
        reference = [run(fp_session, batch) for batch in tuning]
        quantized, extra_inputs = qdq_session(model, options)

        def evaluate(params):
            extra = {}
            for domain, (scale, zero) in extra_inputs.items():
                extra[scale] = np.array(params[domain]["scale"], dtype=np.float32)
                extra[zero] = np.array(params[domain]["zero_point"], dtype=params[domain]["dtype"])
            return output_loss(reference, (run(quantized, {**batch, **extra}) for batch in tuning))

    kwargs = {k: request[k] for k in ("pairwise", "locked", "max_trials", "max_rounds", "max_time_s") if k in request}
    report = search_block(options, evaluate, on_trial_start=on_trial_start, **kwargs)
    return {**report, "selection": scope, "block_id": request.get("block_id"), "tuning_batches": len(tuning)}
