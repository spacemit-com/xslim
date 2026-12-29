"""Standard ONNX dynamic UINT8 activations with one scale/zero point per logical row."""

import numpy as np
from onnx import TensorProto as T, helper, numpy_helper


class TokenQuantizer:
    """Share row statistics across projections, independently of per-tensor consumers."""

    def __init__(self, fresh, nodes, initializers, opset, *, external=None):
        self.fresh = fresh
        self.nodes = nodes
        self.initializers = initializers
        self.activations = {}
        self.column_sums = {}
        self.opset = opset
        self.array = external.array if external is not None else numpy_helper.to_array
        self.zero = self.constant(0, "zero")
        self.one = self.constant(1, "one")
        self.qmax = self.constant(255, "qmax")
        self.last = self.constant([-1], "last", np.int64)
        self.start = self.constant([0], "start", np.int64)
        self.end = self.constant([1], "end", np.int64)
        self.half = self.constant(.5, "half")
        self.half_range = self.constant(127.5, "half_range")

    def constant(self, value, label, dtype=np.float32):
        name = self.fresh(label)
        self.initializers.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(self, kind, *inputs, output=None, name=None, **attrs):
        result = output or self.fresh(kind.lower())
        self.nodes.append(helper.make_node(kind, list(inputs), [result], name=name or self.fresh(kind), **attrs))
        return result

    def _activation(self, x):
        # Keep the singleton K dimension for broadcasting the correction and final scales.
        op = self.op
        axes = [self.last] if self.opset >= 18 else []
        attrs = {} if axes else {"axes": [-1]}

        def bound(kind):
            value = op("Reduce" + kind, x, *axes, keepdims=1, **attrs)
            # ORT 1.31.1 returns [..., K] on empty batches even with keepdims=1.
            # Slice is an identity for nonempty rows and restores the broadcast axis otherwise.
            first = op("Slice", value, self.start, self.end, self.last)
            return op(kind, first, self.zero)

        lo, hi = bound("Min"), bound("Max")
        # Halving before subtraction avoids overflowing hi-lo for finite FP32 endpoints.
        width = op("Sub", op("Mul", hi, self.half), op("Mul", lo, self.half))
        step = op("Div", width, self.half_range)
        scale = op("Where", op("Greater", step, self.zero), step, self.one)
        offset = op("Round", op("Div", op("Neg", lo), scale))
        zp = op("Cast", op("Clip", offset, self.zero, self.qmax), to=T.UINT8)

        # Per-axis QLinear needs a vector of parameters. Collapse all leading axes
        # without merging their ranges, then restore the source rank for MatMul.
        flat = op("Flatten", x, axis=-1)
        q = op("QuantizeLinear", flat, op("Reshape", scale, self.last), op("Reshape", zp, self.last), axis=0)
        codes = op("Reshape", q, op("Shape", x), allowzero=1)
        return codes, scale, op("Cast", zp, to=T.INT32)

    def emit(self, node, x, wi, ws, y):
        if x not in self.activations:
            self.activations[x] = self._activation(x)
        q, scale, zp = self.activations[x]
        if wi not in self.column_sums:
            weight = next(t for t in reversed(self.initializers) if t.name == wi)
            sums = self.array(weight).sum(axis=0, dtype=np.int32)
            self.column_sums[wi] = self.constant(sums, "column_sum", np.int32)

        # ORT CPU accepts only a scalar A zero point. With symmetric weights:
        # (Q - zp) @ W = Q @ W - zp * sum_K(W). The planner's 255*127*K bound
        # covers the raw dot, the correction and the centered result individually.
        dot = self.op("MatMulInteger", q, wi, name=node.name)
        correction = self.op("Mul", zp, self.column_sums[wi])
        acc = self.op("Sub", dot, correction)
        self.op("Mul", self.op("Cast", acc, to=T.FLOAT), self.op("Mul", scale, ws), output=y)


def verify_token(node, x, y, producers, weights, types, uses, *, external=None):
    """Check the centered INT32 path, including the connection to the quantizer's own zero point."""
    nodes = []

    def require(ok):
        if not ok:
            raise ValueError(f"Invalid per-token dynamic projection at {node.name}")

    def producer(value, kind):
        n = producers.get(value)
        require(n is not None and n.op_type == kind)
        nodes.append(n.name)
        return n

    def constant(value, expected):
        require(value in weights and np.array_equal(numpy_helper.to_array(weights[value]), expected))

    def attribute(n, name):
        return next((helper.get_attribute_value(a) for a in n.attribute if a.name == name), None)

    require(node.op_type == "MatMulInteger" and len(node.input) == 2)
    q, wi = node.input
    restore = producer(q, "Reshape")
    require(attribute(restore, "allowzero") == 1 and producer(restore.input[1], "Shape").input[0] == x)
    quant = producer(restore.input[0], "QuantizeLinear")
    flat = producer(quant.input[0], "Flatten")
    require(flat.input[0] == x and attribute(flat, "axis") == -1)
    require(attribute(quant, "axis") == 0 and types[q] == T.UINT8)
    params = [producer(v, "Reshape") for v in quant.input[1:]]
    for param in params:
        constant(param.input[1], [-1])
    scale, zp = (param.input[0] for param in params)
    require(types[scale] == T.FLOAT and types[zp] == T.UINT8)

    # Follow both statistics back to the logical projection input. A shape-correct
    # graph may still use the wrong reduction or broadcast an unrelated zero point.
    positive, step, fallback = producer(scale, "Where").input
    constant(fallback, 1.)
    test = producer(positive, "Greater")
    require(test.input[0] == step)
    constant(test.input[1], 0.)
    width, divisor = producer(step, "Div").input
    constant(divisor, 127.5)
    bounds = {}
    for v, kind in zip(producer(width, "Sub").input, ("Max", "Min"), strict=True):
        bounds[kind], half = producer(v, "Mul").input
        constant(half, .5)
        sliced, zero = producer(bounds[kind], kind).input
        constant(zero, 0.)
        part = producer(sliced, "Slice")
        for key, expected in zip(part.input[1:], ([0], [1], [-1]), strict=True):
            constant(key, expected)
        reduce = producer(part.input[0], "Reduce" + kind)
        require(reduce.input[0] == x and attribute(reduce, "keepdims") == 1)
        if len(reduce.input) == 2:
            constant(reduce.input[1], [-1])
        else:
            require(attribute(reduce, "axes") == [-1])
    clip = producer(producer(zp, "Cast").input[0], "Clip")
    constant(clip.input[1], 0.)
    constant(clip.input[2], 255.)
    ratio = producer(producer(clip.input[0], "Round").input[0], "Div")
    require(producer(ratio.input[0], "Neg").input[0] == bounds["Min"] and ratio.input[1] == scale)
    nodes.append(node.name)
    output = producer(y, "Mul")
    cast, factors = (producer(v, kind) for v, kind in zip(output.input, ("Cast", "Mul"), strict=True))
    sub = producer(cast.input[0], "Sub")
    correction = producer(sub.input[1], "Mul")
    offset = producer(correction.input[0], "Cast")
    require(sub.input[0] == node.output[0] and uses[node.output[0]] == 1 and types[sub.output[0]] == T.INT32)
    require(offset.input[0] == zp and types[offset.output[0]] == T.INT32 and types[cast.output[0]] == T.FLOAT)
    require(factors.input[0] == scale and factors.input[1] in weights)
    sums = correction.input[1]
    require(wi in weights and sums in weights and weights[sums].data_type == T.INT32)
    codes = external.array(weights[wi]) if external is not None else numpy_helper.to_array(weights[wi])
    require(np.array_equal(numpy_helper.to_array(weights[sums]), codes.sum(axis=0, dtype=np.int32)))
    return {"nodes": nodes, "codes": wi, "scale": factors.input[1], "activation_scale": scale,
            "activation_zero_point": zp, "weight_column_sum": sums}
