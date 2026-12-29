"""Standard ONNX operations surrounding the shared dynamic integer dot product."""

import numpy as np
from onnx import helper, numpy_helper


def _attributes(node):
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    bias = node.input[2] if len(node.input) > 2 else ""
    return attrs.get("transA", 0), attrs.get("alpha", 1.), attrs.get("beta", 1.), bias


def prepare_gemm(node, fresh, rewritten, initializers, transposes):
    """Return logical X, output of the rescaled dot, and the FP32 operations following it."""
    transpose, alpha, beta, bias = _attributes(node)
    x, output = node.input[0], node.output[0]
    if transpose:
        if x not in transposes:
            transposes[x] = fresh("transposed")
            rewritten.append(helper.make_node("Transpose", [x], [transposes[x]], perm=[1, 0], name=fresh("transA")))
        x = transposes[x]

    tail = []

    def multiply(value, factor, dest, label):
        scalar = fresh(label)
        initializers.append(numpy_helper.from_array(np.asarray(factor, dtype=np.float32), scalar))
        tail.append(helper.make_node("Mul", [value, scalar], [dest], name=fresh("mul")))

    # Keep the canonical rescale pattern intact for EP fusion. Never move alpha
    # into the weight quantizer or beta into a possibly shared bias initializer.
    product = fresh("product") if bias else output
    y = product
    if alpha != 1.:
        y = fresh("unscaled")
        multiply(y, alpha, product, "alpha")
    if bias:
        if beta != 1.:
            scaled_bias = fresh("bias")
            multiply(bias, beta, scaled_bias, "beta")
            bias = scaled_bias
        tail.append(helper.make_node("Add", [product, bias], [output], name=fresh("add")))
    return x, y, tail


def verify_gemm(src, producers, weights, transposes):
    """Walk from the original public result back to the rescaled dot. Check both coefficient values."""
    transpose, alpha, beta, bias = _attributes(src)
    x, y = src.input[0], src.output[0]
    before, after = [], []
    if transpose:
        op = transposes.get(x)
        if op is None or not any(a.name == "perm" and list(a.ints) == [1, 0] for a in op.attribute):
            raise ValueError(f"Missing Gemm input transpose at {src.name}")
        x = op.output[0]
        before.append(op.name)

    def unscale(value, factor):
        if factor == 1.:
            return value
        op = producers.get(value)
        if op is None or op.op_type != "Mul" or op.input[1] not in weights:
            raise ValueError(f"Missing Gemm multiplier at {src.name}")
        coefficient = numpy_helper.to_array(weights[op.input[1]])
        if coefficient.shape != () or coefficient.dtype != np.float32 or coefficient.item() != factor:
            raise ValueError(f"Incorrect Gemm multiplier at {src.name}")
        after.append(op.name)
        return op.input[0]

    if bias:
        add = producers.get(y)
        if add is None or add.op_type != "Add":
            raise ValueError(f"Incorrect Gemm bias at {src.name}")
        y = add.input[0]
    y = unscale(y, alpha)
    if bias:
        if unscale(add.input[1], beta) != bias:
            raise ValueError(f"Incorrect Gemm bias at {src.name}")
        after.append(add.name)
    return x, y, before, after
