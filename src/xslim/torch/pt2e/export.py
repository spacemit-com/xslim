"""Export static PT2E QDQ graphs, preserving the signed low-bit range."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import torch

_DYNAMIC_SHAPES = "xslim_dynamic_shapes"


def _precision(model):
    """Use the declared FX bounds, never infer bit width from sampled codes."""
    weights, activations = set(), set()
    ops = torch.ops.quantized_decomposed
    for node in model.graph.nodes:
        if node.target == ops.dequantize_per_channel.default:
            if node.args[3] != 0 or node.args[6] != torch.int8:
                raise ValueError("Expected signed per-channel weights on axis 0")
            weights.add(node.args[4:6])
        elif node.target in (ops.quantize_per_tensor.default, ops.dequantize_per_tensor.default):
            if node.args[5] != torch.int8:
                raise ValueError("Expected signed per-tensor activations")
            activations.add(node.args[3:5])
    ranges = {(-8, 7): 4, (-128, 127): 8}
    if len(weights) != 1 or len(activations) != 1:
        raise ValueError("Expected a converted PT2E graph with uniform weight and activation ranges")
    bits = ranges.get(weights.pop()), ranges.get(activations.pop())
    if bits not in ((8, 8), (4, 8), (4, 4)):
        raise ValueError("Unsupported PT2E quantization ranges")
    return bits


def _pack_int4(model, activation_bits):
    """Retype only weight DQ and the requested activation Q/DQ edges.

    TorchAO uses INT8 storage for both widths. ONNX QuantizeLinear infers
    saturation from the zero point dtype and has no separate qmin/qmax.
    """
    if not any(op.domain == "" and op.version >= 21 for op in model.opset_import):
        raise ValueError("INT4 QDQ requires ONNX opset 21 or newer")
    graph = model.graph
    constants = {v.name: v for v in graph.initializer}
    occupied = set(constants) | {v.name for v in graph.input} | {k for n in graph.node for k in n.output}
    packed = {}

    def pack(name):
        if name in packed:
            return packed[name]
        if name not in constants or constants[name].data_type != TensorProto.INT8:
            raise ValueError(f"Expected an INT8 initializer for {name}")
        values = numpy_helper.to_array(constants[name])
        if np.any(values < -8) or np.any(values > 7):
            raise ValueError(f"Initializer {name} has values outside signed INT4")
        target = name + "_int4"
        while target in occupied:
            target += "_"
        occupied.add(target)
        int4 = onnx.helper.tensor_dtype_to_np_dtype(TensorProto.INT4)
        graph.initializer.append(numpy_helper.from_array(values.astype(int4), target))
        packed[name] = target
        return target

    activations = set()
    weights = set()
    for node in graph.node:
        if node.domain or node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        if len(node.input) != 3:
            raise ValueError("Expected QDQ nodes with explicit zero points")
        if node.op_type == "QuantizeLinear":
            activations.add(node.output[0])
            if activation_bits == 4:
                node.input[2] = pack(node.input[2])
                for attr in node.attribute:
                    if attr.name == "output_dtype":
                        attr.i = TensorProto.INT4
        elif node.input[0] in activations:
            if activation_bits == 4:
                node.input[2] = pack(node.input[2])
        else:
            weights.add(node.input[0])
            node.input[0] = pack(node.input[0])
            node.input[2] = pack(node.input[2])
    if not weights or not activations:
        raise ValueError("The exporter did not preserve weight and activation QDQ")
    # Initializers can be shared with unrelated users, including a W4/A8 zero point.
    used = {k for n in graph.node for k in n.input} | {v.name for v in graph.output}
    obsolete = set(packed) - used
    for values in (graph.initializer, graph.value_info):
        for i in reversed(range(len(values))):
            if values[i].name in obsolete:
                del values[i]
    if activation_bits == 4:
        for v in graph.value_info:
            if v.name in activations:
                v.type.tensor_type.elem_type = TensorProto.INT4
    return model


def _symbolic_inputs(converted):
    inputs = []
    for node in converted.graph.nodes:
        value = node.meta.get("val")
        if node.op == "placeholder" and isinstance(value, torch.Tensor):
            inputs.append([axis for axis, size in enumerate(value.shape) if isinstance(size, torch.SymInt)])
    return inputs


def export_onnx(converted, example_inputs, path, *, input_names=None, output_names=None, dynamic_shapes=None):
    """Export one checked PT2E graph, inheriting dynamic_shapes from XSlim preparation by default."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    weight_bits, activation_bits = _precision(converted)
    if dynamic_shapes is None:
        dynamic_shapes = converted.meta.get(_DYNAMIC_SHAPES)
    symbolic = _symbolic_inputs(converted)
    if any(symbolic) and dynamic_shapes is None:
        raise ValueError("Provide dynamic_shapes for a symbolic model captured outside xslim.torch.prepare")
    program = torch.onnx.export(
        converted,
        example_inputs,
        dynamo=True,
        dynamic_shapes=dynamic_shapes,
        opset_version=21 if weight_bits == 4 else 18,
        external_data=False,
        verbose=False,
        input_names=input_names,
        output_names=output_names,
    )
    model = program.model_proto
    if any(symbolic):
        if len(model.graph.input) != len(symbolic):
            raise ValueError("Export changed the number of dynamic model inputs")
        for port, axes in zip(model.graph.input, symbolic):
            dims = port.type.tensor_type.shape.dim
            for axis in axes:
                if axis >= len(dims) or not dims[axis].dim_param:
                    raise ValueError(f"Export lost dynamic dimension {axis} of {port.name}")
    if weight_bits == 4:
        _pack_int4(model, activation_bits)
    onnx.checker.check_model(model, full_check=True)
    with path.open("xb") as f:
        onnx.save_model(model, f)
