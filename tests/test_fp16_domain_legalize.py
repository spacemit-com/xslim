#!/usr/bin/env python3
# Copyright (c) 2025 SpacemiT. All rights reserved.
"""Regression tests for FP16 domain legalization and dtype repair.

Covers:
* Schema-less Microsoft operators (e.g. ``SimplifiedLayerNormalization``) and
  opset-gated ``com.microsoft`` -> ``ai.onnx`` conversion (``Gelu`` >= 20,
  ``RotaryEmbedding`` >= 23).
* Unique Cast node names, multi-consumer sweeps and refreshed ``value_info`` in
  ``repair_fp16_dtype_mismatches`` so ``onnx.checker.check_model(..., full_check=True)``
  succeeds directly on the exported graph.
"""

import os
import sys
import unittest

import numpy as np
import onnx
import onnx.helper as helper
from onnx import TensorProto

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from xslim.quantizer.convert_to_fp16 import convert_to_fp16_onnx_model
from xslim.quantizer.fp16_legalize import (
    convert_microsoft_ops_to_ai_onnx,
    register_extension_op_schemas,
    repair_fp16_dtype_mismatches,
)


def _make_layernorm_like_model():
    """Small graph with a schema-less SimplifiedLayerNormalization + a Where mixing types."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    W = helper.make_tensor("W", TensorProto.FLOAT, [4], [1.0, 1.0, 1.0, 1.0])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])
    neg = helper.make_tensor("neg", TensorProto.FLOAT, [1], [-1.0])
    nodes = [
        helper.make_node("SimplifiedLayerNormalization", ["X", "W"], ["ln"], name="sln", epsilon=1e-5, axis=-1),
        helper.make_node("Greater", ["ln", "zero"], ["cond"], name="gt"),
        helper.make_node("Where", ["cond", "zero", "neg"], ["wm"], name="wh"),
        helper.make_node("Add", ["ln", "wm"], ["Y"], name="add"),
    ]
    graph = helper.make_graph(nodes, "sln_model", [X], [Y], [W, zero, neg])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _make_ms_gelu_model(opset_version=21, approximate=None):
    """Small graph with a com.microsoft.Gelu node."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    attrs = {"approximate": approximate} if approximate is not None else {}
    nodes = [
        helper.make_node("Gelu", ["X"], ["g"], name="ms_gelu", domain="com.microsoft", **attrs),
        helper.make_node("Mul", ["g", "g"], ["Y"], name="sq"),
    ]
    graph = helper.make_graph(nodes, "ms_gelu_model", [X], [Y])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", opset_version), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 9
    return model


def _make_unfused_gelu_model(opset_version=17):
    """Small graph with the erf-based Gelu pattern that onnxslim fuses."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    sqrt2 = helper.make_tensor("sqrt2", TensorProto.FLOAT, [], [1.4142135381698608])
    one = helper.make_tensor("one", TensorProto.FLOAT, [], [1.0])
    half = helper.make_tensor("half", TensorProto.FLOAT, [], [0.5])
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [4], [0.25, 0.25, 0.25, 0.25])
    nodes = [
        helper.make_node("Div", ["X", "sqrt2"], ["d"], name="div0"),
        helper.make_node("Erf", ["d"], ["e"], name="erf0"),
        helper.make_node("Add", ["e", "one"], ["a"], name="add0"),
        helper.make_node("Mul", ["X", "a"], ["m0"], name="mul0"),
        helper.make_node("Mul", ["m0", "half"], ["g"], name="mul1"),
        helper.make_node("Add", ["g", "bias"], ["Y"], name="add_out"),
    ]
    graph = helper.make_graph(nodes, "unfused_gelu", [X], [Y], [sqrt2, one, half, bias])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset_version)])
    model.ir_version = 9
    return model


class TestFp16DomainLegalize(unittest.TestCase):
    """Regression tests for FP16 custom-domain legalization and dtype repair."""

    def test_extension_schema_registered(self):
        """The schema-less operator gets an extension schema (kept, not renamed)."""
        register_extension_op_schemas()
        schema = onnx.defs.get_schema("SimplifiedLayerNormalization", 21, "")
        self.assertEqual(schema.name, "SimplifiedLayerNormalization")
        self.assertEqual([i.name for i in schema.inputs], ["X", "scale"])

    def test_convert_model_with_schema_less_operator(self):
        """Conversion succeeds and passes strict shape inference directly on the exported model."""
        model = _make_layernorm_like_model()
        fp16_model = convert_to_fp16_onnx_model(model, [], [], sim_en=True, target_onnx_opset=24)
        sln = [n for n in fp16_model.graph.node if n.op_type == "SimplifiedLayerNormalization"]
        self.assertEqual(len(sln), 1)
        self.assertEqual(sln[0].domain, "")
        # Strict type checking passes directly without stripping value_info first.
        onnx.shape_inference.infer_shapes(fp16_model, strict_mode=True, check_type=True)

    def test_microsoft_gelu_moves_to_default_domain(self):
        """com.microsoft.Gelu becomes ai.onnx Gelu when the target opset supports it (>= 20)."""
        model = _make_ms_gelu_model(opset_version=21, approximate="tanh")
        fp16_model = convert_to_fp16_onnx_model(model, [], [], sim_en=True, target_onnx_opset=24)
        gelu = [n for n in fp16_model.graph.node if n.op_type == "Gelu"]
        self.assertEqual(len(gelu), 1)
        self.assertEqual(gelu[0].domain, "")
        # The private attribute is replaced by the ai.onnx one (erf-based form).
        self.assertEqual(
            {a.name: a.s for a in gelu[0].attribute if a.type == onnx.AttributeProto.STRING},
            {"approximate": b"none"},
        )
        self.assertFalse([n for n in fp16_model.graph.node if n.domain == "com.microsoft" and n.op_type == "Gelu"])
        onnx.checker.check_model(fp16_model, full_check=True)

    def test_microsoft_ops_preserved_below_standard_opset(self):
        """Operators standardised at higher opsets stay in com.microsoft when targeting older opsets."""
        model = _make_unfused_gelu_model(opset_version=17)
        fp16_model = convert_to_fp16_onnx_model(model, [], [], sim_en=True, target_onnx_opset=17)
        default_opset = next(o.version for o in fp16_model.opset_import if o.domain in {"", "ai.onnx"})
        self.assertEqual(default_opset, 17)
        gelu = [n for n in fp16_model.graph.node if n.op_type == "Gelu"]
        self.assertEqual(len(gelu), 1)
        self.assertEqual(gelu[0].domain, "com.microsoft")
        self.assertFalse(gelu[0].attribute)
        onnx.checker.check_model(fp16_model, full_check=True)

        # RotaryEmbedding requires ai.onnx >= 23, so opset 21 must keep com.microsoft.
        rotary_graph = helper.make_graph(
            [
                helper.make_node(
                    "RotaryEmbedding",
                    ["x", "pos", "cos", "sin"],
                    ["y"],
                    name="rope",
                    domain="com.microsoft",
                )
            ],
            "rope_opset21",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8]),
                helper.make_tensor_value_info("pos", TensorProto.INT64, [1]),
                helper.make_tensor_value_info("cos", TensorProto.FLOAT, [4, 4]),
                helper.make_tensor_value_info("sin", TensorProto.FLOAT, [4, 4]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8])],
        )
        rotary_model = helper.make_model(
            rotary_graph,
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )
        self.assertEqual(convert_microsoft_ops_to_ai_onnx(rotary_model), 0)
        self.assertEqual(rotary_model.graph.node[0].domain, "com.microsoft")

    def test_repair_avoids_duplicate_names_and_refreshes_stale_value_info(self):
        """Repeated repair keeps node names unique and replaces stale intermediate value_info."""
        cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [1, 4])
        x_fp32 = helper.make_tensor_value_info("x_fp32", TensorProto.FLOAT, [1, 4])
        x_fp16 = helper.make_tensor_value_info("x_fp16", TensorProto.FLOAT16, [1, 4])
        out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 4])
        c_fp16 = helper.make_tensor("c_fp16", TensorProto.FLOAT16, [1], [0.0])

        nodes = [
            # Pre-existing Cast with the first generated name prefix to test collision avoidance.
            helper.make_node("Cast", ["x_fp32"], ["pre_cast"], name="xslim_fp16_cast_0_0", to=TensorProto.FLOAT),
            helper.make_node("Where", ["cond", "c_fp16", "pre_cast"], ["w1"], name="where_1"),
            helper.make_node("Where", ["cond", "c_fp16", "w1"], ["w2"], name="where_2"),
            helper.make_node("Add", ["x_fp16", "w2"], ["out"], name="add_out"),
        ]
        # Intentionally inject stale FLOAT16 annotations on tensors whose true type is FLOAT.
        stale_vi = [
            helper.make_tensor_value_info("w1", TensorProto.FLOAT16, [1, 4]),
            helper.make_tensor_value_info("w2", TensorProto.FLOAT16, [1, 4]),
        ]
        graph = helper.make_graph(nodes, "stale_vi_graph", [cond, x_fp32, x_fp16], [out], [c_fp16], value_info=stale_vi)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
        model.ir_version = 9

        repaired = repair_fp16_dtype_mismatches(model)
        self.assertGreater(repaired, 0)

        node_names = [n.name for n in model.graph.node]
        self.assertEqual(len(node_names), len(set(node_names)))
        # Directly passes strict full_check without stripping value_info.
        onnx.checker.check_model(model, full_check=True)
        # Second invocation is a no-op and preserves uniqueness.
        self.assertEqual(repair_fp16_dtype_mismatches(model), 0)

    def test_repair_handles_high_fanout_mismatches_within_few_passes(self):
        """Sweeping independent mismatches repairs >100 consumers in bounded iterations."""
        x_fp32 = helper.make_tensor_value_info("x_fp32", TensorProto.FLOAT, [1, 4])
        x_fp16 = helper.make_tensor_value_info("x_fp16", TensorProto.FLOAT16, [1, 4])
        out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 4])

        nodes = []
        prev = "x_fp16"
        num_layers = 105
        for idx in range(num_layers):
            next_name = "out" if idx == num_layers - 1 else f"h_{idx}"
            nodes.append(helper.make_node("Mul", [prev, "x_fp32"], [next_name], name=f"mul_{idx}"))
            prev = next_name

        graph = helper.make_graph(nodes, "fanout_graph", [x_fp32, x_fp16], [out])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
        model.ir_version = 9

        repaired = repair_fp16_dtype_mismatches(model, max_iterations=10)
        self.assertEqual(repaired, num_layers)
        cast_nodes = [n for n in model.graph.node if n.op_type == "Cast"]
        self.assertEqual(len(cast_nodes), 1)
        node_names = [n.name for n in model.graph.node]
        self.assertEqual(len(node_names), len(set(node_names)))
        onnx.checker.check_model(model, full_check=True)

    def test_convert_keeps_numerics(self):
        """The fp16 model stays numerically close to fp32 on the CPU execution provider."""
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime is not installed")
        model = _make_layernorm_like_model()
        fp16_model = convert_to_fp16_onnx_model(model, [], [], sim_en=True, target_onnx_opset=24)
        feed = {"X": np.random.default_rng(0).standard_normal((1, 4)).astype(np.float32)}
        ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)[0]
        got = ort.InferenceSession(fp16_model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)[0]
        a, b = ref.ravel().astype(np.float64), got.ravel().astype(np.float64)
        cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        self.assertGreater(cosine, 0.999)


if __name__ == "__main__":
    unittest.main()
