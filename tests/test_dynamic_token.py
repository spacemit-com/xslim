"""Per-row dynamic activations must not couple independent tokens or change weight storage."""
import unittest
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from xslim import plan_model
from xslim.mixed import apply_plan
from xslim.policy import read_config


def policy(granularity="per_token"):
    return {"schema_version": 3, "precision_policy": {
        "default": "rows", "profiles": {"rows": {"mode": "dynamic_int8",
                                                "activation": {"granularity": granularity}}}}}


def linear(version, shape):
    # Exact unit scales and nonzero column sums expose missing or mis-broadcast corrections.
    w = np.array([[127, 1], [1, 127], [-2, -4], [0, 0]], dtype=np.float32)
    g = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"], name="p")], "proj",
                     [h.make_tensor_value_info("x", T.FLOAT, shape)],
                     [h.make_tensor_value_info("y", T.FLOAT, [*shape[:-1], 2])], [nh.from_array(w, "w")])
    return h.make_model(g, ir_version=9, opset_imports=[h.make_opsetid("", version)])


def session(model, *, x64_precision=False):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    if x64_precision:
        opts.add_session_config_entry("session.x64quantprecision", "1")
    return ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])


class DynamicTokenTest(unittest.TestCase):
    def test_each_row_matches_independent_unsigned_quantization(self):
        cfg = policy()
        rows = np.array([[0, 0, 0, 0], [0, 2.5, 3.5, 255], [-12, -7, -1, -5], [1, 4, 5, 7],
                         [-1000, -7, 20, 2], [-2, 0, 0, 2]], np.float32)
        # The leading dimensions are not limited to batch and sequence.
        for opset, shape in [(13, [4]), (17, ["M", 4]), (18, ["B", "S", 4]), (24, [1, "B", "S", 4])]:
            with self.subTest(opset=opset):
                source = linear(opset, shape)
                model, report = apply_plan(source, plan_model(source, cfg), cfg)
                runner = session(model)
                w = nh.to_array(source.graph.initializer[0]).astype(np.int64)
                for count in ((1,) if len(shape) == 1 else (1, 6)):
                    dims = {1: (4,), 2: (count, 4), 3: (count, 1, 4), 4: (1, 1, count, 4)}
                    x = rows[:count].reshape(dims[len(shape)])
                    lo = np.minimum(0., x.min(axis=-1, keepdims=True))
                    hi = np.maximum(0., x.max(axis=-1, keepdims=True))
                    scale = np.where(hi == lo, np.float32(1), (hi - lo) / np.float32(255))
                    zp = np.rint(-lo / scale).clip(0, 255).astype(np.int64)
                    codes = np.clip(np.rint(x / scale).astype(np.int64) + zp, 0, 255)
                    ref = ((codes - zp) @ w).astype(np.float32) * scale
                    np.testing.assert_allclose(runner.run(None, {"x": x})[0], ref, rtol=1e-6, atol=1e-5)
                self.assertIn("activation_scale", report["realized"][0])

    def test_empty_leading_dimensions_preserve_output_shape(self):
        for version in (13, 14, 18, 24):
            with self.subTest(version=version):
                source = linear(version, ["B", "S", 4])
                cfg = policy()
                plan = plan_model(source, cfg)
                model, _ = apply_plan(source, plan, cfg)
                runner = session(model)
                for shape in ((0, 2, 4), (1, 0, 4), (0, 0, 4)):
                    out, = runner.run(None, {"x": np.empty(shape, dtype=np.float32)})
                    self.assertEqual(out.shape, (*shape[:-1], 2))
        with self.assertRaisesRegex(ValueError, "OPSET"):
            plan_model(source, {**cfg, "model_parameters": {"opset": 13}})

    def test_representable_dot_does_not_overflow_while_computing_range(self):
        source = linear(24, [2, 4])
        w = np.asarray([[.5, .25], [.25, .5]] * 2, np.float32)
        source.graph.initializer[0].CopyFrom(nh.from_array(w, "w"))
        cfg = policy()
        model, _ = apply_plan(source, plan_model(source, cfg), cfg)
        x = np.array([[3e38, -3e38, 0, 0], [0, 1, -1, 0]], np.float32)
        # Isolate FP32 range overflow from saturating pairwise U8S8 products on non-VNNI x86.
        # Limit ORT's weight rewrite to this single-consumer case (shared weights can collide).
        ref, = ReferenceEvaluator(model).run(None, {"x": x})
        out, = session(model, x64_precision=True).run(None, {"x": x})
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out, x @ w, rtol=.03, atol=1e-6)
        np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)

    def test_shared_input_distinguishes_granularity(self):
        source = linear(24, ["M", 4])
        for branch in ("other", "tensor"):
            source.graph.node.append(h.make_node("MatMul", ["x", "w"], [branch], name=branch))
            source.graph.output.append(h.make_tensor_value_info(branch, T.FLOAT, ["M", 2]))
        cfg = policy()
        cfg["precision_policy"]["profiles"]["whole"] = {"mode": "dynamic_int8"}
        cfg["precision_policy"]["rules"] = [{"id": "whole", "match": {"name": "tensor"}, "use": "whole"}]
        model, report = apply_plan(source, plan_model(source, cfg), cfg)
        self.assertEqual(report["op_counts"]["DynamicQuantizeLinear"], 1)
        self.assertEqual(report["op_counts"]["QuantizeLinear"], 1)
        self.assertEqual(report["storage"]["int8_code_tensors"], 1)
        s = session(model)
        x = np.array([[1, 2, -3, 0], [0, 0, 1e5, 0]], np.float32)
        a, b, tensor = s.run(None, {"x": x})
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:1], s.run(None, {"x": x[:1]})[0])
        self.assertFalse(np.allclose(a[0], tensor[0]))

    def test_verify_rejects_wrong_row_range_or_reshape(self):
        cfg = policy()
        source = linear(24, ["B", "S", 4])
        plan = plan_model(source, cfg)
        for kind in ("ReduceMin", "Clip", "Reshape"):
            model, _ = apply_plan(source, plan, cfg)
            n = next(n for n in model.graph.node if n.op_type == kind and (kind != "Reshape" or n.attribute))
            if kind == "ReduceMin":
                n.op_type = "ReduceMax"
            elif kind == "Clip":
                n.input[2] = n.input[1]
            else:
                n.attribute[0].i = 0
            with self.subTest(kind=kind), patch("xslim.mixed._materialize", return_value=model):
                with self.assertRaisesRegex(ValueError, "Invalid per-token"):
                    apply_plan(source, plan, cfg)

    def test_activation_option_is_specific_to_v3_dynamic(self):
        for mode in ("weight_only_int8", "static_int8"):
            cfg = policy()
            cfg["precision_policy"]["profiles"]["rows"]["mode"] = mode
            with self.assertRaises(ValueError):
                read_config(cfg)
        for invalid in ("per_channel", "auto"):
            with self.assertRaises(ValueError):
                read_config(policy(invalid))
