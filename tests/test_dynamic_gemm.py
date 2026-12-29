"""Gemm is a dynamic projection over logical A and B followed by FP32 arithmetic."""
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from xslim import plan_model
from xslim.calibration_v2.replay import session
from xslim.mixed import apply_plan


def config(granularity="per_tensor"):
    return {"schema_version": 3, "precision_policy": {
        "default": "dyn", "profiles": {"dyn": {"mode": "dynamic_int8", "activation": {"granularity": granularity}}}}}


def matrix(name, shape):
    return h.make_tensor_value_info(name, T.FLOAT, shape)


def gemm(w, c=None, *, runtime=False, empty=False, **attrs):
    k, n = w.shape
    inputs = [matrix("x", [k, "M"] if attrs.get("transA") else ["M", k])]
    initializers = [nh.from_array(w.T if attrs.get("transB") else w, "w")]
    args = ["x", "w"]
    if c is not None:
        args.append("c")
        if runtime:
            inputs.append(matrix("c", c.shape))
        else:
            initializers.append(nh.from_array(c, "c"))
    elif empty:
        args.append("")
    op = h.make_node("Gemm", args, ["y"], name="project", **attrs)
    op.metadata_props.add(key="origin", value="linear")
    graph = h.make_graph([op], "gemm", inputs, [matrix("y", ["M", n])], initializers)
    return h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 17)])


def reference(x, w, per_token=False, per_column=True):
    # Quantize the logical matrices in NumPy and use exact int64 products.
    axis = 1 if per_token else None
    lo = np.minimum(0, x.min(axis=axis, keepdims=True))
    hi = np.maximum(0, x.max(axis=axis, keepdims=True))
    sx = np.where(hi > lo, (hi - lo) / np.float32(255), np.float32(1))
    zx = np.rint(-lo / sx).clip(0, 255).astype(np.int64)
    qx = (np.rint(x / sx).astype(np.int64) + zx).clip(0, 255)
    sw = np.max(np.abs(w), axis=0 if per_column else None) / np.float32(127)
    sw = np.where(sw == 0, np.float32(1), sw)
    qw = np.rint(w / sw).clip(-127, 127).astype(np.int64)
    return ((qx - zx) @ qw).astype(np.float32) * (sx * sw)


class DynamicGemmTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-51, 53, 204], [1, 0, 2]], np.float32)
        self.w = np.array([[3, 0, -1, 0], [-.125, .1, 0, 0], [0, 0, .25, 0]], np.float32)

    def test_default_classifier_uses_standard_fusible_chain(self):
        c = np.arange(4, dtype=np.float32)
        m = gemm(self.w, c, transB=1)
        before = m.SerializeToString()
        cfg = config()
        del cfg["precision_policy"]["profiles"]["dyn"]["activation"]
        result, report = apply_plan(m, plan_model(m, cfg), cfg)
        self.assertEqual(before, m.SerializeToString())
        self.assertEqual(result.graph.output, m.graph.output)
        self.assertEqual([node.op_type for node in result.graph.node],
                         ["DynamicQuantizeLinear", "MatMulInteger", "Cast", "Mul", "Mul", "Add"])
        self.assertTrue(all(n.domain == "" for n in result.graph.node))
        self.assertEqual(result.graph.node[1].name, "project")
        self.assertEqual(result.graph.node[1].metadata_props, m.graph.node[0].metadata_props)
        item, = report["realized"]
        self.assertEqual(item["source_op_type"], "Gemm")
        self.assertEqual(item["activation_granularity"], "per_tensor")
        self.assertEqual(item["nodes"], [n.name for n in result.graph.node])
        parameters = {w.name: nh.to_array(w) for w in result.graph.initializer}
        self.assertNotIn("w", parameters)
        self.assertEqual(parameters[item["codes"]].shape, (3, 4))
        self.assertEqual(parameters[item["scale"]].shape, (4,))
        np.testing.assert_allclose(session(result).run(None, {"x": self.x})[0], reference(self.x, self.w) + c,
                                   rtol=1e-6, atol=1e-5)

    def test_logical_rows_transposes_and_broadcast_tail(self):
        for granularity in ("per_tensor", "per_token"):
            cfg = config(granularity)
            ref = reference(self.x, self.w, per_token=granularity == "per_token")
            for ta, tb, shape in [(0, 0, ()), (0, 1, (1,)), (1, 0, (4,)), (1, 1, (1, 1)),
                                  (1, 0, (2, 1)), (0, 1, (1, 4)), (1, 1, (2, 4))]:
                with self.subTest(transA=ta, transB=tb, shape=shape, granularity=granularity):
                    c = np.linspace(-2, 3, int(np.prod(shape)), dtype=np.float32).reshape(shape)
                    m = gemm(self.w, c, runtime=True, transA=ta, transB=tb, alpha=-.75, beta=.5)
                    result, report = apply_plan(m, plan_model(m, cfg), cfg)
                    self.assertEqual(result.graph.input, m.graph.input)
                    self.assertEqual(report["realized"][0]["activation_granularity"], granularity)
                    self.assertEqual(report["realized"][0]["axis"], 1)
                    y, = session(result).run(None, {"x": self.x.T if ta else self.x, "c": c})
                    np.testing.assert_allclose(y, -.75 * ref + .5 * c, rtol=1e-6, atol=1e-5)

    def test_optional_bias_never_emits_a_phantom_input(self):
        cfg = config()
        for empty, alpha in [(False, 0.), (True, -1.)]:
            m = gemm(self.w, empty=empty, alpha=alpha, beta=5.)
            result, report = apply_plan(m, plan_model(m, cfg), cfg)
            self.assertNotIn("Add", report["op_counts"])
            runner = session(result)
            for x in (self.x, self.x[:1]):
                y, = runner.run(None, {"x": x})
                np.testing.assert_allclose(y, alpha * reference(x, self.w), rtol=1e-6, atol=1e-5)

    def test_shared_square_weight_requires_distinct_physical_layouts(self):
        w = self.w[:, :3]
        m = gemm(w)
        for name in ("transposed", "compact", "token"):
            m.graph.node.append(h.make_node("Gemm", ["x", "w"], [name], name=name, transB=1))
            m.graph.output.append(matrix(name, ["M", 3]))
        cfg = config()
        policy = cfg["precision_policy"]
        policy["profiles"].update(compact={"mode": "weight_only_int8"},
                                  token={"mode": "dynamic_int8", "activation": {"granularity": "per_token"}})
        for profile in policy["profiles"].values():
            profile["weight"] = {"granularity": "per_tensor"}
        policy["rules"] = [{"id": name, "match": {"name": name}, "use": name} for name in ("compact", "token")]
        result, report = apply_plan(m, plan_model(m, cfg), cfg)
        normal, transposed, compact, token = report["realized"]
        self.assertEqual(normal["codes"], compact["codes"])
        self.assertNotEqual(normal["codes"], transposed["codes"])
        self.assertEqual(token["codes"], transposed["codes"])
        self.assertEqual(report["op_counts"]["DynamicQuantizeLinear"], 1)
        y, yt, yw, yr = session(result).run(None, {"x": self.x})
        np.testing.assert_allclose(y, reference(self.x, w, per_column=False), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(yt, reference(self.x, w.T, per_column=False), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(yr, reference(self.x, w.T, per_token=True, per_column=False), rtol=1e-6, atol=1e-5)
        sw = np.max(abs(w)) / np.float32(127)
        np.testing.assert_allclose(yw, self.x @ (np.rint(w.T / sw) * sw), rtol=1e-6, atol=1e-5)

    def test_realization_checks_both_fp32_coefficients(self):
        m = gemm(self.w, np.arange(4, dtype=np.float32), alpha=-.75, beta=.5)
        cfg = config()
        plan = plan_model(m, cfg)
        result, _ = apply_plan(m, plan, cfg)
        scalars = [t for t in result.graph.initializer if not t.dims and t.data_type == T.FLOAT]
        self.assertEqual(len(scalars), 2)
        with patch("xslim.mixed._materialize", return_value=result):
            for t in scalars:
                saved = t.raw_data
                t.raw_data = np.float32(2).tobytes()
                with self.subTest(scalar=t.name), self.assertRaisesRegex(ValueError, "Incorrect Gemm multiplier"):
                    apply_plan(m, plan, cfg)
                t.raw_data = saved

    def test_invalid_gemm_attributes_and_shapes_are_rejected_before_rewrite(self):
        wrong_k = gemm(self.w, transA=1, transB=1)
        wrong_k.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
        wrong_rows = gemm(self.w, np.ones((2, 4), np.float32), transA=1)
        wrong_rows.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 4
        duplicate = gemm(self.w, alpha=1.)
        duplicate.graph.node[0].attribute.append(h.make_attribute("alpha", 3.))
        cases = {
            "K after both transposes": wrong_k,
            "excess K stored as B columns": gemm(np.ones((66312, 2), np.float32), transB=1),
            "bias row mismatch": wrong_rows,
            "bias column mismatch": gemm(self.w, np.ones(3, np.float32)),
            "runtime bias increases rank": gemm(self.w, np.ones((1, 2, 4), np.float32), runtime=True),
            "transA flag": gemm(self.w, transA=-1),
            "transB flag": gemm(self.w, transB=2),
            "invalid transpose type": gemm(self.w, transB=1.),
            "invalid coefficient type": gemm(self.w, alpha="not_float"),
            "duplicate coefficient": duplicate,
            "infinite coefficient": gemm(self.w, alpha=float("inf")),
            "NaN coefficient": gemm(self.w, beta=float("nan")),
        }
        for case, m in cases.items():
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, "UNSUPPORTED"):
                plan_model(m, config())

    def test_v2_matmul_retains_annotations_only_on_the_corresponding_dot(self):
        m = gemm(self.w)
        annotated = m.graph.node[0]
        annotated.op_type = "MatMul"
        annotated.doc_string = "source projection"
        m.graph.node.append(h.make_node("MatMul", ["x", "w"], ["second"], name="other"))
        m.graph.output.append(matrix("second", ["M", 4]))
        cfg = {"schema_version": 2, "precision_policy": {"default": "int8", "int8_mode": "dynamic"}}
        result, _ = apply_plan(m, plan_model(m, cfg), cfg)
        for n in result.graph.node:
            if n.name == "project":
                self.assertEqual(n.op_type, "MatMulInteger")
                self.assertEqual(n.doc_string, annotated.doc_string)
                self.assertEqual(n.metadata_props, annotated.metadata_props)
            else:
                self.assertFalse(n.HasField("doc_string"))
                self.assertEqual(len(n.metadata_props), 0)

    def test_v2_and_variable_rhs_remain_ineligible(self):
        m = gemm(self.w)
        old = {"schema_version": 2, "precision_policy": {"default": "int8", "int8_mode": "dynamic", "fallback": ["fp32"]}}
        self.assertEqual(plan_model(m, old)["nodes"][0]["precision"], "fp32")
        m.graph.input.append(matrix("w", self.w.shape))
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED"):
            plan_model(m, config())
