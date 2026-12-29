"""Consumer-specific ONNX lowering. Synthetic inputs exercise semantics, not task accuracy."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import xslim
from xslim.calibration_v2.replay import session
from xslim.mixed import apply_plan


def graph(nodes, weights, inputs, outputs):
    def ports(items):
        return [h.make_tensor_value_info(name, T.FLOAT, shape) for name, shape in items.items()]

    initializers = [nh.from_array(np.asarray(value, np.float32), name) for name, value in weights.items()]
    return h.make_model(h.make_graph(nodes, "mixed", ports(inputs), ports(outputs), initializers),
                        opset_imports=[h.make_opsetid("", 18)], ir_version=9)


def config(**routes):
    return {"schema_version": 3, "precision_policy": {
        "default": "fp32",
        "profiles": {"projection": {"mode": "dynamic_int8"}, "compact": {"mode": "weight_only_int8"},
                     "scalar": {"mode": "weight_only_int8", "weight": {"granularity": "per_tensor"}},
                     "static": {"mode": "static_int8"}},
        "rules": [{"id": name, "match": {"name": name}, "use": mode} for name, mode in routes.items()],
    }}


class TestMixedV3(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_shared_activation_and_weight_have_independent_consumers(self):
        # Scale is exactly 1 for the all-zero column. Rounding includes both signs of a tie.
        w = np.array([[127, 0, 0.5], [2.5, 0, -127]], dtype=np.float32)
        names = ["query", "key", "compact", "compact2", "original", "half"]
        m = graph([h.make_node("MatMul", ["x", "w"], [name], name=name) for name in names],
                  {"w": w}, {"x": [1, 2]}, {name: [1, 3] for name in names})
        m.opset_import.append(h.make_opsetid("unused.domain", 1))
        m.graph.node[0].metadata_props.add(key="annotation", value="keep")
        source = m.SerializeToString()
        cfg = config(query="projection", key="projection", compact="compact", compact2="compact", half="fp16")
        result = xslim.quantize_onnx_model(cfg, m, self.root / "out.onnx")
        report = json.loads((self.root / "out.report.json").read_text())
        self.assertEqual(source, m.SerializeToString())
        self.assertEqual([(o.domain, o.version) for o in result.opset_import], [("", 18)])
        self.assertEqual(report["op_counts"]["DynamicQuantizeLinear"], 1)
        self.assertEqual(report["op_counts"]["DequantizeLinear"], 1)
        self.assertEqual(report["op_counts"]["MatMulInteger"], 2)
        self.assertEqual(report["storage"], {"source_fp32_weight_bytes": 24, "retained_fp32_weight_bytes": 24,
                                             "int8_code_bytes": 6, "int8_code_tensors": 1})
        self.assertEqual(report["realized_coverage"]["weight_only_int8"], 2)
        nodes = {n.name: n for n in result.graph.node}
        self.assertEqual(nodes["query"].metadata_props, m.graph.node[0].metadata_props)
        self.assertEqual(nodes["original"].input, ["x", "w"])
        self.assertEqual(nodes["compact"].input[0], "x")
        self.assertEqual(nodes["compact"].input[1], nodes["compact2"].input[1])
        codes = {item["codes"] for item in report["realized"] if "codes" in item}
        self.assertEqual(codes, {nodes["query"].input[1]})
        params = {p.name: nh.to_array(p) for p in result.graph.initializer}
        coded = params[codes.pop()]
        np.testing.assert_array_equal(coded, [[127, 0, 0], [2, 0, -127]])
        np.testing.assert_array_equal(params[report["realized"][0]["scale"]], np.ones(3, np.float32))
        x = np.array([[0., 1.]], np.float32)
        outputs = session(result).run(None, {"x": x})
        for value in outputs[:4]:
            np.testing.assert_allclose(value, x @ coded, atol=1e-5, rtol=1e-6)
        np.testing.assert_array_equal(outputs[4], x @ w)
        self.assertEqual(report["realized"][-1]["inputs"], ["FLOAT16", "FLOAT16"])

    def test_half_rejects_overflowing_constant_before_cast_without_changing_a_float_branch(self):
        # CPU EP can fold Cast and promote Add to float. Check the literal before runtime optimization.
        from onnx.reference import ReferenceEvaluator

        def add_constant(attrs):
            return graph([
                h.make_node("Constant", [], ["k"], name="constant", **attrs),
                h.make_node("Add", ["x", "k"], ["y"], name="add"),
                h.make_node("Add", ["x", "k"], ["float"], name="bypass"),
            ], {}, {"x": [1]}, {"y": [1], "float": [1]})

        cfg = config(add="fp16")
        for attrs in ({"value": nh.from_array(np.array([1e7], np.float32))},
                      {"value_float": -1e7}, {"value_floats": [1e7]}):
            m = add_constant(attrs)
            with self.subTest(field=next(iter(attrs))), self.assertRaisesRegex(ValueError, "outside representable range"):
                apply_plan(m, xslim.plan_model(m, cfg), cfg)
            # Literal range does not affect FP32 consumers.
            out, _ = apply_plan(m, xslim.plan_model(m, config()), config())
            self.assertEqual(out.graph.node[0], m.graph.node[0])

        m = add_constant({"value_floats": [1.0002]})
        out, _ = apply_plan(m, xslim.plan_model(m, cfg), cfg)
        self.assertEqual(out.graph.node[0], m.graph.node[0])
        y, bypass = ReferenceEvaluator(out).run(None, {"x": np.array([1.], np.float32)})
        np.testing.assert_array_equal(y, np.array([2.], np.float32))
        np.testing.assert_array_equal(bypass, np.float32(1) + np.array([1.0002], np.float32))

    def test_invalid_weights_cannot_be_published_as_successful_quantization(self):
        for bad in (float("nan"), float("inf"), np.finfo(np.float32).smallest_subnormal):
            with self.subTest(weight=bad):
                m = graph([h.make_node("MatMul", ["x", "w"], ["y"], name="proj")],
                          {"w": [[bad]]}, {"x": [1, 1]}, {"y": [1, 1]})
                out = self.root / "invalid.onnx"
                with self.assertRaisesRegex(ValueError, "INT8 weight"):
                    xslim.quantize_onnx_model(config(proj="projection"), m, out)
                self.assertFalse(out.exists())

    def test_weight_axes_and_per_tensor_do_not_alias(self):
        # A transposed Gemm and ordinary MatMul share storage but require different output axes.
        w = np.array([[.125, 1, -.2], [3, -2, .5]], np.float32)
        nodes = [h.make_node("Gemm", ["a", "w"], ["y"], transB=1, name="g"),
                 h.make_node("MatMul", ["x", "w"], ["z"], name="m"),
                 h.make_node("MatMul", ["x", "w"], ["t"], name="t"),
                 h.make_node("Conv", ["u", "filter"], ["v"], name="conv"),
                 h.make_node("ConvTranspose", ["v", "filter"], ["out"], name="deconv")]
        m = graph(nodes, {"w": w, "filter": w[:, :, None, None]},
                  {"a": [1, 3], "x": [1, 2], "u": [1, 3, 1, 1]},
                  {"y": [1, 2], "z": [1, 3], "t": [1, 3], "out": [1, 3, 1, 1]})
        cfg = config(g="compact", m="compact", t="scalar", conv="compact", deconv="compact")
        out, report = apply_plan(m, xslim.plan_model(m, cfg), cfg)
        self.assertNotIn("DynamicQuantizeLinear", report["op_counts"])
        self.assertEqual(len({i["codes"] for i in report["realized"]}), 5)
        params = {p.name: nh.to_array(p) for p in out.graph.initializer}
        for item, axis in zip(report["realized"], [0, 1, None, 0, 1], strict=True):
            scale = np.max(abs(w), axis=None if axis is None else 1 - axis) / np.float32(127)
            np.testing.assert_array_equal(params[item["scale"]], scale)
        self.assertNotIn("w", params)
        self.assertNotIn("filter", params)
        x = np.array([[.5, -2]], np.float32)
        a = np.array([[.25, 2, -.75]], np.float32)
        results = session(out).run(None, {"a": a, "x": x, "u": a[:, :, None, None]})
        row, col, scalar = [params[i["scale"]] for i in report["realized"][:3]]
        wr, wc, wt = [np.rint(w / s) * s for s in (row[:, None], col, scalar)]
        for value, expected in zip(results, (a @ wr.T, x @ wc, x @ wt, (a @ wr.T @ wc)[:, :, None, None]), strict=True):
            np.testing.assert_allclose(value, expected, atol=1e-6, rtol=1e-6)

    def test_static_weight_axis_and_int32_bias_must_match_after_splicing(self):
        shape = [1, 2, 1, 2]
        m = graph([h.make_node("Conv", ["x", "w", "b"], ["y"], name="conv", kernel_shape=[1, 1])],
                  {"w": np.array([[.2, -.3], [-.6, .1]]).reshape(2, 2, 1, 1), "b": [.1, -.4]},
                  {"x": shape}, {"y": shape})
        x = np.array([[[[.35, .16]], [[.26, -.12]]]], np.float32)
        np.save(self.root / "data.npy", x)
        listing = self.root / "conv.txt"
        listing.write_text("data.npy\n" * 10)
        cfg = config(conv="static")
        cfg["precision_policy"]["profiles"]["static"].update(weight={"granularity": "per_channel"},
                                                              bias={"dtype": "int32"})
        cfg["quantization_parameters"] = {"finetune_level": 0}
        cfg["calibration_parameters"] = {
            "calibration_device": "cpu", "calibration_type": "minmax", "calibration_step": 10,
            "input_parameters": [{"input_name": "x", "file_type": "npy", "data_list_path": str(listing)}]}
        plan = xslim.plan_model(m, cfg)
        out, _ = apply_plan(m, plan, cfg)
        dq = {n.output[0]: n for n in out.graph.node if n.op_type == "DequantizeLinear"}
        act, weight, bias = (dq[name] for name in next(n for n in out.graph.node if n.name == "conv").input)
        params = {init.name: init for init in out.graph.initializer}
        self.assertEqual(list(params[act.input[1]].dims), [])
        self.assertEqual(params[bias.input[0]].data_type, T.INT32)
        self.assertTrue(np.isfinite(session(out).run(None, {"x": x})[0]).all())
        # Equal input/output channel counts hide a wrong axis from a shape-only check.
        axis = next(a for a in weight.attribute if a.name == "axis")
        with patch("xslim.mixed._materialize", return_value=out):
            axis.i = 1
            with self.subTest("weight_axis"), self.assertRaisesRegex(ValueError, "weight axis"):
                apply_plan(m, plan, cfg)
            axis.i = 0
            zero = params[bias.input[2]]
            zero.CopyFrom(nh.from_array(np.ones(2, np.int32), zero.name))
            with self.subTest("bias_zero_point"), self.assertRaisesRegex(ValueError, "INT32 bias"):
                apply_plan(m, plan, cfg)

    def test_progressive_cache_is_bound_to_actual_prefix_and_all_side_inputs(self):
        # Same W feeds two static groups and a dynamic projection. The residual must not contract into a cycle.
        m = graph([
            h.make_node("MatMul", ["x", "w"], ["a"], name="pre"),
            h.make_node("MatMul", ["a", "w"], ["b"], name="proj"),
            h.make_node("Relu", ["b"], ["c"], name="half"),
            h.make_node("Add", ["c", "a"], ["d"], name="sum"),
            h.make_node("MatMul", ["d", "w"], ["y"], name="post"),
        ], {"w": [[.23, .56], [1.94, -2.63]]}, {"x": [1, 2]}, {"y": [1, 2]})
        x = np.array([[.35, .16]], np.float32)
        np.save(self.root / "data.npy", x)
        listing = self.root / "data.txt"
        listing.write_text("data.npy\n" * 10)
        cache = self.root / "regions"
        from xslim.static_ppq import quantize_region

        observed = []

        def record(fragment, profiles, batches, settings):
            observed.append(batches[0])
            return quantize_region(fragment, profiles, batches, settings)

        def convert(source, projection, directory=cache):
            cfg = config(pre="static", proj=projection, half="fp16", sum="static", post="static")
            cfg["quantization_parameters"] = {"finetune_level": 0}
            cfg["calibration_parameters"] = {
                "source": source, "calibration_device": "cpu", "calibration_type": "minmax", "calibration_step": 10,
                "input_parameters": [{"input_name": "x", "file_type": "npy", "data_list_path": str(listing)}]}
            plan = xslim.plan_model(m, cfg)
            self.assertEqual(plan["static_regions"], [[0], [3, 4]])
            with patch("xslim.static_ppq.quantize_region", side_effect=record):
                converted, report = apply_plan(m, plan, cfg, region_cache=directory)
            return converted, [region["cache"] for region in report["regions"]]

        progressive, status = convert("progressive", "projection")
        self.assertEqual(status, ["miss", "miss"])
        self.assertEqual(set(observed[-1]), {"/a", "/c"})
        # Boundary values must come from the converted prefix, not independent float replay.
        exposed = onnx.shape_inference.infer_shapes(progressive)
        actual = session(onnx.utils.Extractor(exposed).extract_model(["x"], ["a", "c"])).run(None, {"x": x})
        for port, expected in zip(["/a", "/c"], actual, strict=True):
            np.testing.assert_array_equal(observed[-1][port], expected)
        self.assertEqual(convert("progressive", "projection"), (progressive, ["hit", "hit"]))
        self.assertEqual(len(observed), 2)
        candidate, status = convert("progressive", "fp32")
        self.assertEqual(status, ["hit", "miss"])
        self.assertFalse(np.array_equal(observed[-1]["/c"], actual[1]))
        self.assertEqual(convert("progressive", "fp32", None)[0], candidate)
        _, status = convert("reference", "projection")
        self.assertEqual(status, ["miss", "miss"])
        w = nh.to_array(m.graph.initializer[0])
        np.testing.assert_allclose(observed[-1]["/c"], np.maximum(x @ w @ w, 0), rtol=1e-6, atol=1e-6)
        self.assertEqual(convert("reference", "fp32")[1], ["hit", "hit"])
        for path in cache.glob("*.onnx"):
            path.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "EVIDENCE_MISMATCH"):
            convert("progressive", "projection")
