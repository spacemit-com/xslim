"""Contract tests for v2 graph planning and true mixed-precision export."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper

import xslim
from xslim.precision import inspect_model, plan_model


def model(nodes, inputs=("x",), outputs=("y",), weights=None):
    def vi(name):
        return h.make_tensor_value_info(name, T.FLOAT, ["batch", 2])

    return h.make_model(h.make_graph(nodes, "tiny", list(map(vi, inputs)), list(map(vi, outputs)),
                                     [numpy_helper.from_array(v, k) for k, v in (weights or {}).items()]),
                        ir_version=9, opset_imports=[h.make_opsetid("", 17)])


def config(route, default="fp32", rules=()):
    return {"schema_version": 2, "precision_policy": {"int8_mode": route, "default": default, "rules": list(rules)}}


def rule(name, use, **kwargs):
    return {"id": name, "use": use, "match": {"name": name}, **kwargs}


def matmuls():
    return model([h.make_node("MatMul", ["x", "w"], ["a"], name="ffn"),
                  h.make_node("Relu", ["a"], ["b"], name="act"),
                  h.make_node("MatMul", ["b", "w"], ["y"], name="final")],
                 weights={"w": np.array([[1.0, -.25], [.5, 1.0]], dtype=np.float32)})


class TestPrecisionV2(unittest.TestCase):
    def test_strict_contract_and_lock(self):
        m = matmuls()
        for cfg in (config("none", "int8"), config("static", rules=[rule("act", "dyn_int8")]),
                    config("dynamic", rules=[rule("act", "int8")]),
                    config("dynamic", rules=[rule("gone", "fp16")]),
                    dict(config("none"), quantization_parameters={"precision_level": 4}),
                    dict(config("none"), typo=5)):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                plan_model(m, cfg)
        lock = {"id": "lock", "match": {"op_type": "MatMul"}, "use": "fp32", "locked": True}
        with self.assertRaisesRegex(ValueError, "LOCK_CONFLICT"):
            plan_model(m, config("none", rules=[lock, rule("ffn", "fp16")]))

    def test_residual_path_cannot_create_region_cycle(self):
        m = model([h.make_node("Relu", ["x"], ["a"], name="stem"),
                   h.make_node("Sigmoid", ["a"], ["s"], name="other"),
                   h.make_node("Add", ["a", "s"], ["b"], name="join"),
                   h.make_node("Relu", ["b"], ["y"], name="tail")])
        plan = plan_model(m, config("static", "int8", [rule("other", "fp16")]))
        self.assertEqual(plan["static_regions"], [[0], [2, 3]])

    def test_subgraph_is_intersection_of_reachability(self):
        m = model([h.make_node("Relu", ["x"], ["a"], name="start"),
                   h.make_node("Sigmoid", ["a"], ["s"], name="branch"),
                   h.make_node("Relu", ["a"], ["y"], name="end")], outputs=("s", "y"))
        r = {"id": "p", "match": {"subgraph": {"from": ["start"], "to": ["end"]}}, "use": "fp16"}
        self.assertEqual([n["precision"] for n in plan_model(m, config("none", rules=[r]))["nodes"]],
                         ["fp16", "fp32", "fp16"])

    def test_duplicate_and_anonymous_nodes_have_source_bound_ids(self):
        m = matmuls()
        m.graph.node[1].name = "ffn"
        m.graph.node[2].name = ""
        profile = inspect_model(m)
        self.assertEqual(profile["inputs"][0]["shape"], ["batch", 2])
        with self.assertRaisesRegex(ValueError, "AMBIGUOUS"):
            plan_model(m, config("none", rules=[rule("ffn", "fp16")]))
        r = {"id": "by_id", "match": {"node_id": profile["nodes"][1]["id"]}, "use": "fp16"}
        self.assertEqual(plan_model(m, config("none", rules=[r]))["nodes"][1]["precision"], "fp16")
        m.graph.node[0].op_type = "Gemm"
        with self.assertRaisesRegex(ValueError, "UNMATCHED"):
            plan_model(m, config("none", rules=[r]))

    def test_dynamic_requires_const_b(self):
        m = model([h.make_node("MatMul", ["q", "k"], ["y"], name="scores")], inputs=("q", "k"))
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED"):
            plan_model(m, config("dynamic", "int8"))
        cfg = config("dynamic", "int8")
        cfg["precision_policy"]["fallback"] = ["fp16"]
        self.assertEqual(plan_model(m, cfg)["nodes"][0]["precision"], "fp16")

    def test_actual_dynamic_with_fp16_and_fp32_shared_weight(self):
        m = matmuls()
        before = copy.deepcopy(m)
        cfg = config("dynamic", rules=[rule("ffn", "int8"), rule("act", "fp16"), rule("final", "fp32", locked=True)])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.onnx"
            result = xslim.quantize_onnx_model(cfg, m, str(out))
            self.assertEqual(before, m)
            self.assertEqual(onnx.load(out), result)
            ops = [n.op_type for n in result.graph.node]
            self.assertEqual(ops.count("DynamicQuantizeLinear"), 1)
            self.assertEqual(ops.count("MatMulInteger"), 1)
            self.assertEqual(ops.count("MatMul"), 1)
            self.assertGreaterEqual(ops.count("Cast"), 2)
            self.assertEqual({w.name: w.data_type for w in result.graph.initializer}["w"], T.FLOAT)
            opts = ort.SessionOptions()
            opts.add_session_config_entry("session.x64quantprecision", "1")
            ort_session = ort.InferenceSession(str(out), opts, providers=["CPUExecutionProvider"])
            # Keep pairwise u8*s8 sums within int16 so ORT 1.24.3 AVX2 non-VNNI
            # CPUs do not saturate when DynamicQuantizeMatMul omits b_zero_point.
            x = np.array([[-2.0, 3.0], [1.0, -1.0]], dtype=np.float32)
            w = numpy_helper.to_array(m.graph.initializer[0])
            np.testing.assert_allclose(ort_session.run(None, {"x": x})[0], np.maximum(x @ w, 0) @ w,
                                       rtol=0.03, atol=0.05)
            self.assertEqual(m.graph.output, result.graph.output)

    def test_fp16_preserves_shared_fp32_and_non_float_ports(self):
        m = matmuls()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.onnx"
            result = xslim.quantize_onnx_model(config("none", rules=[rule("ffn", "fp16")]), m, str(out))
            by_name = {n.name: n for n in result.graph.node}
            weights = {w.name: w.data_type for w in result.graph.initializer}
            self.assertEqual(weights[by_name["ffn"].input[1]], T.FLOAT16)
            self.assertEqual(weights[by_name["final"].input[1]], T.FLOAT)
            onnx.checker.check_model(result, full_check=True)

    def test_cli_json_and_alias_guard(self):
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "model.onnx"
            onnx.save(matmuls(), model_path)
            source = model_path.read_bytes()
            cfg = Path(td) / "config.json"
            cfg.write_text(json.dumps(dict(config("none", "fp16"), model_parameters={"onnx_model": "model.onnx"})))
            result = subprocess.run([sys.executable, "-m", "xslim", "plan", "-c", str(cfg), "--json"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)["result"]["int8_mode"], "none")
            with self.assertRaises(ValueError):
                xslim.quantize_onnx_model(str(cfg), output_path=str(model_path))
            self.assertEqual(model_path.read_bytes(), source)
            self.assertFalse(any(Path(td).glob("*.q.onnx")))



class TestBoundaryRules(unittest.TestCase):
    def test_float_source_to_int_shape_preserves_structural_result(self):
        x = h.make_tensor_value_info("x", T.FLOAT, [1, 4])
        s = h.make_tensor_value_info("s", T.INT64, [2])
        shape = h.make_node("Shape", ["x"], ["s"], name="shape0")
        m = h.make_model(h.make_graph([shape], "shape", [x], [s]), opset_imports=[h.make_opsetid("", 13)])
        decision = plan_model(m, config("static", "int8"))["nodes"][0]
        self.assertEqual(decision["precision"], "preserve")
        self.assertTrue(decision["locked"])

    def test_overridable_weights_are_not_fixed_by_planning(self):
        m = matmuls()
        m.graph.input.append(h.make_tensor_value_info("w", T.FLOAT, [2, 2]))
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED"):
            plan_model(m, config("dynamic", rules=[rule("ffn", "int8")]))

    def test_dynamic_cannot_ignore_asymmetric_request(self):
        cfg = config("dynamic", rules=[rule("ffn", "custom")])
        cfg["precision_policy"]["profiles"] = {"custom": {"mode": "int8", "weight": {"symmetric": False}}}
        with self.assertRaisesRegex(ValueError, "symmetric"):
            plan_model(matmuls(), cfg)

    def test_accumulator_overflow_is_filtered_before_dynamic_export(self):
        length = (2 ** 31 - 1) // (255 * 127)
        for k in [length, length + 1]:
            graph = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"])], "acc",
                                 [h.make_tensor_value_info("x", T.FLOAT, [1, k])],
                                 [h.make_tensor_value_info("y", T.FLOAT, [1, 1])],
                                 [numpy_helper.from_array(np.ones((k, 1), np.float32), "w")])
            m = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
            cfg = config("dynamic", "int8")
            cfg["precision_policy"]["fallback"] = ["fp32"]
            self.assertEqual(plan_model(m, cfg)["nodes"][0]["precision"], "int8" if k == length else "fp32")

    def test_shape_only_rule_and_float_index_rejected(self):
        x = h.make_tensor_value_info("x", T.FLOAT, [1, 2])
        shape = h.make_tensor_value_info("s", T.INT64, [2])
        m = h.make_model(h.make_graph([h.make_node("Shape", ["x"], ["s"])], "s", [x], [shape]))
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED"):
            plan_model(m, config("static", rules=[{"id": "shape", "match": {"op_type": "Shape"}, "use": "int8"}]))
        with self.assertRaises(ValueError):
            plan_model(matmuls(), config("dynamic", rules=[
                {"id": "w", "match": {"op_type": "MatMul", "constant_inputs": [1.0]}, "use": "int8"}]))

    def test_output_report_cannot_replace_input_config(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "trial.plan.json"
            cfg.write_text(json.dumps(config("none")))
            source = cfg.read_bytes()
            with self.assertRaises(ValueError):
                xslim.quantize_onnx_model(str(cfg), matmuls(), str(Path(td) / "trial.onnx"))
            self.assertEqual(cfg.read_bytes(), source)
            self.assertFalse((Path(td) / "trial.onnx").exists())

    def test_private_domain_op_prefix_is_not_proof_of_quantization(self):
        m = model([h.make_node("QLinearProxy", ["x"], ["y"], domain="model_custom")])
        m.opset_import.append(h.make_opsetid("model_custom", 1))
        self.assertEqual(plan_model(m, config("none"))["nodes"][0]["precision"], "fp32")

    def test_progressive_calibrates_downstream_from_realized_prefix(self):
        from unittest.mock import patch
        from xslim.static_ppq import quantize_region

        m = matmuls()
        cfg = config("static", "int8", [rule("act", "fp16")])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Avoid an exact 3:1 output ratio on the 255-step grid.
            batch = np.array([[1.0, 0.713]], dtype=np.float32)
            np.save(root / "data.npy", batch)
            (root / "samples.txt").write_text("data.npy\n" * 10)
            cfg["calibration_parameters"] = {
                "calibration_step": 10, "calibration_device": "cpu", "calibration_type": "minmax",
                "source": "progressive",
                "input_parameters": [{"input_name": "x", "data_list_path": str(root / "samples.txt"),
                                      "file_type": "npy"}],
            }
            cfg["quantization_parameters"] = {"finetune_level": 0}
            observed = []

            def trace(fragment, rules, batches, settings):
                observed.append(next(iter(batches[0].values())).copy())
                return quantize_region(fragment, rules, batches, settings)

            with patch("xslim.static_ppq.quantize_region", side_effect=trace):
                out = xslim.quantize_onnx_model(cfg, m, str(root / "stage.onnx"))
            self.assertEqual(len(observed), 2)
            self.assertFalse(np.array_equal(observed[1], batch @ numpy_helper.to_array(m.graph.initializer[0])))
            out.graph.output.append(h.make_tensor_value_info("b", T.FLOAT, [1, 2]))
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            actual = ort.InferenceSession(out.SerializeToString(), opts, providers=["CPUExecutionProvider"])
            np.testing.assert_allclose(observed[1], actual.run(["b"], {"x": batch})[0], rtol=0, atol=1e-6)

    def test_opset_split_sizes_preserve_source_node_and_integer_port(self):
        graph = h.make_graph([h.make_node("Split", ["x"], ["p", "q"], axis=1, split=[1, 2], name="split")],
                             "s", [h.make_tensor_value_info("x", T.FLOAT, [1, 3])],
                             [h.make_tensor_value_info(name, T.FLOAT, [1, size]) for name, size in [("p", 1), ("q", 2)]])
        m = h.make_model(graph, ir_version=7, opset_imports=[h.make_opsetid("", 12)])
        cfg = config("static", "fp16")
        with tempfile.TemporaryDirectory() as td:
            out = xslim.quantize_onnx_model(cfg, m, str(Path(td) / "out.onnx"))
        split, = [n for n in out.graph.node if n.name == "split"]
        lengths, = [v for v in out.graph.initializer if v.name == split.input[1]]
        np.testing.assert_array_equal(numpy_helper.to_array(lengths), [1, 2])
        self.assertEqual(lengths.data_type, T.INT64)
        self.assertEqual(len(m.graph.node[0].input), 1)
        session = ort.InferenceSession(out.SerializeToString(), providers=["CPUExecutionProvider"])
        data = np.array([[1., 2., 3.]], np.float32)
        p, q = session.run(None, {"x": data})
        np.testing.assert_array_equal(np.concatenate((p, q), axis=1), data)

    def test_opset_arbitrary_new_operation_is_not_a_parameter(self):
        from unittest.mock import patch
        from xslim.mixed import apply_plan

        m = matmuls()
        other = copy.deepcopy(m)
        other.graph.node.append(h.make_node("Identity", ["y"], ["misbound"]))
        cfg = dict(config("none"), model_parameters={"opset": 18})
        with patch("onnx.version_converter.convert_version", return_value=other):
            with self.assertRaisesRegex(ValueError, "identities"):
                apply_plan(m, plan_model(m, cfg), cfg)


    def test_fp16_folds_private_clip_bounds_but_preserves_public_constants(self):
        low = h.make_node("Constant", [], ["lo"], value=h.make_tensor("", T.FLOAT, [], [0]))
        high = h.make_node("Constant", [], ["hi"], value=h.make_tensor("", T.FLOAT, [], [6]))
        clip = h.make_node("Clip", ["x", "lo", "hi"], ["y"], name="clip")
        m = model([low, high, clip])
        m.graph.output.append(h.make_tensor_value_info("hi", T.FLOAT, []))
        with tempfile.TemporaryDirectory() as td:
            result = xslim.quantize_onnx_model(config("none", "fp16"), m, str(Path(td) / "out.onnx"))
        casts = {node.input[0] for node in result.graph.node if node.op_type == "Cast"}
        self.assertNotIn("lo", casts)
        self.assertIn("hi", casts)
        self.assertEqual(result.graph.node[0].attribute[0].t.data_type, T.FLOAT16)
        self.assertEqual(result.graph.node[1].attribute[0].t.data_type, T.FLOAT)
        self.assertEqual(m.graph.node[0].attribute[0].t.data_type, T.FLOAT)
        sess = ort.InferenceSession(result.SerializeToString(), providers=["CPUExecutionProvider"])
        y, upper = sess.run(None, {"x": np.array([[-1, 7]], np.float32)})
        np.testing.assert_array_equal(y, [[0, 6]])
        self.assertEqual(upper.dtype, np.float32)


    def test_shared_scalar_constant_crosses_only_once_into_half_island(self):
        m = model([
            h.make_node("Constant", [], ["c"], value=h.make_tensor("", T.FLOAT, [], [2.])),
            h.make_node("Add", ["x", "c"], ["mid"], name="add"),
            h.make_node("Mul", ["mid", "c"], ["y"], name="mul"),
            h.make_node("Add", ["x", "c"], ["skip"], name="other"),
        ], outputs=("y", "skip"))
        cfg = config("none", "fp16", [rule("other", "fp32", locked=True)])
        with tempfile.TemporaryDirectory() as td:
            out = xslim.quantize_onnx_model(cfg, m, str(Path(td) / "shared.onnx"))
        nodes = {node.name: node for node in out.graph.node}
        self.assertEqual(nodes["other"].input[1], "c")
        cast, = [node for node in out.graph.node if node.op_type == "Cast" and node.input[0] == "c"]
        self.assertEqual(nodes["add"].input[1], cast.output[0])
        self.assertEqual(nodes["mul"].input[1], cast.output[0])

    def test_fallback_reports_zero_real_dynamic_targets(self):
        m = model([h.make_node("MatMul", ["x", "scores"], ["y"])], inputs=("x", "scores"))
        cfg = config("dynamic", "int8")
        cfg["precision_policy"]["fallback"] = ["fp16"]
        coverage = plan_model(m, cfg)["coverage"]
        self.assertEqual(coverage["status"], "no_int8_target")
        self.assertIsNone(coverage["conv_weight_fraction"])
        self.assertEqual(coverage["int8_nodes"], 0)


    def test_opset_upgrade_must_not_publish_a_dropped_function(self):
        from unittest.mock import patch

        graph = h.make_graph([h.make_node("Split", ["x"], ["p", "q"], axis=1, split=[1, 2], name="split"),
                              h.make_node("Copy", ["q"], ["y"], domain="org.test", name="copy")], "with_function",
                             [h.make_tensor_value_info("x", T.FLOAT, [1, 3])],
                             [h.make_tensor_value_info("y", T.FLOAT, [1, 2])])
        fn = h.make_function("org.test", "Copy", ["x"], ["y"], [h.make_node("Identity", ["x"], ["y"])],
                             [h.make_opsetid("", 12)])
        m = h.make_model(graph, ir_version=9, functions=[fn],
                         opset_imports=[h.make_opsetid("", 12), h.make_opsetid("org.test", 1)])
        converted = onnx.version_converter.convert_version(m, 13)
        del converted.functions[:]
        with tempfile.TemporaryDirectory() as td, patch("onnx.version_converter.convert_version", return_value=converted):
            out = Path(td) / "missing.onnx"
            with self.assertRaisesRegex(ValueError, "FunctionProto"):
                xslim.quantize_onnx_model(config("static"), m, str(out))
            self.assertFalse(out.exists())


    def test_split_conversion_restores_source_annotations_after_mapping(self):
        from xslim.mixed import _normalized

        n = h.make_node("Split", ["x"], ["y", "u"], name="split", split=[1, 1], axis=1)
        m = model([n])
        m.opset_import[0].version = 12
        m.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 1
        m.graph.initializer.append(h.make_tensor("extra", T.FLOAT, [], [1]))
        for item in [m.graph, m.graph.node[0], m.graph.input[0], m.graph.output[0], m.graph.initializer[0]]:
            item.doc_string = "public provenance"
            if hasattr(item, "metadata_props"):
                item.metadata_props.add(key="source", value="test")
        out = _normalized(m, {"int8_mode": "static"}, None)
        for item in [out.graph, out.graph.node[0], out.graph.input[0], out.graph.output[0],
                     next(a for a in out.graph.initializer if a.name == "extra")]:
            self.assertEqual(item.doc_string, "public provenance")
            if hasattr(item, "metadata_props"):
                self.assertEqual([(e.key, e.value) for e in item.metadata_props], [("source", "test")])
