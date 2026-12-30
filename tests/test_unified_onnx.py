"""The public frontend must preserve intent when reading old model/config pairs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import platform
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import onnxruntime as ort

import xslim
from xslim.commands import execute


def port(name, shape):
    return h.make_tensor_value_info(name, T.FLOAT, shape)


def linear(op="MatMul", literal=False, trans=False):
    w = np.linspace(-1, 2, 12, dtype=np.float32).reshape(4, 3)
    t = nh.from_array(w.T if trans else w, "w")
    nodes = [h.make_node("Constant", [], ["w"], value=t, name="constant")] if literal else []
    nodes.append(h.make_node(op, ["x", "w"], ["y"], name="head", **({"transB": 1} if trans else {})))
    return xslim.make_onnx_model(h.make_graph(nodes, "projection", [port("x", [1, 4])],
                                            [port("y", [1, 3])], [] if literal else [t]), opset=18)


def session(m, *, x64_precision=False):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    # Keep conversion checks independent of saturating U8 x S8 sums on AVX2.
    # Opt in per graph: the ORT rewrite is incompatible with some models, including this LSTM.
    if x64_precision and platform.machine().lower() in ("amd64", "x86_64"):
        opts.add_session_config_entry("session.x64quantprecision", "1")
    return ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])


def v2(route):
    return {"schema_version": 2, "precision_policy": {"int8_mode": route, "default": "int8",
                                                     "fallback": ["fp16", "fp32"]}}


class UnifiedOnnx(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = np.array([[.2, -1., 2., .8]], np.float32)
        np.save(self.root / "x.npy", self.x)
        (self.root / "list.txt").write_text("x.npy\n" * 10)
        self.cal = {"input_parameters": [{"input_name": "x", "file_type": "npy",
                                          "data_list_path": str(self.root / "list.txt")}],
                    "calibration_step": 10, "calibration_device": "cpu", "calibration_type": "minmax"}

    def test_dynamic_migration_preserves_gemm_fallback_unless_upgraded(self):
        m = linear("Gemm")
        cfg = v2("dynamic")
        for mode, expected in [("compatible", "fp16"), ("upgrade", "dynamic_int8")]:
            out = xslim.onnx.migrate(cfg, mode=mode)
            p = xslim.onnx.plan(m, out)
            self.assertEqual(p["nodes"][0]["precision"], expected)
            self.assertEqual(p["coverage"]["status"], "no_int8_target" if mode == "compatible" else "planned")
            self.assertIsNone(p["coverage"]["conv_weight_fraction"])
        self.assertEqual(cfg, v2("dynamic"))

    def test_static_dtype_only_preserves_ppq_default(self):
        config = v2("static")
        config["precision_policy"].update(default="s", profiles={"s": {"mode": "int8", "weight": {"dtype": "int8"}}})
        config.update(calibration_parameters=self.cal, quantization_parameters={"finetune_level": 0})
        for op in ("MatMul", "Gemm"):
            m = linear(op)
            old = xslim.quantize_onnx_model(config, m, self.root / "before.onnx")
            new = xslim.onnx.quantize(m, xslim.onnx.migrate(config), self.root / "after.onnx")
            np.testing.assert_array_equal(session(new).run(None, {"x": self.x})[0],
                                          session(old).run(None, {"x": self.x})[0])

    def test_static_gemm_uses_realized_physical_weight_axis(self):
        policy = {"default": "s", "profiles": {"s": {"mode": "static_int8", "weight": {"granularity": "per_channel"}}}}
        cfg = {"schema_version": 3, "precision_policy": policy, "calibration_parameters": self.cal,
               "quantization_parameters": {"finetune_level": 0}}
        values = []
        for trans in (False, True):
            path = self.root / f"gemm-{trans}.onnx"
            m = xslim.onnx.quantize(linear("Gemm", trans=trans), cfg, path)
            values.append(session(m).run(None, {"x": self.x})[0])
            item, = json.loads(path.with_suffix(".report.json").read_text())["realized"]
            self.assertEqual(item["axis"], 0)
        np.testing.assert_array_equal(*values)

    def test_literal_matrix_becomes_quantizable_without_mutating_source(self):
        src = linear(literal=True)
        initial = src.SerializeToString()
        q = xslim.onnx.quantize(src, output_path=self.root / "q.onnx", preset="dynamic_int8")
        self.assertEqual(src.SerializeToString(), initial)
        self.assertIn("MatMulInteger", [n.op_type for n in q.graph.node])
        self.assertNotIn("Constant", [n.op_type for n in q.graph.node])
        np.testing.assert_allclose(session(q, x64_precision=True).run(None, {"x": self.x})[0],
                                   session(src).run(None, {"x": self.x})[0], rtol=.025, atol=.01)

    def test_optimize_tracks_aliases_and_retains_public_outputs(self):
        m = linear(literal=True)
        m.graph.node.insert(0, h.make_node("Identity", ["x"], ["z"], name="identity"))
        m.graph.node[-1].input[0] = "z"
        path = self.root / "src.onnx"
        onnx.save(m, path)
        dest = self.root / "simple.onnx"
        out = execute(["optimize", "-i", str(path), "-o", str(dest), "--external-data", "external"])
        self.assertTrue(Path(out["external_data"]).is_file())
        self.assertEqual([n.op_type for n in onnx.load(dest).graph.node], ["MatMul"])
        report = json.loads(Path(out["report"]).read_text())
        self.assertEqual(report["node_mapping"][0]["alias"], "x")
        self.assertEqual(report["node_mapping"][1]["initializer"], "w")
        inline = self.root / "inline.onnx"
        execute(["repack", "-i", str(dest), "-o", str(inline), "--external-data", "inline"])
        np.testing.assert_array_equal(session(onnx.load(inline)).run(None, {"x": self.x})[0],
                                      session(m).run(None, {"x": self.x})[0])
        m.graph.output.append(port("z", [1, 4]))
        self.assertEqual(xslim.onnx.optimize(m, self.root / "public.onnx").graph.output, m.graph.output)

    def test_named_backends_do_not_silently_switch_operator_domains(self):
        for op, expected in (("Attention", "QAttention"), ("LSTM", "DynamicQuantizeLSTM")):
            if op == "LSTM":
                x, y, weights, attrs = [2, 1, 4], [2, 1, 1, 3], [(1, 12, 4), (1, 12, 3), (1, 24)], {"hidden_size": 3}
            else:
                x = y = [1, 2, 4]
                weights, attrs = [(4, 12), (12,)], {"domain": "com.microsoft", "num_heads": 2}
            tensors = [nh.from_array(np.linspace(-.6, .6, np.prod(shape), dtype=np.float32).reshape(shape), f"w{i}")
                       for i, shape in enumerate(weights)]
            node = h.make_node(op, ["x", *(t.name for t in tensors)], ["y"], name="op", **attrs)
            m = xslim.make_onnx_model(h.make_graph([node], op, [port("x", x)], [port("y", y)], tensors), opset=18)
            if op == "Attention":
                m.opset_import.append(h.make_opsetid("com.microsoft", 1))
                with self.assertRaisesRegex(ValueError, "UNSUPPORTED_DOMAIN"):
                    xslim.onnx.plan(m, preset="dynamic_int8")
            else:
                plan = xslim.onnx.plan(m, preset="dynamic_int8")
                self.assertEqual(plan["coverage"]["status"], "no_int8_target")
            cfg = xslim.onnx.migrate({"quantization_parameters": {"precision_level": 3}})
            self.assertEqual(cfg["backend"], "ort")
            self.assertNotIn("precision_level", cfg["quantization_parameters"])
            out = xslim.onnx.quantize(m, cfg, self.root / f"{op}.onnx")
            self.assertIn(("com.microsoft", expected), [(n.domain, n.op_type) for n in out.graph.node])
            feed = {"x": np.linspace(-1, 1, 8, dtype=np.float32).reshape(x)}
            actual = session(out, x64_precision=op == "Attention").run(None, feed)[0]
            np.testing.assert_allclose(actual, session(m).run(None, feed)[0], atol=.025)
            cfg["precision_policy"]["rules"] = []
            with self.assertRaisesRegex(ValueError, "BACKEND"):
                xslim.onnx.plan(m, cfg)

    def test_preserve_local_functions_and_lock_tensor_range(self):
        m = linear()
        m.graph.node[0].input[0] = "a"
        m.graph.node.insert(0, h.make_node("Pass", ["x"], ["a"], name="f", domain="test"))
        m.opset_import.append(h.make_opsetid("test", 1))
        m.functions.append(h.make_function("test", "Pass", ["X"], ["Y"], [h.make_node("Identity", ["X"], ["Y"])],
                                           [h.make_opsetid("", 18)]))
        cfg = {"schema_version": 3, "model_parameters": {"domain_policy": "preserve"},
               "precision_policy": {"preset": "dynamic_int8", "rules": [
                   {"id": "tail", "match": {"tensor_range": {"from": ["a"], "to": ["y"]}},
                    "use": "preserve", "locked": True}]}}
        p = xslim.onnx.plan(m, cfg)
        self.assertEqual(p["nodes"][1]["rules"], ["tail"])
        q = xslim.onnx.quantize(m, cfg, self.root / "fn.onnx")
        self.assertEqual(q.functions, m.functions)
        np.testing.assert_array_equal(session(q).run(None, {"x": self.x})[0], session(m).run(None, {"x": self.x})[0])
        cfg["precision_policy"]["rules"][0]["match"]["tensor_range"]["from"] = ["absent"]
        with self.assertRaisesRegex(ValueError, "UNMATCHED_RULE"):
            xslim.onnx.plan(m, cfg)

    def test_static_analysis_records_calibration_report(self):
        path = self.root / "static.onnx"
        cfg = {"schema_version": 3, "precision_policy": {"preset": "static_int8"},
               "calibration_parameters": self.cal, "quantization_parameters": {"finetune_level": 0, "analysis_enable": True}}
        xslim.onnx.quantize(linear(), cfg, path)
        analysis = json.loads(path.with_suffix(".report.json").read_text())["analysis"]
        self.assertEqual(analysis["source"], "calibration")
        self.assertTrue((self.root / analysis["file"]).exists())
        self.assertEqual(analysis["metrics"]["samples"], 10)

    def test_migrate_goal_restricts_profiles_and_keeps_paths(self):
        goal = {"schema_version": 1, "workspace": "run", "model": "src.onnx", "inputs": {"tuning": "list.txt"},
                "routes": ["dynamic", "static"]}
        path = self.root / "goal.json"
        path.write_text(json.dumps(goal))
        cfg = self.root / "cfg.json"
        cfg.write_text(json.dumps(v2("dynamic")))
        new = execute(["migrate", "--goal", str(path), "--policy", str(cfg)])
        self.assertFalse(new["allow_mixed"])
        self.assertEqual(new["inputs"]["tuning"], str(self.root / "list.txt"))
        self.assertEqual(new["profiles"], execute(["migrate", "-c", str(cfg)])["precision_policy"]["profiles"])
        with self.assertRaisesRegex(ValueError, "ROUTE_CONFLICT"):
            xslim.onnx.migrate_goal(dict(goal, routes=["static"]), policy=cfg)

    def test_safe_per_tensor_dynamic_range_and_session_evidence(self):
        from onnx.reference import ReferenceEvaluator

        cfg = {"schema_version": 3, "precision_policy": {"default": "proj", "profiles": {
            "proj": {"mode": "dynamic_int8", "activation": {"granularity": "per_tensor", "safe_range": True}}}}}
        for op in ("MatMul", "Gemm"):
            m = linear(op)
            w = np.array([[.5, .25, .5], [.25, .5, .25]] * 2, np.float32)
            m.graph.initializer[0].CopyFrom(nh.from_array(w, "w"))
            path = self.root / (op + ".onnx")
            q = xslim.onnx.quantize(m, cfg, path)
            data = np.array([[3e38, -3e38, 0, 0]], np.float32)
            ref, = ReferenceEvaluator(q).run(None, {"x": data})
            np.testing.assert_allclose(ref, data @ w, rtol=.03)
            np.save(self.root / "large.npy", data)
            protected = platform.machine().lower() in ("amd64", "x86_64")
            evidence = xslim.onnx.validate(path, [self.root / "large.npy"], x64_quant_precision=protected)
            self.assertEqual(evidence["inference"], "passed")
            self.assertEqual("session.x64quantprecision" in evidence["session_config"], protected)

    def test_calibration_sidecar_aliases_fail_before_conversion(self):
        import os

        cfg = {"schema_version": 3, "precision_policy": {"preset": "static_int8"},
               "calibration_parameters": self.cal}
        for name in ("list.txt", "x.npy"):
            original = self.root / name
            before = original.read_bytes()
            out = self.root / (name + ".onnx")
            os.link(original, out.with_suffix(".plan.json"))
            with self.assertRaisesRegex(ValueError, "aliases calibration"):
                xslim.onnx.quantize(linear(), cfg, out)
            self.assertFalse(out.exists())
            self.assertEqual(original.read_bytes(), before)

    def test_compatibility_and_upgrade_roundtrip(self):
        old = {"quantization_parameters": {"precision_level": 100}}
        for mode, expected in (("compatible", "optimizer"), ("upgrade", "standard")):
            cfg = xslim.onnx.migrate(old, mode=mode)
            self.assertEqual(cfg, xslim.onnx.migrate(cfg))
            self.assertEqual(xslim.onnx.plan(linear(), cfg)["backend"], expected)
            xslim.onnx.quantize(linear(), cfg, self.root / (mode + ".onnx"))
        cfg = v2("dynamic")
        cfg["precision_policy"].update(profiles={"preserve": {"mode": "int8"}}, default="preserve")
        migrated = xslim.onnx.migrate(cfg)
        self.assertEqual(xslim.onnx.plan(linear(), migrated)["nodes"][0]["precision"], "dynamic_int8")
        cfg["precision_policy"]["profiles"]["preserve"]["weight"] = {"symmetric": False}
        with self.assertRaisesRegex(ValueError, "symmetric"):
            xslim.onnx.migrate(cfg)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            xslim.onnx.plan(linear(), {"schema_version": 3, "backend": "ort",
                                       "precision_policy": {"preset": "dynamic_int8"},
                                       "model_parameters": {"domain_policy": "standard"}})

    def test_failed_zero_reference_trials_are_never_ranked(self):
        weights = nh.from_array(np.array([[1.01], [-.505]], np.float32), "w")
        graph = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"], name="p")], "c",
                             [port("x", [1, 2])], [port("y", [1, 1])], [weights])
        onnx.save(xslim.make_onnx_model(graph, opset=18), self.root / "source.onnx")
        for key, value in (("tuning", [1, 2]), ("extra", [2, 0]), ("validation", [1, 3])):
            np.save(self.root / (key + ".npy"), np.array([value], np.float32))
        (self.root / "tuning.txt").write_text("tuning.npy\nextra.npy\n")
        (self.root / "validation.txt").write_text("validation.npy\n")
        profiles = {"dyn": {"mode": "dynamic_int8"}, "wo": {"mode": "weight_only_int8"}}
        goal = {"schema_version": 2, "workspace": "run", "model": "source.onnx", "allow_mixed": False,
                "profiles": profiles, "target": {"runner": "spacemit.ort_default"}, "knowledge": {"mode": "isolated"},
                "inputs": {"tuning": "tuning.txt", "validation": "validation.txt", "format": "npy"},
                "accuracy": {"kind": "numeric", "outputs": [{"name": "y", "dtype": "float32", "min_cosine": .99,
                                                              "max_nmse": .001, "zero_atol": 1e-6}]}}
        cfg = {"schema_version": 3, "precision_policy": {"profiles": profiles, "default": "fp32"}}
        for filename, data in (("goal", goal), ("policy", cfg)):
            (self.root / filename).write_text(json.dumps(data))
        workspace = ["--workspace", str(self.root / "run")]
        execute(["prepare", "--goal", str(self.root / "goal")])
        execute(["plan", *workspace, "-c", str(self.root / "policy")])
        execute(["quantize", *workspace])
        result = execute(["analyze", *workspace, "--mode", "profiles", "--profiles", "dyn,wo,fp16"])
        self.assertEqual([item["id"].split("/")[-1] for item in result["ranking"]], ["fp16"])
        self.assertEqual(len(result["trials"]), 3)
        self.assertEqual(len(result["excluded"]), 2)

    def test_presets_enforce_granularity_and_scope(self):
        profile = {"mode": "dynamic_int8", "weight": {"granularity": "per_tensor"}}
        policy = {"preset": "dynamic_token", "profiles": {"projection": profile}}
        cfg = {"schema_version": 3, "precision_policy": policy}
        self.assertEqual(xslim.onnx.plan(linear(), cfg)["dynamic_activations"], {"per_token": 1})
        profile["activation"] = {"granularity": "per_tensor"}
        with self.assertRaisesRegex(ValueError, "requires per_token"):
            xslim.onnx.plan(linear(), cfg)
        cfg["precision_policy"] = {"preset": "static_balanced", "static_scope": "dense"}
        with self.assertRaisesRegex(ValueError, "requires balanced"):
            xslim.onnx.plan(linear(), cfg)

    def test_external_resize_control_values_remain_visible_to_shape_inference(self):
        for literal in (False, True):
            t = nh.from_array(np.array([1., 2.], dtype=np.float32), "scale")
            nodes = [h.make_node("Constant", [], ["scale"], value=t)] if literal else []
            nodes.append(h.make_node("Resize", ["x", "", "scale"], ["y"], mode="nearest"))
            graph = h.make_graph(nodes, "resize", [port("x", [1, 4])], [port("y", [1, 8])], [] if literal else [t])
            src = self.root / "resize.onnx"
            onnx.save(xslim.make_onnx_model(graph, opset=18), src, save_as_external_data=True, size_threshold=0,
                      location=f"data-{literal}", convert_attribute=True)
            dst = self.root / "out.onnx"
            xslim.onnx.repack(src, dst, external_data="external")
            result, = session(onnx.load(dst)).run(None, {"x": self.x})
            np.testing.assert_array_equal(result, self.x.repeat(2, axis=1))

    def test_compatible_ppq_preserves_truncated_tail_and_quantizes_prefix(self):
        shape = [1, 2, 8, 8]
        x = np.linspace(-1.1, 1.4, 128, dtype=np.float32).reshape(shape)
        np.save(self.root / "x.npy", x)
        w = np.linspace(-.57, .81, 4, dtype=np.float32).reshape(2, 2, 1, 1)
        graph = h.make_graph([
            h.make_node("Conv", ["x", "w1"], ["a"], kernel_shape=[1, 1], name="c1"),
            h.make_node("Relu", ["a"], ["b"], name="act"),
            h.make_node("Conv", ["b", "w2"], ["hidden"], kernel_shape=[1, 1], name="c2"),
            h.make_node("Softmax", ["hidden"], ["y"], name="prob", axis=1),
        ], "cut", [port("x", shape)], [port("y", shape)], [nh.from_array(w, name) for name in ("w1", "w2")])
        model = xslim.make_onnx_model(graph, opset=18)
        legacy = {"model_parameters": {"skip_onnxsim": True}, "calibration_parameters": self.cal,
                  "quantization_parameters": {"precision_level": 0, "truncate_var_names": ["hidden"],
                                              "analysis_enable": False, "finetune_level": 0, "custom_setting": [
                                                  {"input_names": ["x"], "output_names": ["hidden"],
                                                   "calibration_type": "minmax"}]}}
        with self.assertRaisesRegex(ValueError, "truncation"):
            xslim.onnx.migrate(legacy, mode="upgrade")
        cfg = xslim.onnx.migrate(legacy)
        self.assertEqual(cfg["backend"], "ppq")
        out = xslim.onnx.quantize(model, cfg, self.root / "ppq.onnx")
        self.assertEqual(out.graph.node[-1].op_type, "Softmax")
        self.assertEqual(out.graph.node[-1].input[0], "hidden")
        self.assertIn("QuantizeLinear", [n.op_type for n in out.graph.node])
        actual = session(out, x64_precision=True).run(None, {"x": x})[0]
        np.testing.assert_allclose(actual, session(model).run(None, {"x": x})[0], atol=.01)
