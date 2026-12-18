# Copyright (c) 2026 SpacemiT. All rights reserved.
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from xslim.calibration_v2 import ActivationCollector, fake_quantize, run_analysis, run_search, select_activation


def automatic(*candidates):
    return {"calibration": "auto", "candidates": list(candidates), "selection": "tensor"}


class TestCalibrationStats(unittest.TestCase):
    def test_two_pass_histogram_shared_and_identical_candidate_scored_once(self):
        activation = automatic({"method": "minmax"}, {"method": "percentile", "value": 1.0},
                               {"method": "kl"}, {"method": "mse"}, {"method": "default"})
        data = [np.arange(-128, 128, dtype=np.float32), np.zeros(15, dtype=np.float32)]
        collector = ActivationCollector(activation, sample_limit=32)
        for batch in data:
            collector.observe(batch)
        collector.begin_histogram()
        with self.assertRaisesRegex(ValueError, "histogram"):
            collector.select()
        for batch in data:
            collector.observe(batch)
        result = collector.select()
        self.assertEqual(result["statistics"]["elements"], 271)
        self.assertEqual(result["statistics"]["histogram_count"], 271)
        self.assertEqual(result["statistics"]["sample_count"], 32)
        self.assertEqual(result["method"], "minmax")
        self.assertEqual(result["scale"], 1.0)
        self.assertEqual(result["zero_point"], 0)
        self.assertLess(len(result["scores"]), len(activation["candidates"]))
        self.assertEqual(sum(len(r["sources"]) for r in result["scores"]), 5)
        json.dumps(result, allow_nan=False)

    def test_percentile_preserves_per_batch_kth_and_includes_last_batch(self):
        data = [np.arange(1000, dtype=np.float32), np.arange(100, dtype=np.float32)]
        result = select_activation(data, {"calibration": "percentile", "max_percentile": .99})
        self.assertAlmostEqual(result["scale"], ((990 + 99) / 2) / 255, places=6)
        self.assertEqual(result["zero_point"], -128)

    def test_non_finite_or_missing_samples_fail(self):
        for data in ([], [np.array([])], [np.array([np.inf])], [np.array([np.nan])]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                select_activation(data, {"calibration": "minmax"})

    def test_fake_quant_rounding_per_channel_axis_and_saturation(self):
        values = np.array([[.5, 3.0], [190, -512]], np.float32)
        result = fake_quantize(values, {"axis": -1, "scale": [1, 2], "zero_point": [0, 0]})
        np.testing.assert_array_equal(result, [[0, 4], [127, -256]])
        self.assertEqual(values[0, 0], .5)
        with self.assertRaises(ValueError):
            fake_quantize(values, {"axis": 1, "scale": [1, 2, 3], "zero_point": [0] * 3})


def qparam(scale):
    return {"scale": scale, "zero_point": 0}


def make_model(path, nodes, inputs, outputs, weights=None):
    def vi(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    graph = helper.make_graph(nodes, "replay", [vi(*item) for item in inputs.items()],
                              [vi(*item) for item in outputs.items()],
                              [numpy_helper.from_array(np.array(w, np.float32), name) for name, w in (weights or {}).items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


class LocalModels(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def save(self, name, data):
        np.save(self.root / name, np.asarray(data, np.float32))
        return name + ".npy"


class TestLocalSearch(LocalModels):
    def test_deadline_keeps_best_completed_trial(self):
        from unittest.mock import patch
        from xslim.calibration_v2.search import search_block

        now = 0

        def score(params):
            nonlocal now
            now += 1
            return {"nmse": params["x"]}

        with patch("xslim.calibration_v2.search.monotonic", side_effect=lambda: now):
            result = search_block({"x": [3, 2, 1]}, score, max_time_s=1.5)
        self.assertEqual(result["stop_reason"], "max_time_s")
        self.assertEqual((result["trial_count"], result["selected"]["x"]), (2, 2))

    def test_matmul_reverses_tensor_and_operator_rankings(self):
        make_model(self.root / "matmul.onnx", [helper.make_node("MatMul", ["x", "w"], ["out"])],
                   {"x": [1, 2]}, {"out": [1, 1]}, {"w": [[1], [10]]})
        request = {"selection": "tensor", "tuning": [{"x": self.save("score", [[64, .4]])}],
                   "parameters": {"x": [qparam(1.), qparam(.5)]}, "domains": ["x"]}
        result = run_search(request, base_dir=self.root)
        self.assertEqual(result["selected"]["x"]["scale"], 1)
        request.update(selection="operator", model="matmul.onnx")
        result = run_search(request, base_dir=self.root)
        self.assertEqual(result["selected"]["x"]["scale"], .5)
        self.assertAlmostEqual(result["nmse"], .25 / 68 ** 2, places=7)
        json.dumps(result, allow_nan=False)

    def test_pairwise_can_escape_local_minimum_without_editing_locked_domain(self):
        make_model(self.root / "block.onnx", [
            helper.make_node("Add", ["x", "y"], ["sum"]),
            helper.make_node("Identity", ["sum"], ["out"])],
            {"x": [1], "y": [1]}, {"out": [1]})
        request = {"selection": "block", "model": "block.onnx", "domains": ["x", "y"],
                   "tuning": [{"x": self.save("left", [.6]), "y": self.save("right", [1.3])}],
                   "parameters": {"x": [qparam(1), qparam(.5)], "y": [qparam(1), qparam(.7)]}}
        single = run_search(request, base_dir=self.root)
        self.assertEqual(single["nmse"], single["baseline_nmse"])
        request["pairwise"] = [["x", "y"]]
        pair = run_search(request, base_dir=self.root)
        self.assertLess(pair["nmse"], 1e-12)
        self.assertEqual(pair["trial_count"], 4)
        limited = run_search({**request, "max_trials": 3}, base_dir=self.root)
        self.assertEqual(limited["stop_reason"], "max_trials")
        self.assertEqual(limited["nmse"], single["nmse"])
        locked = run_search({**request, "locked": ["y"]}, base_dir=self.root)
        self.assertEqual(locked["nmse"], single["nmse"])
        self.assertEqual(locked["trial_count"], 2)

    def test_calibration_captures_intermediate_domain_and_keeps_public_outputs(self):
        make_model(self.root / "block.onnx", [
            helper.make_node("Add", ["x", "x"], ["sum"]),
            helper.make_node("Identity", ["sum"], ["out"])],
            {"x": [2]}, {"out": [2], "sum": [2]})
        req = {"selection": "block", "model": "block.onnx", "domains": ["sum"],
               "calibration": [{"x": self.save("fit", [0, 127.5])}],
               "tuning": [{"x": self.save("score", [0, 128.5])}],
               "candidates": [{"method": "minmax"}, {"method": "percentile", "value": 1.0}]}
        result = run_search(req, base_dir=self.root)
        self.assertEqual(result["trial_count"], 1)
        self.assertEqual(result["selected"]["sum"]["scale"], 1)
        self.assertEqual(len(result["selected"]["sum"]["sources"]), 2)
        self.assertEqual(set(result["outputs"]), {"sum", "out"})
        self.assertAlmostEqual(result["nmse"], (2 / 257) ** 2, places=8)
        req["domains"] = ["unknown"]
        with self.assertRaisesRegex(ValueError, "unknown"):
            run_search(req, base_dir=self.root)


class TestLocalDiagnosis(LocalModels):
    def test_upstream_and_local_cancellation_and_negative_recovery_gain(self):
        make_model(self.root / "id.onnx", [helper.make_node("Identity", ["x"], ["out"])],
                   {"x": [1]}, {"out": [1]})
        make_model(self.root / "shift.onnx", [helper.make_node("Sub", ["x", "d"], ["out"])],
                   {"x": [1]}, {"out": [1]}, {"d": [.8]})
        request = {"mode": "local", "reference": "id.onnx", "candidate": "shift.onnx",
                   "inputs": [{"x": self.save("clean", [1.])}], "actual_inputs": [{"x": self.save("actual", [2.])}]}
        report = run_analysis(request, base_dir=self.root)
        self.assertAlmostEqual(report["upstream_nmse"], 1.)
        self.assertAlmostEqual(report["local_nmse"], .64, places=6)
        self.assertAlmostEqual(report["total_nmse"], .04, places=6)
        self.assertAlmostEqual(report["cross_term"], -1.6, places=6)
        request.update(candidate="id.onnx")
        consistent = run_analysis(request, base_dir=self.root)
        self.assertEqual(consistent["local_nmse"], 0.)
        self.assertEqual(consistent["upstream_nmse"], consistent["total_nmse"])

    def test_restoration_ranking_compares_to_current_full_candidate(self):
        make_model(self.root / "id.onnx", [helper.make_node("Identity", ["x"], ["out"])],
                   {"x": [1]}, {"out": [1]})
        for scale, name in [(2, "base"), (3, "worse")]:
            make_model(self.root / (name + ".onnx"), [helper.make_node("Mul", ["x", "k"], ["out"])],
                       {"x": [1]}, {"out": [1]}, {"k": [scale]})
        req = {"mode": "sensitivity", "reference": "id.onnx", "candidate": "base.onnx",
               "inputs": [{"x": self.save("score", [1.])}], "restored": {"g0": "worse.onnx", "g1": "id.onnx"}}
        result = run_analysis(req, base_dir=self.root)
        self.assertEqual([r["gain"] for r in result["ranking"]], [1., -3.])
        self.assertEqual(result["ranking"][0]["id"], "g1")

    def test_selective_weight_activation_and_output_replay(self):
        make_model(self.root / "matmul.onnx", [helper.make_node("MatMul", ["x", "w"], ["out"])],
                   {"x": [1, 2]}, {"out": [1, 1]}, {"w": [[1.], [1.25]]})
        req = {"mode": "attribution", "reference": "matmul.onnx", "inputs": [{"x": self.save("x", [[.25, 1.]])}],
               "activation": qparam(1.), "weight": qparam(1.), "output": qparam(3.)}
        result = run_analysis(req, base_dir=self.root)
        self.assertAlmostEqual(result["weight_nmse"], .25 ** 2 / 1.5 ** 2)
        self.assertAlmostEqual(result["input_activation_nmse"], .25 ** 2 / 1.5 ** 2)
        self.assertAlmostEqual(result["combined_nmse"], .5 ** 2 / 1.5 ** 2)
        self.assertAlmostEqual(result["interaction"], .125 / 1.5 ** 2)
        self.assertEqual(result["output_activation_nmse"], 1.)
        del req["activation"]
        only_weight = run_analysis(req, base_dir=self.root)
        self.assertIsNone(only_weight["input_activation_nmse"])
        self.assertEqual(only_weight["activation_status"], "not_applicable")
        req["activation"] = {"dynamic": True}
        dynamic = run_analysis(req, base_dir=self.root)
        self.assertLess(dynamic["input_activation_nmse"], .001)
        self.assertGreater(dynamic["input_activation_nmse"], 0.)

    def test_dual_activation_matmul_does_not_assign_a_weight(self):
        make_model(self.root / "scores.onnx", [helper.make_node("MatMul", ["x", "y"], ["out"])],
                   {"x": [1, 1], "y": [1, 1]}, {"out": [1, 1]})
        req = {"mode": "attribution", "reference": "scores.onnx",
               "inputs": [{"x": self.save("x", [[1.]]), "y": self.save("y", [[.5]])}],
               "activation": qparam(1.), "weight": qparam(1.)}
        with self.assertRaisesRegex(ValueError, "constant"):
            run_analysis(req, base_dir=self.root)
