# Copyright (c) 2026 SpacemiT. All rights reserved.
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper

from xslim.evaluator import dataset_fingerprint, evaluate_pair, measure, sample_digests


def make_model(path, op="Identity", integer=False):
    def var(name, dtype=TensorProto.FLOAT):
        return helper.make_tensor_value_info(name, dtype, ["batch", 2])

    nodes = [helper.make_node(op, ["x"], ["scores"])]
    inputs, outputs = [var("x")], [var("scores")]
    if integer:
        inputs.append(var("index", TensorProto.INT64))
        outputs.append(var("id", TensorProto.INT64))
        nodes.append(helper.make_node("Neg" if op == "Relu" else "Identity", ["index"], ["id"]))
    model = helper.make_model(helper.make_graph(nodes, "evaluation", inputs, outputs), ir_version=9,
                              opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, path)


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "reference.onnx"
        self.candidate = self.root / "candidate.onnx"
        make_model(self.source)
        make_model(self.candidate, "Neg")
        np.save(self.root / "a.npy", np.array([[1, 0]], np.float32))
        self.lst = self.root / "test.txt"
        self.lst.write_text("a.npy\n", encoding="utf-8")
        self.goal = {
            "inputs": {"tuning": str(self.lst), "format": "npy"},
            "accuracy": {"kind": "numeric", "reference": "source_fp32_ort_cpu", "non_float": "exact",
                         "aggregation": "all_cases_all_outputs",
                         "outputs": [{"name": "scores", "dtype": "float32", "min_cosine": .99,
                                      "max_nmse": .01, "zero_atol": 1e-6}]},
            "performance": {"scope": "inference", "warmup": 1, "iterations": 3, "repeats": 2, "concurrency": 1},
            "target": {"runner": "spacemit.ort_default", "intra_threads": 1, "inter_threads": 1},
        }

    def test_per_sample_comparison_catches_bad_row_in_an_imbalanced_batch(self):
        make_model(self.candidate, "Abs")
        np.save(self.root / "a.npy", np.array([[1e4, 0], [-1, 0]], np.float32))
        self.goal["accuracy"]["outputs"][0]["batch_axis"] = 0
        report = evaluate_pair(self.source, self.candidate, self.goal)
        self.assertFalse(report["passed"])
        self.assertEqual(report["candidate"], 4.)

    def test_bad_outputs_and_zero_norm(self):
        report = evaluate_pair(self.source, self.candidate, self.goal)
        self.assertFalse(report["passed"])
        self.assertEqual(report["candidate"], 4.)
        self.assertEqual(report["min_cosine"], -1.)
        self.assertTrue(report["nmse_comparable"])
        self.assertIn("task_accuracy", report["unverified"])
        np.save(self.root / "a.npy", np.zeros((1, 2), np.float32))
        zeros = evaluate_pair(self.source, self.candidate, self.goal)
        self.assertTrue(zeros["passed"])
        self.assertIsNone(zeros["min_cosine"])
        self.assertFalse(zeros["nmse_comparable"])
        json.dumps(zeros, allow_nan=False)

    def test_classification_compares_against_labels_and_makes_no_device_claim(self):
        self.goal["accuracy"] = {"kind": "task", "evaluator_id": "classification.top1", "metric": "top1",
                                 "direction": "maximize", "unit": "fraction", "max_drop": .5}
        labels = self.root / "labels.json"
        labels.write_text('{"a.npy": 0}', encoding="utf-8")
        self.goal["inputs"]["labels"] = str(labels)
        digest = dataset_fingerprint(self.goal)
        report = evaluate_pair(self.source, self.candidate, self.goal)
        self.assertFalse(report["passed"])
        self.assertEqual((report["baseline"], report["candidate"]), (1, 0))
        self.assertEqual(report["backend"], "cpu")
        self.assertFalse(report["device_verified"])
        labels.write_text('{"a.npy": 1}', encoding="utf-8")
        self.assertNotEqual(digest, dataset_fingerprint(self.goal))
        self.assertTrue(evaluate_pair(self.source, self.candidate, self.goal)["passed"])
        labels.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "labels"):
            evaluate_pair(self.source, self.candidate, self.goal)

    def test_multi_input_npz_compares_integer_output_exactly(self):
        make_model(self.source, integer=True)
        make_model(self.candidate, "Relu", integer=True)
        np.savez(self.root / "a.npz", x=np.ones((1, 2), np.float32), index=np.array([[1, 2]], np.int64))
        self.lst.write_text("a.npz\n", encoding="utf-8")
        self.goal["inputs"]["format"] = "npz"
        result = evaluate_pair(self.source, self.candidate, self.goal)
        self.assertFalse(result["passed"])
        self.assertIn("id", result["failed_outputs"])
        self.assertFalse(result["nmse_comparable"])

    def test_refuses_bad_data_and_missing_outputs(self):
        self.goal["accuracy"]["outputs"][0]["name"] = "wrong"
        with self.assertRaisesRegex(ValueError, "output"):
            evaluate_pair(self.source, self.source, self.goal)
        self.goal["accuracy"]["outputs"][0]["name"] = "scores"
        old = sample_digests(self.goal, "tuning")
        np.save(self.root / "a.npy", np.array([[np.inf, 1]], np.float32))
        self.assertNotEqual(old, sample_digests(self.goal, "tuning"))
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluate_pair(self.source, self.source, self.goal)
        self.lst.write_text("a.npy\na.npy\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            dataset_fingerprint(self.goal)

    def test_measure_uses_real_samples_and_cannot_mark_device_passed_on_cpu(self):
        result = measure(self.source, self.goal)
        self.assertFalse(result["passed"])
        self.assertFalse(result["device_verified"])
        self.assertEqual(result["backend"], "cpu")
        self.assertGreater(result["p50_ms"], 0.)
        self.assertGreaterEqual(result["p95_ms"], result["p50_ms"])
        self.assertEqual(result["sample_count"], 1)
        with self.assertRaises((ValueError, OSError)):
            measure(self.source, self.goal, ep_lib=self.root / "no-provider.so")
        self.goal["target"]["shapes"] = [{"x": [3, 2]}]
        with self.assertRaisesRegex(ValueError, "shape"):
            measure(self.source, self.goal)


    def test_ep_presence_without_a_spacemit_node_is_insufficient(self):
        from unittest.mock import Mock, patch

        profile = self.root / "profile.json"
        profile.write_text('[{"cat":"Node","args":{"provider":"CPUExecutionProvider"}}]', encoding="utf-8")
        fake = Mock()
        fake.get_inputs.return_value = [Mock(name="data")]
        fake.get_inputs.return_value[0].name = "x"
        fake.end_profiling.return_value = str(profile)
        with patch("xslim.evaluator._register", return_value=(Mock(), "mocked")), \
                patch("xslim.evaluator._session", return_value=fake), \
                self.assertRaisesRegex(RuntimeError, "No SpacemiT execution"):
            measure(self.source, self.goal, ep_lib="mock-ep")

    def test_thresholds_are_conjunctive_and_missing_holdout_is_rejected(self):
        self.goal["accuracy"]["outputs"][0].update(min_cosine=-1., max_nmse=.01)
        self.assertFalse(evaluate_pair(self.source, self.candidate, self.goal)["passed"])
        self.goal["accuracy"]["outputs"][0].update(min_cosine=.99, max_nmse=10.)
        self.assertFalse(evaluate_pair(self.source, self.candidate, self.goal)["passed"])
        with self.assertRaisesRegex(ValueError, "validation"):
            evaluate_pair(self.source, self.candidate, self.goal, "validation")

    def test_cpu_comparison_uses_same_qdq_contract_as_target(self):
        from xslim.evaluator import _session

        session = _session(self.source, self.goal["target"])
        options = session.get_session_options()
        self.assertEqual(options.get_session_config_entry("optimization.disable_specified_optimizers"),
                         "WeightBiasQuantization")
        self.assertEqual(options.get_session_config_entry("session.qdqisint8allowed"), "1")
        report = evaluate_pair(self.source, self.candidate, self.goal)
        self.assertEqual(report["session_config"]["optimization.disable_specified_optimizers"],
                         "WeightBiasQuantization")
