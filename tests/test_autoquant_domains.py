"""Independent domain decisions must survive tuning, replay and locked precision rules."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh

from xslim import onnx as xs
from xslim.commands import execute


class DomainSearch(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / "run"
        shape = [1, 1, 2, 4]
        x = np.array([-10, -1, .5, 2, 4, 6, 7, 10], np.float32).reshape(shape)
        for i, key in enumerate(("calibration", "tuning", "validation")):
            np.save(self.root / (key + ".npy"), x + np.float32(i * .01))
            (self.root / (key + ".txt")).write_text((key + ".npy\n") * (10 if not i else 1))

        def port(name):
            return h.make_tensor_value_info(name, T.FLOAT, shape)

        params = [nh.from_array(np.ones([1, 1, 1, 1], np.float32), "w"),
                  nh.from_array(np.float32(0), "lo"), nh.from_array(np.float32(6), "hi")]
        graph = h.make_graph([
            h.make_node("Conv", ["x", "w"], ["a"], name="c1", kernel_shape=[1, 1]),
            h.make_node("Clip", ["a", "lo", "hi"], ["b"], name="clip"),
            h.make_node("Conv", ["x", "w"], ["d"], name="c2", kernel_shape=[1, 1]),
            h.make_node("Relu", ["d"], ["e"], name="act"),
        ], "branches", [port("x")], [port("b"), port("e")], params)
        self.model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 18)])
        onnx.save(self.model, self.root / "model.onnx")
        self.goal = dict(schema_version=2, model="model.onnx", workspace="run",
                         profiles={"static": {"mode": "static_int8"}}, allow_mixed=False,
                         inputs=dict(tuning="tuning.txt", validation="validation.txt", calibration="calibration.txt",
                                     format="npy"), target=dict(runner="spacemit.ort_default"),
                         performance=dict(warmup=0, iterations=2, repeats=1), knowledge={"mode": "isolated"},
                         accuracy=dict(kind="numeric", outputs=[
                             dict(name=n, dtype="float32", min_cosine=.9, max_nmse=.2, zero_atol=1e-6)
                             for n in ("b", "e")]))
        self.cfg = dict(schema_version=3, precision_policy={"preset": "static_int8"},
                        calibration_parameters=dict(calibration_type="minmax", calibration_step=10,
                                                   input_parameters=[dict(file_type="npy", input_name="x",
                                                                          data_list_path="calibration.txt")]),
                        quantization_parameters=dict(finetune_level=0))

    def save(self, name, obj):
        path = self.root / name
        path.write_text(json.dumps(obj))
        return str(path)

    def start(self, *flags):
        return execute(["autotune", "--goal", self.save("g.json", self.goal), "-c", self.save("c.json", self.cfg),
                        "--profiles", "static", *flags])

    def test_independent_search_without_any_precision_edits(self):
        result = self.start("--search-domains")
        self.assertEqual([t["domains"] for t in result["trials"]], [[], ["relu"], ["relu6"], ["relu", "relu6"]])
        self.assertEqual(len(set(t["candidate"] for t in result["trials"])), 4)
        for trial in result["trials"]:
            self.assertEqual(trial["overrides"], {})
            self.assertTrue(trial["feasible"])
            for kind in ("relu", "relu6"):
                self.assertEqual(trial["domain_counts"][kind], int(kind in trial["domains"]))
        self.assertEqual(result["selected_domains"], next(t["domains"] for t in result["trials"]
                                                         if t["candidate"] == result["selected"]))

    def test_change_only_requested_axis_and_resume_without_retiming(self):
        from xslim.evaluator import measure

        self.cfg["quantization_parameters"]["propagate_domains"] = ["relu6"]
        first = self.start("--search-domains", "relu", "--max-trials", "1")
        self.assertEqual(first["selected_domains"], ["relu6"])
        with patch("xslim.evaluator.measure", wraps=measure) as timed:
            second = xs.autotune(workspace=self.run_dir, profiles=["static"], search_domains=["relu"])
        self.assertEqual(timed.call_count, 1)
        self.assertEqual(first["trials"][0], second["trials"][0])
        self.assertEqual(second["trials"][1]["domains"], ["relu", "relu6"])
        self.assertEqual(second["used"]["full_conversions"], 2)
        self.assertEqual(json.loads((self.run_dir / "state.json").read_text())["current"], first["seed"])
        restarted = xs.autotune(workspace=self.run_dir, profiles=["static"], search_domains=["relu6"])
        self.assertNotEqual(restarted["protocol"], first["protocol"])
        self.assertEqual(restarted["trials"][1]["domains"], [])
        frozen = self.root / "replay.onnx"
        execute(["replay", "--manifest", restarted["manifest"], "-i", str(self.root / "model.onnx"),
                 "-o", str(frozen)])
        self.assertEqual(frozen.read_bytes(), Path(restarted["model"]).read_bytes())

    def test_locked_and_nonmatching_operators_cannot_create_fake_wins(self):
        # A generic Clip has the same type as ReLU6. Only the built artifact
        # establishes that these two policies generate exactly the same graph.
        self.model.graph.initializer[-1].CopyFrom(nh.from_array(np.float32(8), "hi"))
        onnx.save(self.model, self.root / "model.onnx")
        self.cfg["precision_policy"]["rules"] = [
            {"id": "keep", "match": {"name": "act"}, "use": "static", "locked": True}]
        result = self.start("--search-domains")
        baseline, trial = result["trials"]
        self.assertEqual(trial["domains"], ["relu6"])
        self.assertEqual(trial["duplicate_of"], baseline["candidate"])
        self.assertEqual(trial["model_sha256"], baseline["model_sha256"])
        self.assertNotIn("p50_ms", trial)
        self.assertEqual(result["used"]["local_trials"], 1)
        self.assertEqual(result["used"]["full_conversions"], 2)
        self.assertEqual(result["pareto"], [baseline["candidate"]])
        self.assertEqual(result["selected_domains"], [])

    def test_search_off_preserves_old_results_and_invalid_axes_are_rejected(self):
        for axes in ([], ["unknown"], ["relu", "relu"], "relu"):
            with self.assertRaises(ValueError):
                xs.autotune(goal=self.save("g.json", self.goal), search_domains=axes)
        self.assertFalse(self.run_dir.exists())
        result = self.start()
        self.assertEqual(len(result["trials"]), 1)
        self.assertNotIn("domains", result["trials"][0])
        self.assertNotIn("search_domains", result)
        with self.assertRaisesRegex(ValueError, "global"):
            xs.autotune(workspace=self.run_dir, groups=["g"], search_domains=True)
        self.cfg["model_parameters"] = {"operator_set": "v2"}
        with self.assertRaisesRegex(ValueError, "extended v3"):
            xs.autotune(workspace=self.run_dir, config=self.save("compat.json", self.cfg), search_domains=True)

    def test_compressed_feedback_can_beat_the_first_precision_trial(self):
        from xslim.autoquant_search import domain_proposals

        # A domain rewrite is the only way to repair the first precision
        # proposal. The outer optimizer must receive the best feasible point.
        feedback = []

        def precision():
            feedback.append((yield {}))
            feedback.append((yield {"a": "static"}))

        def node(group, op):
            return dict(group_id=group, op_type=op, use="fp32", locked=False)

        plan = {"nodes": [node("a", "Relu"), node("b", "Clip")]}
        stream = domain_proposals(precision(), plan, {"static": {"mode": "static_int8"}}, (), ("relu", "relu6"))
        win = dict(feasible=True, loss=.01, latency=3., size=10)
        rejected = dict(feasible=False, loss=.2, latency=1., size=8)
        self.assertEqual(next(stream), ({}, ()))
        self.assertEqual(stream.send(win), ({"a": "static"}, ()))
        self.assertEqual(stream.send(rejected), ({"a": "static"}, ("relu",)))
        with self.assertRaises(StopIteration):
            stream.send(win)
        self.assertEqual(feedback, [win, win])

    def test_duplicate_of_failed_trial_does_not_turn_runtime_failure_into_infeasibility(self):
        self.model.graph.initializer[-1].CopyFrom(nh.from_array(np.float32(5), "hi"))
        onnx.save(self.model, self.root / "model.onnx")
        with patch("xslim.evaluator.evaluate_pair", side_effect=RuntimeError("session failed")) as evaluate:
            result = self.start("--search-domains", "relu6")
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(result["state"], "failed")
        self.assertIsNone(result["selected_domains"])
        self.assertEqual(result["trials"][1]["reason"], "identical_model")

    def test_full_power_set_even_when_no_precision_can_change(self):
        from xslim.autoquant_search import domain_proposals
        from xslim.domain_propagation import DOMAIN_KINDS

        def only_seed():
            yield {}

        plan = {"nodes": [dict(group_id=op, op_type=op, use="static", locked=False)
                          for op in ["Clip", "Relu", "Add"]]}
        variants = list(domain_proposals(only_seed(), plan, self.goal["profiles"], ("relu6",), DOMAIN_KINDS))
        self.assertEqual(variants[0], ({}, ("relu6",)))
        self.assertEqual(len(variants), 8)
        self.assertEqual(len({frozenset(kinds) for _, kinds in variants}), 8)
