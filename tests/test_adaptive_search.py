"""Fair finalist comparison must not mix sample sets, backends or validation evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import xslim
from xslim.commands import execute


class AdaptiveSearch(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.workspace = self.root / "run"
        graph = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"], name="head")], "classifier",
                             [h.make_tensor_value_info("x", T.FLOAT, [1, 2])],
                             [h.make_tensor_value_info("y", T.FLOAT, [1, 2])],
                             [nh.from_array(np.eye(2, dtype=np.float32), "w")])
        onnx.save(xslim.make_onnx_model(graph, opset=18), self.root / "m.onnx")
        for i in range(10):
            np.save(self.root / f"{i}.npy", np.array([[2. + i, 1.]], np.float32))
        (self.root / "tune.txt").write_text("".join(f"{i}.npy\n" for i in range(9)))
        (self.root / "hold.txt").write_text("9.npy\n")
        (self.root / "labels.json").write_text(json.dumps({f"{i}.npy": 0 for i in range(10)}))
        self.goal = dict(schema_version=2, model="m.onnx", workspace="run",
                         inputs=dict(tuning="tune.txt", validation="hold.txt", format="npy", labels="labels.json"),
                         target=dict(runner="spacemit.ort_default"), knowledge=dict(mode="isolated"),
                         performance=dict(warmup=0, iterations=1, repeats=1),
                         profiles={"dyn": {"mode": "dynamic_int8"}}, allow_mixed=False,
                         accuracy=dict(kind="task", metric="top1", evaluator_id="classification.top1",
                                       direction="maximize", unit="fraction", max_drop=.2))

    def tune(self, *args):
        p = self.root / "g.json"
        p.write_text(json.dumps(self.goal))
        return execute(["autotune", "--goal", str(p), "--profiles", "dyn", *args])

    @staticmethod
    def timer(value):
        return dict(p50_ms=value, p95_ms=value, constraints_met=True, device_verified=False)

    def test_equal_accuracy_prefers_fewer_changes_inside_relative_band(self):
        with patch("xslim.evaluator.measure", side_effect=[self.timer(10.1), self.timer(10.)]):
            result = self.tune("--latency-tolerance", "0.01")
        self.assertEqual(result["selected"], result["seed"])
        self.assertNotEqual(result["selected"], result["best_latency"])
        self.assertEqual(len(result["selection"]["shortlist"]), 2)

    def test_only_new_cases_are_evaluated_and_resume_has_no_new_cost(self):
        from xslim.evaluator import evaluate_pair

        with patch("xslim.evaluator.measure", side_effect=[self.timer(10.05), self.timer(10.)]), \
                patch("xslim.evaluator.evaluate_pair", wraps=evaluate_pair) as calls:
            result = self.tune("--initial-samples", "2", "--latency-tolerance", ".01")
            self.assertEqual([c.kwargs["tuning_slice"] for c in calls.call_args_list],
                             [(0, 2)]*2 + [(2, 4)]*2 + [(4, 8)]*2 + [(8, 9)]*2)
            self.assertEqual(result["selection"]["samples"], 9)
            self.assertEqual(result["selected"], result["seed"])
            self.assertEqual(result["used"]["local_trials"], 8)
            again = xslim.onnx.autotune(workspace=self.workspace, profiles=["dyn"], initial_samples=2,
                                        latency_tolerance=.01)
            self.assertEqual(again, result)
            self.assertEqual(calls.call_count, 8)

    def test_default_remains_fastest_and_band_does_not_chain(self):
        from xslim.adaptive import select_finalist
        from types import SimpleNamespace

        with patch("xslim.evaluator.measure", side_effect=[self.timer(10.05), self.timer(10.)]):
            old = self.tune()
        self.assertEqual(old["selected"], old["best_latency"])
        self.assertNotIn("selection", old)
        rows = [dict(candidate=name, p50_ms=latency, loss=loss, score=1-loss, feasible=passed,
                     model_bytes=20, overrides={}, domain_counts={"relu6": 2})
                for name, latency, loss, passed in (("x", 9., 0., False), ("a", 10., .03, True),
                                                     ("b", 10.09, .02, True), ("c", 10.18, 0., True))]
        args = SimpleNamespace(latency_tolerance=.01, initial_samples=None)
        result = select_finalist(None, None, None, args, "test", rows)
        self.assertEqual(result["shortlist"], ["a", "b"])
        self.assertEqual(result["selected"], "b")
        rows[0].update(loss=.02, feasible=False)
        rows[1].update(loss=.02, domain_counts={"relu": 12})
        self.assertEqual(select_finalist(None, None, None, args, "test", rows)["selected"], "b")

    def test_one_finalist_is_not_expanded(self):
        with patch("xslim.evaluator.measure", side_effect=[self.timer(10.2), self.timer(10.)]):
            result = self.tune("--initial-samples", "2")
        self.assertEqual(result["selection"]["stop_reason"], "single_candidate")
        self.assertEqual(result["selection"]["samples"], 2)
        self.assertEqual(result["used"]["local_trials"], 2)
        self.assertEqual(result["selected"], result["best_latency"])

    def test_budget_before_a_whole_round_and_no_unmatched_expansion(self):
        self.goal["budget"] = {"local_trials": 5}
        with patch("xslim.evaluator.measure", side_effect=[self.timer(10.), self.timer(10.)]):
            result = self.tune("--initial-samples", "2")
        self.assertEqual(result["selection"]["samples"], 4)
        self.assertEqual(result["selection"]["stop_reason"], "local_trials")
        self.assertEqual(result["used"]["local_trials"], 4)
        self.assertEqual(result["used"]["full_conversions"], 2)
        self.assertEqual(result["selection"]["additional_evaluations"], 2)

    def test_stale_or_modified_extension_is_rejected_on_resume(self):
        with patch("xslim.evaluator.measure", side_effect=[self.timer(10.), self.timer(10.)]):
            self.tune("--initial-samples", "5")
        path = self.workspace / "state.json"
        state = json.loads(path.read_text())
        first = next(iter(state["tuning_extensions"].values()))
        first["data"]["candidate_correct"][0] ^= 1
        path.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "EVIDENCE_MISMATCH"):
            xslim.onnx.autotune(workspace=self.workspace, profiles=["dyn"], initial_samples=5)

    def test_invalid_pool_and_flags_never_trigger_evaluation(self):
        with patch("xslim.evaluator.evaluate_pair") as evaluate:
            for flag, value in [("--latency-tolerance", "-1"), ("--latency-tolerance", "nan"),
                                ("--latency-tolerance", "1.1"), ("--initial-samples", "0")]:
                with self.assertRaises(ValueError):
                    self.tune(flag, value)
            np.save(self.root / "8.npy", np.load(self.root / "1.npy"))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                self.tune("--initial-samples", "2")
            evaluate.assert_not_called()

    def test_growing_prefix_rechecks_accuracy_against_reference(self):
        from xslim.evaluator import evaluate_pair

        # Both pass the two initial samples. On the next two, the slower
        # candidate is right twice and the faster one misses the hard limit.
        def score(*args, **kwargs):
            report = evaluate_pair(*args, **kwargs)
            if kwargs["tuning_slice"][0] and "MatMulInteger" in {
                    n.op_type for n in onnx.load(args[1]).graph.node}:
                report["candidate_correct"] = [0] * report["sample_count"]
                report.update(candidate=0., passed=False)
            return report

        with patch("xslim.evaluator.measure", side_effect=[self.timer(10.05), self.timer(10.)]), \
                patch("xslim.evaluator.evaluate_pair", side_effect=score):
            result = self.tune("--initial-samples", "2")
        self.assertNotEqual(result["selected"], result["best_latency"])
        self.assertEqual(result["selected"], result["seed"])
        self.assertEqual(result["selection"]["stop_reason"], "separated")
        self.assertEqual(result["selection"]["samples"], 8)
        self.assertFalse(result["selection"]["scores"][result["best_latency"]]["passed"])
        self.assertTrue(all(t["samples"] == 2 for t in result["trials"]))

    def test_prefix_needs_every_shape_even_without_declared_buckets(self):
        np.save(self.root / "8.npy", np.array([[.25, 2., 1.]], np.float32))
        with patch("xslim.evaluator.evaluate_pair") as evaluate:
            with self.assertRaisesRegex(ValueError, "shape"):
                self.tune("--initial-samples", "2")
            evaluate.assert_not_called()

    def test_extension_fingerprint_must_match_the_registered_pool(self):
        from xslim.evaluator import evaluate_pair

        def changed(*args, **kwargs):
            actual = evaluate_pair(*args, **kwargs)
            if kwargs["tuning_slice"][0]:
                actual["dataset_fingerprint"] = "same-but-unrelated-for-both-candidates"
            return actual

        with patch("xslim.evaluator.measure", side_effect=[self.timer(10.), self.timer(10.)]), \
                patch("xslim.evaluator.evaluate_pair", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "EVIDENCE_MISMATCH"):
                self.tune("--initial-samples", "2")
        state = json.loads((self.workspace / "state.json").read_text())
        self.assertFalse(state.get("tuning_extensions"))

    def test_inclusive_fraction_boundary_and_zero_tolerance(self):
        with patch("xslim.evaluator.measure", side_effect=[self.timer(.00909), self.timer(.009)]):
            result = self.tune("--latency-tolerance", ".01")
        self.assertEqual(result["selected"], result["seed"])
        self.assertEqual(len(result["selection"]["shortlist"]), 2)
        other = xslim.onnx.autotune(workspace=self.workspace, profiles=["dyn"], latency_tolerance=0)
        self.assertEqual(other["selected"], result["best_latency"])
        self.assertEqual(other["used"], result["used"])

    def test_fixed_domain_actions_are_counted_without_changing_screening_history(self):
        from test_autoquant_domains import DomainSearch

        fixture = DomainSearch()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.cfg["quantization_parameters"]["propagate_domains"] = True
        first = fixture.start()
        result = xslim.onnx.autotune(workspace=fixture.run_dir, profiles=["static"], latency_tolerance=.01)
        self.assertEqual(result["trials"], first["trials"])
        self.assertEqual(result["selection"]["rewrite_counts"], {first["selected"]: 2})
        self.assertEqual(first["used"], result["used"])

    def test_interruption_reuses_only_completed_candidate_segments(self):
        from xslim.evaluator import evaluate_pair
        attempts = []

        def interrupt(source, model, *args, **kwargs):
            attempts.append((model, kwargs["tuning_slice"]))
            if len(attempts) == 4:
                raise RuntimeError("device interrupted")
            return evaluate_pair(source, model, *args, **kwargs)

        with patch("xslim.evaluator.measure", side_effect=[self.timer(10.), self.timer(10.)]), \
                patch("xslim.evaluator.evaluate_pair", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "device interrupted"):
                self.tune("--initial-samples", "5")
            result = xslim.onnx.autotune(workspace=self.workspace, profiles=["dyn"], initial_samples=5)
        self.assertEqual(len(attempts), 5)
        self.assertEqual(attempts[3], attempts[4])
        self.assertEqual(result["selection"]["samples"], 9)
        self.assertEqual(result["used"]["local_trials"], 5)
