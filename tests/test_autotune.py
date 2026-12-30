"""Automatic mixed precision must honor the same evidence boundary as manual trials."""
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import xslim
from xslim.commands import execute


class AutoTune(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.run_dir = self.base / "run"
        self.model = self.base / "source.onnx"
        w = np.array([[.123, -.7], [.9, 1.1]], np.float32)
        g = h.make_graph([h.make_node("MatMul", ["x", "w"], ["z"], name="first"),
                          h.make_node("MatMul", ["z", "v"], ["y"], name="second")], "pair",
                         [h.make_tensor_value_info("x", T.FLOAT, [1, 2])],
                         [h.make_tensor_value_info("y", T.FLOAT, [1, 2])],
                         [nh.from_array(w, "w"), nh.from_array(w.T.copy(), "v")])
        onnx.save(xslim.make_onnx_model(g, opset=18), self.model)
        for i, split in enumerate(("tuning", "validation", "calibration"), 1):
            np.save(self.base / f"{split}.npy", np.array([[.25, i]], np.float32))
            (self.base / f"{split}.txt").write_text(f"{split}.npy\n" * (10 if i == 3 else 1))
        self.profiles = {"dyn": {"mode": "dynamic_int8"}}
        self.goal = {"schema_version": 2, "workspace": "run", "model": "source.onnx",
                     "profiles": self.profiles, "allow_mixed": False,
                     "inputs": {"tuning": "tuning.txt", "validation": "validation.txt", "format": "npy"},
                     "target": {"runner": "spacemit.ort_default", "intra_threads": 1},
                     "performance": {"warmup": 1, "iterations": 2, "repeats": 1},
                     "knowledge": {"mode": "isolated"},
                     "accuracy": {"kind": "numeric", "outputs": [
                         {"name": "y", "dtype": "float32", "min_cosine": .95, "max_nmse": .1, "zero_atol": 1e-6}]}}
        self.cfg = {"schema_version": 3, "precision_policy": {"default": "fp32", "profiles": self.profiles}}

    def write(self, name, obj):
        path = self.base / f"{name}.json"
        path.write_text(json.dumps(obj))
        return str(path)

    def tune(self, *flags):
        return execute(["autotune", "--goal", self.write("goal", self.goal), *flags])

    def test_discover_mixed_candidate_and_replay_without_opening_holdout(self):
        from xslim.evaluator import evaluate_pair

        with patch("xslim.evaluator.evaluate_pair", wraps=evaluate_pair) as evaluate:
            result = self.tune("--profiles", "dyn,fp32", "--max-trials", "6")
        self.assertEqual(result["state"], "searched")
        self.assertTrue(result["pareto"])
        self.assertEqual(result["scope"], "cpu")
        self.assertEqual(len(result["trials"]), 4)
        self.assertEqual(evaluate.call_count, 4)
        self.assertTrue(all(c.kwargs["split"] == "tuning" for c in evaluate.call_args_list))
        self.assertTrue(any(t["counts"].get("dynamic_int8") == 1 for t in result["trials"]))
        self.assertEqual(result["selected"], result["best_latency"])
        self.assertTrue(set(result["pareto"]) >= {result[k] for k in ("best_latency", "best_accuracy", "best_balanced")})
        best = Path(result["model"])
        self.assertEqual(best.parent.name, result["selected"])
        replay = self.base / "out.onnx"
        execute(["replay", "--manifest", result["manifest"], "-i", str(self.model), "-o", str(replay)])
        self.assertEqual(replay.read_bytes(), best.read_bytes())
        self.assertEqual(json.loads((self.run_dir / "autotune.json").read_text())["selected"], result["selected"])
        self.assertEqual(self.state()["current"], result["seed"])
        self.assertNotIn("frozen", self.state())
        with self.assertRaisesRegex(ValueError, "verified"):
            execute(["export", "--workspace", str(self.run_dir), "-o", str(self.base / "bad")])

    def state(self):
        return json.loads((self.run_dir / "state.json").read_text())

    def test_resume_reuses_completed_evidence_and_budget(self):
        self.goal["budget"] = {"full_conversions": 4, "local_trials": 4}
        first = xslim.onnx.autotune(goal=self.write("g", self.goal), profiles=["dyn", "fp32"], max_trials=2)
        self.assertEqual(first["stop_reason"], "max_trials")
        resumed = xslim.onnx.autotune(workspace=self.run_dir, profiles=["dyn", "fp32"], max_trials=6)
        self.assertEqual(resumed["trials"][:2], first["trials"])
        self.assertEqual(resumed["stop_reason"], "full_conversions")
        self.assertEqual(self.state()["used"], {"full_conversions": 3, "local_trials": 3, "board_trials": 0})
        self.assertEqual(len(resumed["trials"]), 3)

    def test_current_policy_locks_and_allow_lists_survive_every_trial(self):
        self.cfg["precision_policy"]["rules"] = [
            {"id": "input", "match": {"name": "first"}, "use": "fp32", "locked": True},
            {"id": "head", "match": {"name": "second"}, "use": "dyn", "allowed": ["fp32", "dyn"]}]
        result = self.tune("-c", self.write("config", self.cfg), "--profiles", "dyn,fp16,fp32")
        self.assertEqual(len(result["trials"]), 2)
        for trial in result["trials"]:
            p = json.loads((self.run_dir / "plans" / (trial["candidate"] + ".json")).read_text())["plan"]
            left, right = p["nodes"]
            self.assertTrue(left["locked"])
            self.assertEqual(left["use"], "fp32")
            self.assertIn(right["use"], ("dyn", "fp32"))

    def test_numeric_thresholds_and_size_are_hard_constraints(self):
        self.goal["performance"]["constraints"] = {"max_p95_ms": 0.0}
        result = self.tune("--max-trials", "2")
        self.assertEqual(result["state"], "infeasible")
        self.assertIsNone(result["selected"])
        self.assertEqual(result["pareto"], [])
        other = xslim.onnx.autotune(workspace=self.run_dir, max_model_bytes=1, max_trials=2)
        self.assertEqual(other["state"], "infeasible")
        self.assertTrue(all(t["reason"] == "max_model_bytes" for t in other["trials"]))

    def test_invalid_goal_or_profile_cannot_widen_the_search(self):
        with self.assertRaisesRegex(ValueError, "requires goal v2"):
            xslim.onnx.autotune(goal=self.write("v1", {"schema_version": 1}))
        with self.assertRaisesRegex(ValueError, "max_trials"):
            self.tune("--max-trials", "0")
        with self.assertRaisesRegex(ValueError, "ROUTE_CONFLICT"):
            self.tune("--profiles", "unapproved")
        self.assertEqual(sum(self.state()["used"].values()), 0)
        with self.assertRaisesRegex(ValueError, "unknown group"):
            xslim.onnx.autotune(workspace=self.run_dir, groups=["missing"])
        with self.assertRaisesRegex(ValueError, "unique"):
            xslim.onnx.autotune(workspace=self.run_dir, profiles=["dyn", "dyn"])
        with self.assertRaisesRegex(ValueError, "finalize"):
            xslim.onnx.autotune(workspace=self.run_dir, output=self.base / "delivery")
        self.assertFalse((self.base / "delivery").exists())

    def test_damaged_candidate_cannot_be_used_to_resume(self):
        result = self.tune("--profiles", "dyn", "--max-trials", "1")
        Path(result["model"]).write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            xslim.onnx.autotune(workspace=self.run_dir, profiles=["dyn"], max_trials=2)
        self.assertEqual(self.state()["used"]["local_trials"], 1)

    def test_group_subset_respects_user_scope_and_frozen_state(self):
        execute(["prepare", "--goal", self.write("g", self.goal)])
        plan = execute(["plan", "--workspace", str(self.run_dir), "-c", self.write("p", self.cfg)])
        group = plan["nodes"][1]["group_id"]
        result = xslim.onnx.autotune(workspace=self.run_dir, profiles=["dyn"], groups=[group])
        self.assertEqual([t["overrides"] for t in result["trials"]], [{}, {group: "dyn"}])
        state = self.state()
        state["frozen"] = result["selected"]
        (self.run_dir / "state.json").write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "sealed"):
            xslim.onnx.autotune(workspace=self.run_dir)

    def test_device_mismatch_does_not_fall_back_to_local_search(self):
        self.goal["target"]["architecture"] = "riscv64"
        with patch("xslim.evaluator.probe_device", return_value={"architecture": "x86_64"}):
            result = self.tune("--ep-lib", "fake")
        self.assertEqual(result["state"], "pending")
        self.assertEqual(sum(self.state()["used"].values()), 0)

    def test_one_bad_session_does_not_hide_the_next_valid_trial(self):
        from xslim.evaluator import evaluate_pair

        # The second trial must qualify even on x86 CPUs with saturating U8 x S8 products.
        self.goal["target"]["x64_quant_precision"] = platform.machine().lower() in ("amd64", "x86_64")

        def reject_first(*args, **kwargs):
            if self.state()["used"]["local_trials"] == 1:
                raise RuntimeError("unsupported partition")
            return evaluate_pair(*args, **kwargs)

        with patch("xslim.evaluator.evaluate_pair", side_effect=reject_first):
            result = self.tune("--profiles", "dyn", "--max-trials", "2")
        bad, good = result["trials"]
        self.assertIn("unsupported partition", bad["error"])
        self.assertEqual(result["pareto"], [good["candidate"]])
        self.assertEqual(result["selected"], good["candidate"])

    def test_ep_budget_reserves_sealed_verification_and_exports_only_the_winner(self):
        from xslim.evaluator import evaluate_pair, measure

        self.goal["budget"] = {"board_trials": 3, "full_conversions": 3}
        identity = {"ep_sha256": "fake", "ep_device_id": 0, "ort_version": "test", "architecture": "test"}
        calls = []

        def evaluate(source, candidate, goal, split, ep_lib):
            calls.append(split)
            result = evaluate_pair(source, candidate, goal, split=split)
            return dict(result, **identity, device_verified=True, backend="spacemit.ort_default")

        def benchmark(path, goal, ep_lib):
            result = measure(path, goal)
            return dict(result, **identity, device_verified=True, backend="spacemit.ort_default", passed=True)

        out = self.base / "delivery"
        with patch("xslim.evaluator.probe_device", return_value=identity), \
                patch("xslim.evaluator.evaluate_pair", side_effect=evaluate), \
                patch("xslim.evaluator.measure", side_effect=benchmark):
            result = self.tune("--profiles", "dyn,fp32", "--ep-lib", "fake", "--finalize", "-o", str(out))
        self.assertEqual(result["state"], "delivered")
        self.assertEqual(self.state()["frozen"], result["selected"])
        self.assertEqual(self.state()["used"], {"board_trials": 3, "full_conversions": 3, "local_trials": 0})
        self.assertEqual(calls, ["tuning", "tuning", "validation"])
        self.assertEqual((out / "model.onnx").read_bytes(), Path(result["model"]).read_bytes())

    def test_expected_pareto_and_tie_breaks(self):
        from xslim.autoquant import _rank
        rows = [dict(candidate=k, loss=loss, p50_ms=ms, model_bytes=size, feasible=ok)
                for k, loss, ms, size, ok in [
                    ("accurate", 0., 3., 30, True), ("fast", .02, 1., 10, True),
                    ("middle", .01, 2., 20, True), ("dominated", .02, 3., 40, True),
                    ("too_far", .03, .5, 5, False)]]
        ranked = _rank(rows)
        self.assertEqual(ranked["pareto"], ["accurate", "fast", "middle"])
        self.assertEqual(ranked["best_balanced"], "middle")
        self.assertEqual(ranked["best_accuracy"], "accurate")
        self.assertEqual(ranked["selected"], "fast")

    def test_static_calibration_can_mix_with_dynamic_when_authorized(self):
        self.goal["inputs"]["calibration"] = "calibration.txt"
        self.goal["profiles"]["s"] = {"mode": "static_int8"}
        self.goal["allow_mixed"] = True
        result = self.tune("--profiles", "dyn,s,fp32", "--max-trials", "12")
        mixed = [t for t in result["trials"] if {"dynamic_int8", "static_int8"} <= t.get("counts", {}).keys()]
        self.assertTrue(mixed)
        self.assertTrue(all("score" in trial for trial in mixed), mixed)

    def test_report_and_delivery_cannot_collide_with_user_files(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            self.tune("--ep-lib", "fake", "--finalize", "-o", str(self.run_dir))
        self.assertFalse(self.run_dir.exists())
        execute(["prepare", "--goal", self.write("g", self.goal)])
        cfg = self.run_dir / "autotune.json"
        cfg.write_text(json.dumps(self.cfg))
        before = cfg.read_bytes()
        with self.assertRaisesRegex(ValueError, "autotune.json"):
            xslim.onnx.autotune(workspace=self.run_dir, config=cfg)
        self.assertEqual(cfg.read_bytes(), before)
        self.assertEqual(sum(self.state()["used"].values()), 0)

    def test_changed_historical_score_or_identity_cannot_be_ranked(self):
        result = self.tune("--profiles", "dyn", "--max-trials", "2")
        state = self.state()
        rows = state["searches"][result["protocol"]]
        rows[0].update(candidate=rows[1]["candidate"], p50_ms=0.)
        (self.run_dir / "state.json").write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "EVIDENCE_MISMATCH"):
            xslim.onnx.autotune(workspace=self.run_dir, profiles=["dyn"], max_trials=3)

    def test_measurement_overrun_cannot_become_a_winner(self):
        from xslim.evaluator import measure
        self.goal["budget"] = {"wall_time_s": 10}
        now = [100.]

        def delayed(*args, **kwargs):
            result = measure(*args, **kwargs)
            now[0] += 11
            return result

        with patch("xslim.workspace.time.time", side_effect=lambda: now[0]), \
                patch("xslim.evaluator.measure", side_effect=delayed):
            result = self.tune("--max-trials", "2")
        self.assertEqual(result["stop_reason"], "wall_time_s")
        self.assertEqual(len(result["trials"]), 1)
        self.assertIsNone(result["selected"])
        self.assertEqual(result["state"], "pending")

    def test_no_mixed_permission_means_one_algorithm_per_trial(self):
        self.goal["profiles"]["w"] = {"mode": "weight_only_int8"}
        result = self.tune("--profiles", "dyn,w,fp32")
        modes = set()
        for trial in result["trials"]:
            actual = trial["counts"].keys() & {"dynamic_int8", "weight_only_int8"}
            self.assertLessEqual(len(actual), 1)
            modes.update(actual)
        self.assertEqual(modes, {"dynamic_int8", "weight_only_int8"})
