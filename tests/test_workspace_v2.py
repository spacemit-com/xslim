"""Exercise the same files an agent uses, without network or a target device."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from xslim.commands import execute


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.onnx"
        self.run_dir = self.root / "run"
        self.goal = self.root / "goal.json"
        self.config = self.root / "policy.json"
        self.patch = self.root / "patch.json"
        graph = h.make_graph([h.make_node("Add", ["x", "w"], ["y"], name="add")], "test",
                             [h.make_tensor_value_info("x", T.FLOAT, [1, 2])],
                             [h.make_tensor_value_info("y", T.FLOAT, [1, 2])],
                             initializer=[h.make_tensor("w", T.FLOAT, [2], [.5, 1])])
        onnx.save(h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 17)]), self.source)
        for i, split in enumerate(["tuning", "validation"]):
            np.save(self.root / f"{split}.npy", np.array([[1, i]], dtype=np.float32))
            (self.root / f"{split}.txt").write_text(f"{split}.npy\n")
        self.goal.write_text(json.dumps({
            "schema_version": 1, "model": "source.onnx", "workspace": "run", "routes": ["none"],
            "target": {"runner": "spacemit.ort_default", "device_ref": "absent"},
            "inputs": {"format": "npy", "tuning": "tuning.txt", "validation": "validation.txt"},
            "accuracy": {"kind": "numeric", "outputs": [{"name": "y", "dtype": "float32", "min_cosine": .999,
                                                         "max_nmse": .001, "zero_atol": .00001}]},
            "budget": {"full_conversions": 3, "board_trials": 2, "wall_time_s": 300},
            "knowledge": {"mode": "isolated"}}))
        self.cfg = {"schema_version": 2, "precision_policy": {"int8_mode": "none", "default": "fp16"}}
        self.config.write_text(json.dumps(self.cfg))
        execute(["prepare", "--goal", str(self.goal)])

    def command(self, name, *args):
        return execute([name, "--workspace", str(self.run_dir), *map(str, args)])

    def test_workspace_equals_dispatch(self):
        flag = f"--workspace={self.run_dir}"
        plan = execute(["plan", flag, "-c", str(self.config)])
        self.assertEqual(execute(["quantize", flag])["candidate"], plan["digest"])
        result = execute(["analyze", flag, "--mode", "sensitivity", "--restore", "fp32"])
        self.assertEqual(result["parent"], plan["digest"])

    def test_named_npz_calibration_shares_the_bound_input_list(self):
        model = onnx.load(self.source)
        del model.graph.initializer[:]
        model.graph.input.append(h.make_tensor_value_info("w", T.FLOAT, [1, 2]))
        onnx.save(model, self.source)
        goal = json.loads(self.goal.read_text())
        goal.update(workspace="multi", routes=["static"])
        goal["inputs"].update(format="npz", calibration="calibration.txt")
        for i, split in enumerate(["tuning", "validation", "calibration"]):
            np.savez(self.root / f"{split}.npz", x=np.array([[1, i]], np.float32), w=np.array([[.2, .5]], np.float32))
            (self.root / f"{split}.txt").write_text(f"{split}.npz\n" * (10 if split == "calibration" else 1))
        self.goal.write_text(json.dumps(goal))
        self.run_dir = self.root / "multi"
        execute(["prepare", "--goal", str(self.goal)])
        self.cfg["precision_policy"] = {"int8_mode": "static", "default": "int8"}
        inputs = [{"file_type": "npz", "input_name": name, "data_list_path": "calibration.txt"} for name in ("w", "x")]
        self.cfg["calibration_parameters"] = {"input_parameters": inputs, "calibration_step": 10}
        self.cfg["quantization_parameters"] = {"finetune_level": 0}
        self.config.write_text(json.dumps(self.cfg))
        self.command("plan", "-c", self.config)
        out = onnx.load(self.command("quantize")["model"])
        self.assertEqual({node.input[0] for node in out.graph.node if node.op_type == "QuantizeLinear"
                          and node.input[0] in {"w", "x"}}, {"w", "x"})
        inputs[0]["data_list_path"] = "validation.txt"
        self.config.write_text(json.dumps(self.cfg))
        with self.assertRaisesRegex(ValueError, "calibration list"):
            self.command("plan", "-c", self.config)

    def test_cache_resume_and_replay(self):
        plan = self.command("plan", "-c", self.config)
        a = self.command("quantize")
        self.assertTrue(self.command("quantize")["cache_hit"])
        self.assertEqual(self.command("resume")["current"], plan["digest"])
        self.assertEqual(self.command("status")["used"]["full_conversions"], 1)
        out = self.root / "replayed.onnx"
        execute(["replay", "--manifest", a["manifest"], "-i", str(self.source), "-o", str(out)])
        self.assertEqual(out.read_bytes(), Path(a["model"]).read_bytes())
        with self.assertRaises(ValueError):
            execute(["replay", "--manifest", a["manifest"], "-i", a["model"], "-o", str(self.root / "bad.onnx")])
        Path(a["model"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "MISMATCH"):
            self.command("quantize")

    def test_locks_and_stale_patch_cannot_change_plan(self):
        self.cfg["precision_policy"]["rules"] = [
            {"id": "hard", "match": {"name": "add"}, "use": "fp16", "locked": True}]
        self.config.write_text(json.dumps(self.cfg))
        plan = self.command("plan", "-c", self.config)
        for base, error in [(plan["digest"], "LOCK_CONFLICT"), ("expired", "STALE_PLAN")]:
            patch = {"schema_version": 1, "base_plan_digest": base,
                     "overrides": [{"group_id": plan["nodes"][0]["group_id"], "use": "fp32"}]}
            self.patch.write_text(json.dumps(patch))
            with self.assertRaisesRegex(ValueError, error):
                self.command("plan", "--patch", self.patch)
        self.assertEqual(self.command("status")["current"], plan["digest"])

    def test_route_change_requires_authorized_goal(self):
        self.cfg["precision_policy"]["int8_mode"] = "dynamic"
        self.config.write_text(json.dumps(self.cfg))
        with self.assertRaisesRegex(ValueError, "ROUTE_CONFLICT"):
            self.command("plan", "-c", self.config)

    def test_cpu_diagnostics_do_not_pass_a_board_gate(self):
        self.command("plan", "-c", self.config)
        self.command("quantize")
        self.assertEqual(self.command("finalize")["state"], "pending")
        with self.assertRaises(ValueError):
            self.command("export", "-o", self.root / "delivery")
        self.assertFalse((self.root / "delivery").exists())


    def test_missing_ep_does_not_consume_budget_or_freeze(self):
        self.command("plan", "-c", self.config)
        self.command("quantize")
        for _ in range(2):
            self.assertEqual(self.command("finalize", "--ep-lib", self.root / "missing.so")["state"], "pending")
        state = self.command("resume")
        self.assertNotIn("frozen", state)
        self.assertEqual(state["used"]["board_trials"], 0)

    def test_status_while_writer_holds_lock(self):
        from filelock import FileLock
        with FileLock(str(self.run_dir / ".writer.lock")):
            self.assertEqual(self.command("status")["state"], "prepared")

    def test_verify_cannot_open_holdout_from_search_candidate(self):
        self.command("plan", "-c", self.config)
        candidate = self.command("quantize")
        with self.assertRaisesRegex(ValueError, "sealed"):
            execute(["verify", "--manifest", candidate["manifest"], "-i", str(self.source),
                     "--goal", str(self.goal), "--ep-lib", "missing.so"])

    def test_recover_after_rename_before_state_publish(self):
        from unittest.mock import patch
        from xslim.mixed import write_json

        plan = self.command("plan", "-c", self.config)

        def crash_after_publish(path, data):
            if path.name == "state.json" and (self.run_dir / "candidates" / plan["digest"]).exists():
                raise OSError("interrupted")
            write_json(path, data)

        with patch("xslim.workspace.write_json", side_effect=crash_after_publish):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.command("quantize")
        self.assertIn(plan["digest"], self.command("resume")["candidates"])
        self.assertTrue(self.command("quantize")["cache_hit"])
        self.assertEqual(self.command("status")["used"]["full_conversions"], 1)

    def test_transfer_only_sealed_files_and_reject_changed_contract(self):
        from unittest.mock import patch

        self.command("plan", "-c", self.config)
        candidate = self.command("quantize")
        (Path(candidate["model"]).parent / "local-only.txt").write_text("private")
        with patch("xslim.evaluator.probe_device", return_value={"ep_sha256": "test"}), patch(
            "xslim.workspace._verify", return_value={"state": "delivered", "task_accuracy": "unverified",
                                                     "performance": {"p50_ms": 1, "p95_ms": 2}}
        ):
            self.command("finalize", "--ep-lib", "example")
        out = self.root / "delivery"
        self.command("export", "-o", out)
        self.assertFalse((out / "local-only.txt").exists())
        modified = json.loads(self.goal.read_text())
        modified["accuracy"]["outputs"][0]["min_cosine"] = -1
        self.goal.write_text(json.dumps(modified))
        with self.assertRaisesRegex(ValueError, "EVIDENCE_MISMATCH"):
            execute(["verify", "--manifest", str(out / "manifest.json"), "-i", str(self.source),
                     "--goal", str(self.goal), "--ep-lib", "other.so"])

    def test_holdout_detects_npz_reencoding(self):
        a = np.array([[1, 2]], np.float32)
        np.savez(self.root / "a.npz", x=a)
        np.savez_compressed(self.root / "b.npz", x=a)
        (self.root / "tuning.txt").write_text("a.npz\n")
        (self.root / "validation.txt").write_text("b.npz\n")
        modified = json.loads(self.goal.read_text())
        modified.update(workspace="run2")
        modified["inputs"]["format"] = "npz"
        self.goal.write_text(json.dumps(modified))
        with self.assertRaisesRegex(ValueError, "overlap"):
            execute(["prepare", "--goal", str(self.goal)])


    def test_sensitivity_branches_from_same_parent_and_leaves_it_current(self):
        plan = self.command("plan", "-c", self.config)
        self.command("quantize")
        group = plan["nodes"][0]["group_id"]
        report = self.command("analyze", "--mode", "sensitivity", "--restore", "fp32", "--groups", group)
        self.assertEqual(report["ranking"][0]["id"], group)
        self.assertEqual(report["ranking"][0]["gain"], 0)
        self.assertEqual(self.command("status")["current"], plan["digest"])
        self.assertEqual(self.command("status")["used"]["full_conversions"], 2)
        self.assertEqual(self.command("status")["used"]["local_trials"], 1)

    def test_evaluate_cpu_then_valid_patch(self):
        plan = self.command("plan", "-c", self.config)
        self.command("quantize")
        self.assertTrue(self.command("evaluate")["passed"])
        patch = {"schema_version": 1, "base_plan_digest": plan["digest"],
                 "overrides": [{"group_id": plan["nodes"][0]["group_id"], "use": "fp32"}]}
        self.patch.write_text(json.dumps(patch))
        self.assertEqual(self.command("plan", "--patch", self.patch)["nodes"][0]["precision"], "fp32")
        self.assertFalse(self.command("quantize")["cache_hit"])
        self.assertTrue(self.command("evaluate")["passed"])
        self.assertFalse(self.command("evaluate")["device_verified"])


    def test_local_search_respects_trial_cap_and_holdout(self):
        q = self.root / "request.json"
        trial = {"selection": "tensor", "domains": ["x"], "tuning": [{"x": "validation.npy"}],
                 "parameters": {"x": [{"scale": 1, "zero_point": 0}, {"scale": .5, "zero_point": 0}]}}
        q.write_text(json.dumps(trial))
        with self.assertRaisesRegex(ValueError, "Validation"):
            self.command("search-local", "--request", q)
        trial["tuning"] = [{"x": "tuning.npy"}]
        q.write_text(json.dumps(trial))
        result = execute(["search-local", f"--workspace={self.run_dir}", "--request", str(q)])
        self.assertEqual(result["trial_count"], 2)
        self.assertEqual(self.command("status")["used"]["local_trials"], 2)

    def test_interrupted_search_charges_each_started_trial(self):
        from unittest.mock import patch

        path = self.root / "search.json"
        path.write_text(json.dumps({"selection": "tensor", "domains": ["x"], "tuning": [{"x": "tuning.npy"}],
                                    "parameters": {"x": [{"scale": s, "zero_point": 0} for s in (1, .5, .25)]}}))
        with patch("xslim.calibration_v2.search.output_loss", side_effect=[{"nmse": 1.}, RuntimeError("interrupted")]):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                execute(["search-local", "--workspace", str(self.run_dir), "--request", str(path)])
        self.assertEqual(self.command("status")["used"]["local_trials"], 2)

    def test_cross_model_evidence_suggests_without_overriding_recipe(self):
        from unittest.mock import patch

        goal = json.loads(self.goal.read_text())
        goal["knowledge"] = {"mode": "shared_local"}
        # A finite measurement that misses the gate still proves a recovery.
        goal["accuracy"]["outputs"][0]["max_nmse"] = 0
        cfg = {"schema_version": 2, "precision_policy": {"int8_mode": "none", "default": "fp16"}}
        self.config.write_text(json.dumps(cfg))
        for split, value in [("tuning", 1.0), ("validation", 1.5)]:
            np.save(self.root / f"{split}.npy", np.full((1, 2, 1, 1), value, np.float32))
        with patch.dict("os.environ", {"XSLIM_KNOWLEDGE_HOME": str(self.root / "private"),
                                       "XSLIM_KNOWLEDGE_MODE": "shared_local"}):
            for i in range(3):
                name = f"comparison{i}"
                goal["workspace"] = name
                self.goal.write_text(json.dumps(goal))
                self.run_dir = self.root / name
                graph = h.make_graph([h.make_node("Conv", ["x", "w"], ["y"], group=2)], "dw",
                                     [h.make_tensor_value_info("x", T.FLOAT, [1, 2, 1, 1])],
                                     [h.make_tensor_value_info("y", T.FLOAT, [1, 2, 1, 1])],
                                     [h.make_tensor("w", T.FLOAT, [2, 1, 1, 1], [.12345 + i / 20, .6789])])
                onnx.save(h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 17)]), self.source)
                prepared = execute(["prepare", "--goal", str(self.goal)])
                if i == 2:
                    recipe, = prepared["recommendations"]["none"]
                    self.assertEqual(recipe["match"]["pattern"], "depthwise_conv")
                    self.assertIsNone(prepared["current"])
                    break
                plan = self.command("plan", "-c", self.config)
                self.command("quantize")
                self.assertFalse(self.command("evaluate")["passed"])
                self.patch.write_text(json.dumps({"schema_version": 1, "base_plan_digest": plan["digest"],
                                                  "overrides": [{"group_id": plan["nodes"][0]["group_id"],
                                                                 "use": "fp32"}]}))
                self.command("plan", "--patch", self.patch)
                self.command("quantize")
                self.command("evaluate")
        self.assertEqual(json.loads(self.config.read_text())["precision_policy"]["default"], "fp16")
