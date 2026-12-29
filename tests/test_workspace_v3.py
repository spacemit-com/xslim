"""A versioned goal grants exact profile definitions, not permission to mix v2 routes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx

from test_precision_v3 import config, projection
from xslim.commands import execute


class WorkspaceV3(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.model = self.base / "source.onnx"
        onnx.save(projection(), self.model)
        self.cfg = config()
        for i, split in enumerate(("tuning", "validation")):
            np.save(self.base / f"{split}.npy", np.arange(7, dtype=np.float32).reshape(1, 7) + i)
            (self.base / f"{split}.txt").write_text(f"{split}.npy\n")
        self.goal = {"schema_version": 2, "workspace": "run", "model": "source.onnx",
                     "profiles": self.cfg["precision_policy"]["profiles"].copy(), "allow_mixed": False,
                     "inputs": {"tuning": "tuning.txt", "validation": "validation.txt", "format": "npy"},
                     "target": {"runner": "spacemit.ort_default"},
                     "knowledge": {"mode": "isolated"}, "budget": {"local_trials": 1},
                     "accuracy": {"kind": "numeric", "outputs": [
                         {"name": "y", "dtype": "float32", "min_cosine": .99, "max_nmse": 1., "zero_atol": 1e-6}]}}
        self.goalfile = self.write("goal", self.goal)
        execute(["prepare", "--goal", self.goalfile])

    def write(self, name, data):
        path = self.base / (name + ".json")
        path.write_text(json.dumps(data))
        return str(path)

    def cmd(self, name, *args):
        return execute([name, "--workspace", str(self.base / "run"), *args])

    def plan(self):
        return self.cmd("plan", "-c", self.write("config", self.cfg))

    def test_patch_replays_exact_bytes_and_invalidates_stale_parent(self):
        first = self.plan()
        a = self.cmd("quantize")
        self.assertTrue(self.cmd("quantize")["cache_hit"])
        change = self.write("patch", {"schema_version": 2, "base_plan_digest": first["digest"],
                            "overrides": [{"group_id": first["nodes"][0]["group_id"], "use": "small"}]})
        second = self.cmd("plan", "--patch", change)
        self.assertEqual(second["modes"], ["weight_only_int8"])
        with self.assertRaisesRegex(ValueError, "STALE_PLAN"):
            self.cmd("plan", "--patch", change)
        b = self.cmd("quantize")
        self.assertNotEqual(a["candidate"], b["candidate"])
        out = self.base / "replay.onnx"
        execute(["replay", "--manifest", b["manifest"], "-i", str(self.model), "-o", str(out)])
        self.assertEqual(out.read_bytes(), Path(b["model"]).read_bytes())
        self.assertIn("build_digest", json.loads(Path(b["manifest"]).read_text()))

    def test_same_name_cannot_change_goal_precision(self):
        self.cfg["precision_policy"]["profiles"]["dyn"] = {"mode": "weight_only_int8"}
        with self.assertRaisesRegex(ValueError, "ROUTE_CONFLICT"):
            self.plan()

    def test_token_change_needs_explicit_goal_authorization_and_new_candidate(self):
        # The model's batch is symbolic. Both strategies are eligible even at batch=1.
        self.cfg["precision_policy"]["profiles"]["dyn"]["activation"] = {"granularity": "per_token"}
        with self.assertRaisesRegex(ValueError, "ROUTE_CONFLICT"):
            self.plan()
        self.goal["workspace"] = "compare"
        profiles = {"whole": {"mode": "dynamic_int8"}, "rows": {"mode": "dynamic_int8",
                                                                  "activation": {"granularity": "per_token"}}}
        self.goal["profiles"] = profiles
        execute(["prepare", "--goal", self.write("comparison", self.goal)])
        cfg = {"schema_version": 3, "precision_policy": {"profiles": profiles, "default": "whole"}}

        def run(cmd, *args):
            return execute([cmd, "--workspace", str(self.base / "compare"), *args])

        whole = run("plan", "-c", self.write("versions", cfg))
        a = run("quantize")
        trials = run("analyze", "--mode", "profiles", "--profiles", "whole,rows")
        intervention, = trials["trials"].values()
        rows = run("plan", "--patch", self.write("switch", intervention["patch"]))
        b = run("quantize")
        self.assertEqual(whole["dynamic_activations"], {"per_tensor": 1})
        self.assertEqual(rows["dynamic_activations"], {"per_token": 1})
        self.assertNotEqual(a["candidate"], b["candidate"])
        self.assertTrue(b["cache_hit"])
        self.assertIn("QuantizeLinear", [n.op_type for n in onnx.load(b["model"]).graph.node])
        self.assertIn("DynamicQuantizeLinear", [n.op_type for n in onnx.load(a["model"]).graph.node])

    def test_reject_stale_build_cache(self):
        self.plan()
        self.cmd("quantize")
        with patch("xslim.workspace.build_environment", return_value={"different": True}):
            with self.assertRaisesRegex(ValueError, "STALE_BUILD"):
                self.cmd("quantize")

    def test_wrong_device_cannot_consume_the_holdout(self):
        from xslim.workspace import _preflight
        self.goal["target"]["architecture"] = "riscv64"
        with patch("xslim.evaluator.probe_device", return_value={"architecture": "x86_64"}):
            self.assertEqual(_preflight(self.goal, "other-host")["state"], "pending")

    def test_verify_binds_authorized_algorithms(self):
        from xslim.workspace import _contract
        from xslim.agent_v3 import prepare_profiles

        prepare_profiles(self.goal)
        contract = _contract(self.goal, {})
        self.assertNotEqual(contract, _contract(dict(self.goal, allow_mixed=True), {}))
        self.assertNotEqual(contract, _contract(dict(self.goal, profiles={}), {}))

    def test_preprocessing_identity_distinguishes_builtins_and_file_content(self):
        from xslim.agent_v3 import build_identity

        def key(name):
            cfg = {"calibration_parameters": {"input_parameters": [{"preprocess_file": name}]}}
            return build_identity({}, {"calibration": "fixed"}, cfg, {"calibration_required": True, "digest": "p"})

        self.assertNotEqual(key("IMAGENET"), key("PT_IMAGENET"))
        path = self.base / "processor.py"
        path.write_text("# first")
        before = key(str(path) + ":process")
        path.write_text("# second")
        self.assertNotEqual(before, key(str(path) + ":process"))

    def test_profile_search_keeps_parent_and_charges_budget(self):
        parent = self.plan()
        self.cmd("quantize")
        result = self.cmd("analyze", "--mode", "profiles", "--profiles", "small,fp32", "--max-trials", "2")
        self.assertEqual(len(result["trials"]), 1)
        self.assertEqual(result["stop_reason"], "budget")
        self.assertEqual(self.cmd("status")["current"], parent["digest"])
        self.assertEqual(self.cmd("status")["used"]["local_trials"], 1)
