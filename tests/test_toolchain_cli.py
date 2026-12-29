"""Test the public CLI as installed, including local schema references and JSON errors."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import xslim


class ToolchainCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "source.onnx"
        w = np.array([[127., -127.], [0., 127.]], dtype=np.float32)
        g = h.make_graph([h.make_node("Gemm", ["x", "w"], ["y"], name="project")], "linear",
                         [h.make_tensor_value_info("x", T.FLOAT, ["batch", 2])],
                         [h.make_tensor_value_info("y", T.FLOAT, ["batch", 2])], [nh.from_array(w, "w")])
        onnx.save(xslim.make_onnx_model(g, opset=18), self.model)
        self.config = self.root / "policy.json"
        self.config.write_text(json.dumps({
            "schema_version": 3, "model_parameters": {"onnx_model": self.model.name},
            "precision_policy": {"default": "fp32", "profiles": {
                "rows": {"mode": "dynamic_int8", "activation": {"granularity": "per_token"}}},
                "rules": [{"id": "head", "match": {"op_type": "Gemm"}, "use": "rows"}]},
        }))
        self.dest = self.root / "trial.onnx"

    def run_cli(self, *args, success=True):
        proc = subprocess.run([sys.executable, "-m", "xslim", *map(str, args)], capture_output=True, text=True)
        self.assertEqual(proc.returncode == 0, success, proc.stderr + proc.stdout)
        return proc

    def test_plan_convert_and_run_same_policy(self):
        sample = self.root / "sample.npy"
        np.save(sample, np.array([[0., 255.], [255., 0.]], dtype=np.float32))
        flags = ["-c", self.config, "--opset", "24", "--json"]
        plan = json.loads(self.run_cli("plan", *flags).stdout)["result"]
        result = json.loads(self.run_cli("quantize", *flags, "-o", self.dest).stdout)["result"]
        self.assertEqual(plan["target_opset"], 24)
        self.assertEqual(plan["digest"], result["digest"])
        self.assertEqual(onnx.load(self.dest).opset_import[0].version, 24)
        report = json.loads(self.run_cli("validate", "-i", self.dest, "--sample", sample, "--json").stdout)["result"]
        self.assertEqual(report["inference"], "passed")
        self.assertEqual(report["sample_count"], 1)
        self.assertEqual(report["task_accuracy"], "unverified")

    def test_opset_override_cannot_overwrite_source_policy(self):
        original = self.config.read_bytes()
        alias = self.dest.with_suffix(".report.json")
        self.config.rename(alias)
        proc = self.run_cli("-c", alias, "-o", self.dest, "--opset", "24", success=False)
        self.assertIn("aliases", proc.stderr)
        self.assertEqual(alias.read_bytes(), original)
        self.assertFalse(self.dest.exists())

    def test_version_and_capabilities_work_without_torch(self):
        code = """
import sys
sys.modules['torch'] = None
from xslim.commands import main
raise SystemExit(main(['capabilities', '--json']))
"""
        proc = subprocess.run([sys.executable, "-c", code], check=True, text=True, capture_output=True)
        caps = json.loads(proc.stdout)["result"]
        self.assertEqual(self.run_cli("--version").stdout.strip(), "xslim " + caps["version"])
        self.assertEqual(caps["version"], xslim.__version__)
        self.assertEqual(caps["runtime"]["onnx"], onnx.__version__)
        self.assertIn("validate", caps["commands"])
