"""Standalone deployment checks distinguish model validity, execution and provider evidence."""
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper

from xslim.evaluator import _session
from xslim.validation import validate_model


class ValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "model.onnx"
        self.sample = self.root / "input.npy"
        np.save(self.sample, np.ones((1, 2), np.float32))
        self.model()

    def model(self, op="Identity", *, binary=False):
        def port(name):
            return helper.make_tensor_value_info(name, T.FLOAT, ["N", 2])

        names = ["x", "offset"] if binary else ["x"]
        graph = helper.make_graph([helper.make_node(op, names, ["y"])], "case",
                                  [port(name) for name in names], [port("y")])
        onnx.save(helper.make_model(graph, ir_version=9,
                                    opset_imports=[helper.make_opsetid("", 18)]), self.path)

    def test_load_only_does_not_claim_inference(self):
        result = validate_model(self.path, optimization_level="basic")
        self.assertEqual(result["onnx_check"], "passed")
        self.assertEqual(result["ir_version"], 9)
        self.assertEqual(result["opsets"], {"": 18})
        self.assertFalse(result["external_data"])
        self.assertEqual(result["session"], "loaded")
        self.assertEqual(result["inference"], "not_run")
        self.assertEqual(result["sample_count"], 0)
        self.assertEqual(result["inputs"], [{"name": "x", "type": "tensor(float)", "shape": ["N", 2]}])
        self.assertEqual(result["optimization_level"], "basic")
        self.assertEqual(result["task_accuracy"], "unverified")
        self.assertEqual(result["runtime_precision"], "unverified")
        self.assertFalse(result["device_verified"])
        json.dumps(result, allow_nan=False)

    def test_external_weights_are_resolved_by_path_without_writing_artifacts(self):
        model = onnx.load(self.path)
        node = model.graph.node[0]
        node.op_type = "Add"
        node.input.append("offset")
        model.graph.initializer.append(onnx.numpy_helper.from_array(np.ones(2, np.float32), "offset"))
        onnx.save_model(model, self.path, save_as_external_data=True, location="weights.bin", size_threshold=0)
        original = {p.name: p.read_bytes() for p in self.root.iterdir()}
        result = validate_model(self.path, [self.sample])
        self.assertEqual(result["inference"], "passed")
        self.assertTrue(result["external_data"])
        self.assertEqual(result["model_sha256"], hashlib.sha256(original[self.path.name]).hexdigest())
        self.assertEqual(original, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_checker_failure_is_distinct_from_session_rejection(self):
        self.model(op="UnsupportedONNXOperation")
        with self.assertRaisesRegex(ValueError, "^ONNX_CHECK:"):
            validate_model(self.path)
        with patch("xslim.evaluator._session", side_effect=RuntimeError("unsupported target opset")):
            self.model()
            with self.assertRaisesRegex(RuntimeError, "^SESSION: .*unsupported target opset"):
                validate_model(self.path)

    def test_named_cases_report_actual_shapes_and_reject_wrong_names(self):
        self.model("Add", binary=True)
        cases = []
        for n in (1, 3):
            x = np.ones((n, 2), np.float32)
            cases.append(self.root / f"batch{n}.npz")
            np.savez(cases[-1], x=x, offset=x)
        result = validate_model(self.path, cases)
        self.assertEqual(result["inference"], "passed")
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual([case["output_shapes"]["y"] for case in result["cases"]], [[1, 2], [3, 2]])
        json.dumps(result, allow_nan=False)
        np.savez(cases[-1], x=x, extra=x)
        with self.assertRaisesRegex(ValueError, "^SAMPLE: .*batch3.npz"):
            validate_model(self.path, cases)

    def test_later_case_in_same_shape_bucket_must_be_executed(self):
        self.model("Sqrt")
        negative = self.root / "negative.npy"
        np.save(negative, -np.ones((1, 2), np.float32))
        with self.assertRaisesRegex(RuntimeError, "^INFERENCE: .*negative.npy.*y"):
            validate_model(self.path, [self.sample, negative])

    def test_ep_requires_an_assignment_for_every_shape(self):
        with self.assertRaisesRegex(ValueError, "^MISSING_INPUTS:"):
            validate_model(self.path, ep_lib="provider.so")
        with self.assertRaisesRegex(ValueError, "forbid"):
            validate_model(self.path, [self.sample], cpu_fallback="forbid")
        second = self.root / "second.npy"
        np.save(second, np.ones((2, 2), np.float32))
        samples = [self.sample, self.sample, second]
        device = SimpleNamespace(device=SimpleNamespace(device_id=0))
        provider = "SpacemiTExecutionProvider"
        profiles = [[provider], [provider, "CPUExecutionProvider"]]

        # Use the real CPU graph for inference and simulate only the provider trace.
        def create(path, target, device, profile=None):
            if profile is None:
                return _session(path, target)
            index = int(profile.name.split("_")[-1])
            profile.write_text(json.dumps([{"cat": "Node", "args": {"provider": p}} for p in profiles[index]]))
            return SimpleNamespace(run=lambda *args: None, end_profiling=lambda: profile)

        with patch("xslim.evaluator._register", return_value=(device, "digest")), patch(
                "xslim.evaluator._session", side_effect=create):
            result = validate_model(self.path, samples, ep_lib="provider.so")
            self.assertEqual(result["sample_count"], 3)
            self.assertEqual([p["cpu_events"] for p in result["partitions"]], [0, 1])
            with self.assertRaisesRegex(RuntimeError, "^EP_PROFILE: .*Forbidden fallback"):
                validate_model(self.path, samples, ep_lib="provider.so", cpu_fallback="forbid")
            profiles[1] = ["CPUExecutionProvider"]
            with self.assertRaisesRegex(RuntimeError, "^EP_PROFILE: .*SpacemiT"):
                validate_model(self.path, samples, ep_lib="provider.so")
