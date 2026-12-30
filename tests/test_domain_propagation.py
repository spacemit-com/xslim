# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Exercise signed domain propagation through actual PPQ region export and ONNX replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from test_static_domains import model, port
from xslim.calibration_v2.replay import session
from xslim.onnx import analyze, quantize


class DomainPropagation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = np.array([-12, -.5, -.125, .125, 2, 5, 6, 12], np.float32).reshape(1, 1, 2, 4)
        np.save(self.root / "x.npy", self.x)
        listing = self.root / "data.txt"
        listing.write_text("x.npy\n" * 10)
        self.cfg = {
            "schema_version": 3,
            "precision_policy": {"default": "s", "profiles": {"s": {"mode": "static_int8"}}},
            "calibration_parameters": {
                "calibration_step": 10, "calibration_device": "cpu", "calibration_type": "minmax",
                "input_parameters": [{"input_name": "x", "file_type": "npy", "data_list_path": str(listing)}],
            },
            "quantization_parameters": {"finetune_level": 0},
        }

    def source(self, *, public=False, residual=False, relu=False):
        w = np.ones((1, 1, 1, 1), np.float32)
        params = {"w": w, "b": np.array([.125], np.float32)}
        nodes = [h.make_node("Conv", ["x", "w", "b"], ["z"], name="stem", kernel_shape=[1, 1])]
        if relu:
            nodes.append(h.make_node("Relu", ["z"], ["y"], name="act"))
        else:
            params.update(lower=np.float32(0), upper=np.float32(6))
            nodes.append(h.make_node("Clip", ["z", "lower", "upper"], ["clipped" if residual else "y"], name="act"))
        nodes[-1].doc_string = "source activation"
        if residual:
            params["w2"] = w.copy()
            nodes.append(h.make_node("Conv", ["clipped", "w2"], ["branch"], name="branch", kernel_shape=[1, 1]))
            nodes.append(h.make_node("Add", ["z", "branch"], ["y"], name="skip"))
        outputs = [port("y", self.x.shape)]
        if public:
            outputs.append(port("z", self.x.shape))
        return model(nodes, [port("x", self.x.shape)], outputs, **params)

    def convert(self, source, *, enabled=True):
        config = self.cfg.copy()
        if enabled:
            config["quantization_parameters"] = dict(self.cfg["quantization_parameters"], propagate_domains=True)
        path = self.root / "out.onnx"
        result = quantize(source, config, path)
        onnx.checker.check_model(result, full_check=True)
        self.assertEqual(source.graph.input, result.graph.input)
        self.assertEqual(source.graph.output, result.graph.output)
        self.assertEqual(source.opset_import, result.opset_import)
        return result, json.loads(path.with_suffix(".report.json").read_text())

    def test_relu6_removes_private_rounding_and_keeps_graphwise_identity(self):
        src = self.source()
        before, _ = self.convert(src, enabled=False)
        after, report = self.convert(src)
        self.assertEqual(report["domain_propagation"]["relu6"], 1)
        old = [n.op_type for n in before.graph.node]
        new = [n.op_type for n in after.graph.node]
        self.assertIn("Clip", old)
        self.assertNotIn("Clip", new)
        for op in ("QuantizeLinear", "DequantizeLinear"):
            self.assertEqual(old.count(op) - new.count(op), 1)
        nodes = {n.name: n for n in after.graph.node}
        params = {v.name: v for v in after.graph.initializer}
        act = nodes["act"]
        self.assertEqual(act.op_type, "QuantizeLinear")
        self.assertEqual(act.doc_string, src.graph.node[1].doc_string)
        self.assertEqual(act.input[0], nodes["stem"].output[0])
        self.assertEqual(params[nodes["stem"].input[2]].data_type, T.FLOAT)
        self.assertEqual(params[act.input[2]].data_type, T.INT8)
        self.assertEqual(nh.to_array(params[act.input[2]]).item(), -128)
        self.assertEqual(report["realized"][1]["representation"], "relu6_saturation")
        domain, = [d for r in report["regions"] for d in r["domains"] if d["node"] == "act"]
        self.assertEqual(domain["tensor"], act.input[0])
        y, = session(after).run(None, {"x": self.x})
        expected = np.clip(self.x + .125, 0, 6)
        np.testing.assert_allclose(y, expected, atol=.15, rtol=0)
        self.assertEqual((y.min(), y.max()), (0, 6))
        metrics = analyze(src, after, feeds=[{"x": self.x}], report=report)
        output, = [m for m in metrics["observed"] if m["kind"] == "output"]
        self.assertEqual(output["max_abs"], np.abs(y.astype(np.float64) - expected).max())

    def test_relu_saturation_preserves_output_without_an_upper_clamp(self):
        src = self.source(relu=True)
        before, _ = self.convert(src, enabled=False)
        after, report = self.convert(src)
        self.assertEqual(report["domain_propagation"]["relu"], 1)
        self.assertEqual(report["realized"][1]["representation"], "relu_saturation")
        self.assertNotIn("Relu", [n.op_type for n in after.graph.node])
        out, = session(after).run(None, {"x": self.x})
        ref, = session(before).run(None, {"x": self.x})
        np.testing.assert_array_equal(out, ref)
        self.assertGreater(out.max(), 6)

    def test_public_pre_activation_and_locked_clip_keep_explicit_boundaries(self):
        for public in (True, False):
            with self.subTest(public=public):
                src = self.source(public=public)
                if not public:
                    self.cfg["precision_policy"]["rules"] = [
                        {"id": "lock", "match": {"name": "act"}, "use": "s", "locked": True}]
                after, report = self.convert(src)
                self.assertEqual(report["domain_propagation"]["relu6"], 0)
                producer = {v: n for n in after.graph.node for v in n.output}
                clip, = [n for n in after.graph.node if n.op_type == "Clip"]
                self.assertEqual(producer[clip.input[0]].op_type, "DequantizeLinear")
                if public:
                    _, raw = session(after).run(None, {"x": self.x})
                    self.assertLess(raw.min(), 0)
                    self.assertGreater(raw.max(), 6)

    def test_residual_reuses_the_fork_without_requantizing_the_clip_input(self):
        src = self.source(residual=True)
        before, _ = self.convert(src, enabled=False)
        after, report = self.convert(src)
        self.assertEqual(report["domain_propagation"]["residual"], 1)
        self.assertEqual(report["domain_propagation"]["relu6"], 0)
        old = {n.name: n for n in before.graph.node}
        new = {n.name: n for n in after.graph.node}
        self.assertNotEqual(old["skip"].input[0], old["act"].input[0])
        self.assertEqual(new["skip"].input[0], new["act"].input[0])
        self.assertEqual(new["act"].op_type, "Clip")
        y, = session(after).run(None, {"x": self.x})
        z = self.x + .125
        np.testing.assert_allclose(y, z + np.clip(z, 0, 6), atol=.3, rtol=0)

    def test_progressive_successor_observes_the_optimized_activation(self):
        from xslim.static_ppq import quantize_region

        self.cfg["calibration_parameters"]["source"] = "progressive"
        src = self.source()
        src.graph.initializer.append(nh.from_array(np.ones((1, 1, 1, 1), np.float32), "w2"))
        src.graph.node.append(h.make_node("Conv", ["y", "w2"], ["tail"], name="post", kernel_shape=[1, 1]))
        src.graph.output.append(port("tail", self.x.shape))
        feeds = []

        def record(fragment, profiles, batches, settings):
            feeds.append(batches[0])
            return quantize_region(fragment, profiles, batches, settings)

        with patch("xslim.static_ppq.quantize_region", side_effect=record):
            after, report = self.convert(src)
        self.assertEqual(report["domain_propagation"]["relu6"], 1)
        self.assertEqual(report["calibration_source"], "progressive")
        action, = report["domain_propagation"]["actions"]
        # Folding the clip can remove a quantizer from the already reported producer region.
        retired, = [d for d in report["regions"][0]["domains"] if d["node"] in action["removed"]]
        self.assertTrue(retired.get("removed"))
        y, _ = session(after).run(None, {"x": self.x})
        # Rewriting only after all PPQ regions were calibrated would leave the old doubly rounded values here.
        np.testing.assert_array_equal(feeds[-1]["/y"], y)
        np.testing.assert_allclose(y, np.clip(self.x + .125, 0, 6), atol=.15, rtol=0)

    def test_next_clip_does_not_steal_an_earlier_activation_quantizer(self):
        for relu, calibration in ((True, "reference"), (False, "progressive")):
            with self.subTest(first="Relu" if relu else "Clip", calibration=calibration):
                self.cfg["calibration_parameters"]["source"] = calibration
                src = self.source(relu=relu)
                src.graph.node[-1].output[0] = "middle"
                if relu:
                    src.graph.initializer.extend([nh.from_array(np.float32(0), "lower"),
                                                  nh.from_array(np.float32(6), "upper")])
                src.graph.node.append(h.make_node("Clip", ["middle", "lower", "upper"], ["y"], name="last"))
                after, report = self.convert(src)
                action, = report["domain_propagation"]["actions"]
                self.assertEqual(action["node"], "act")
                nodes = {n.name: n for n in after.graph.node}
                self.assertEqual(nodes["act"].op_type, "QuantizeLinear")
                self.assertEqual(nodes["last"].op_type, "Clip")
                producer = {v: n for n in after.graph.node for v in n.output}
                dq = producer[nodes["last"].input[0]]
                self.assertEqual(dq.op_type, "DequantizeLinear")
                self.assertEqual(dq.input[0], nodes["act"].output[0])
                y, = session(after).run(None, {"x": self.x})
                np.testing.assert_allclose(y, np.clip(self.x + .125, 0, 6), atol=.15, rtol=0)

    def test_region_cache_reuses_raw_observations_but_rechecks_progressive_inputs(self):
        from xslim.agent_v3 import build_identity
        from xslim.mixed import apply_plan
        from xslim.policy import read_config
        from xslim.precision import plan_model

        src = self.source()
        src.graph.initializer.append(nh.from_array(np.ones((1, 1, 1, 1), np.float32), "w2"))
        src.graph.node.append(h.make_node("Conv", ["y", "w2"], ["tail"], name="post", kernel_shape=[1, 1]))
        src.graph.output.append(port("tail", self.x.shape))

        def trial(selection):
            self.cfg["quantization_parameters"]["propagate_domains"] = selection
            cfg = read_config(self.cfg)
            plan = plan_model(src, cfg)
            scope, _ = build_identity({}, {"calibration": "fixed"}, cfg, plan)
            out, report = apply_plan(src, plan, cfg, region_cache=self.root / scope)
            onnx.checker.check_model(out, full_check=True)
            return out, [r["cache"] for r in report["regions"]], plan["digest"]

        for mode in ("reference", "progressive"):
            with self.subTest(mode=mode):
                self.cfg["calibration_parameters"]["source"] = mode
                old, old_hits, old_digest = trial(["relu"])
                updated, hits, new_digest = trial(["relu6"])
                self.assertNotEqual(old_digest, new_digest)
                self.assertEqual(old_hits, ["miss", "miss", "miss"])
                self.assertEqual(hits, ["hit", "hit", "miss" if mode == "progressive" else "hit"])
                self.assertIn("Clip", [n.op_type for n in old.graph.node])
                self.assertNotIn("Clip", [n.op_type for n in updated.graph.node])
                y, _ = session(updated).run(None, {"x": self.x})
                np.testing.assert_allclose(y, np.clip(self.x + .125, 0, 6), atol=.15, rtol=0)
                legacy, legacy_hits, _ = trial(True)
                self.assertEqual(legacy_hits, ["hit", "hit", "hit"])
                self.assertEqual(updated, legacy)
