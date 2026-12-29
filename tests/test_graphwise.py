"""Measure real ONNX boundary values across changing batches and precision profiles."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from xslim.graphwise import graphwise, render_markdown
from xslim.mixed import apply_plan
from xslim.policy import read_config
from xslim.precision import plan_model


def model(nodes, output="y", **weights):
    def port(name):
        return h.make_tensor_value_info(name, T.FLOAT, ["B", 2])

    graph = h.make_graph(nodes, "net", [port("x")], [port(output)],
                         [nh.from_array(np.asarray(v, np.float32), k) for k, v in weights.items()])
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)


def candidate(source, mode):
    cfg = read_config({"schema_version": 3, "precision_policy": {
        "default": mode if mode == "fp16" else "proj",
        "profiles": {} if mode == "fp16" else {"proj": {"mode": mode}},
    }})
    return apply_plan(source, plan_model(source, cfg), cfg)


class TestGraphwise(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = np.array([[0., 2.]], np.float32)
        self.source = model([h.make_node("Identity", ["x"], ["y"])])
        self.shift = model([h.make_node("Add", ["x", "offset"], ["y"])], offset=[1., -1.])

    def analyze_disk(self, source, config=None, **kwargs):
        from xslim.commands import execute
        from xslim.onnx import quantize

        ref, dst, sample = (self.root / name for name in ("source.onnx", "model.onnx", "sample.npy"))
        onnx.save(source, ref)
        np.save(sample, self.x)
        path = dst.with_suffix(".report.json")
        converted = quantize(ref, config, dst, **kwargs)
        report = json.loads(path.read_text())
        expected = graphwise(source, converted, feeds=[{"x": self.x}], report=report)
        actual = execute(["analyze", "-i", str(ref), "-q", str(dst), "--sample", str(sample), "--report", str(path)])
        self.assertEqual(expected, actual)
        return converted, report, actual

    def test_folded_constant_uses_consumer_weight_on_disk(self):
        tensor = nh.from_array(np.array([[.5, 1.], [127., 0.]], np.float32))
        source = model([h.make_node("Constant", [], ["w"], name="literal", value=tensor),
                        h.make_node("MatMul", ["x", "w"], ["y"], name="projection")])
        other, report, result = self.analyze_disk(source, preset="dynamic_int8")
        self.assertTrue(report["realized"][0]["folded"])
        self.assertFalse(result["omitted"])
        row, = [r for r in result["observed"] if r["kind"] == "weight"]
        self.assertEqual(row["reference"], "w")
        self.assertEqual(row["mse"], .0625)
        report["realized"][0]["output_values"] = ["wrong"]
        with self.assertRaisesRegex(ValueError, "report"):
            graphwise(source, other, feeds=[{"x": self.x}], report=report)

    def test_folded_static_gemm_uses_original_orientation(self):
        weight = np.array([[.2, -.4, 1.], [.7, .9, 2.]], np.float32)
        source = model([h.make_node("Constant", [], ["w"], name="literal", value=nh.from_array(weight)),
                        h.make_node("Gemm", ["x", "w"], ["y"], name="head")])
        source.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 3
        data = self.root / "data.txt"
        data.write_text("sample.npy\n" * 10)
        cfg = {"schema_version": 3,
               "precision_policy": {"default": "fp32", "profiles": {
                   "s": {"mode": "static_int8", "weight": {"granularity": "per_channel"}}},
                   "rules": [{"id": "head", "match": {"name": "head"}, "use": "s"}]},
               "calibration_parameters": {"calibration_step": 10, "calibration_device": "cpu",
                                          "calibration_type": "minmax", "input_parameters": [
                                              {"input_name": "x", "file_type": "npy", "data_list_path": str(data)}]},
               "quantization_parameters": {"finetune_level": 0}}
        other, report, result = self.analyze_disk(source, cfg)
        self.assertTrue(report["realized"][0]["folded"])
        realized = report["realized"][1]
        params = {w.name: nh.to_array(w) for w in other.graph.initializer}
        physical = params[realized["codes"]] * params[realized["scale"]][:, None]
        self.assertEqual(physical.shape, (3, 2))
        row, = [r for r in result["observed"] if r["kind"] == "weight"]
        self.assertEqual(row["mse"], np.mean((weight.astype(np.float64) - physical.T) ** 2))

    def test_private_integer_domain_is_decoded_before_measurement(self):
        self.x = np.array([[-.2, 1.]], np.float32)
        source = model([h.make_node("Transpose", ["x"], ["hidden"], name="flip", perm=[1, 0]),
                        h.make_node("Transpose", ["hidden"], ["y"], name="restore", perm=[1, 0])])
        data = self.root / "data.txt"
        data.write_text("sample.npy\n" * 10)
        cfg = {"schema_version": 3,
               "precision_policy": {"default": "s", "profiles": {"s": {"mode": "static_int8"}}},
               "calibration_parameters": {"calibration_step": 10, "calibration_device": "cpu",
                                          "calibration_type": "minmax", "input_parameters": [
                                              {"input_name": "x", "file_type": "npy", "data_list_path": str(data)}]},
               "quantization_parameters": {"finetune_level": 0}}
        other, report, result = self.analyze_disk(source, cfg)
        self.assertFalse(result["omitted"])
        self.assertEqual(report["realized"][0]["representation"], "integer_domain")
        rows = {r["reference"]: r for r in result["observed"]}
        self.assertNotEqual(rows["hidden"]["candidate"], "hidden")
        self.assertGreater(rows["y"]["mse"], 0.)
        self.assertEqual(rows["hidden"]["mse"], rows["y"]["mse"])
        report["realized"][0]["activation_scale"] = "stale"
        with self.assertRaisesRegex(ValueError, "report"):
            graphwise(source, other, feeds=[{"x": self.x}], report=report)

    def test_element_weighted_error_and_artifacts(self):
        path = self.root / "in.onnx"
        onnx.save(self.source, path)
        np.save(self.root / "one.npy", self.x)
        np.savez(self.root / "two.npz", x=np.ones((2, 2), np.float32))
        samples = [self.root / "one.npy", self.root / "two.npz"]
        dst = self.root / "out.md"
        result = graphwise(path, self.shift, samples=samples, output=dst)
        self.assertEqual(result["samples"], 2)
        row, = result["observed"]
        self.assertEqual((row["kind"], row["reference"], row["candidate"]), ("output", "y", "y"))
        self.assertEqual((row["samples"], row["elements"]), (2, 6))
        self.assertEqual((row["mse"], row["max_abs"]), (1., 1.))
        self.assertEqual((row["reference_min"], row["candidate_max"]), (0., 2.))
        self.assertAlmostEqual(row["snr_db"], 10 * np.log10(8 / 6))
        self.assertAlmostEqual(row["cosine"], 6 / np.sqrt(8 * 10))
        for key in ("counts", "reference_counts", "candidate_counts"):
            self.assertEqual(sum(row["histogram"][key]), 6)
        self.assertEqual(row["histogram"]["counts"][-3], 6)
        self.assertEqual(render_markdown(result), dst.read_text())
        self.assertIn("MSE", dst.read_text())
        for protected in [*samples, dst, path]:
            before = protected.read_bytes()
            with self.assertRaises((ValueError, FileExistsError)):
                graphwise(path, self.shift, samples=samples, output=protected)
            self.assertEqual(protected.read_bytes(), before)

    def test_dynamic_weight_mapping_and_transposed_gemm(self):
        source = model([h.make_node("Gemm", ["x", "w"], ["y"], name="linear", transB=1)],
                       w=[[.5, 127.], [0., 1.]])
        for mode in ("dynamic_int8", "weight_only_int8", "fp16"):
            with self.subTest(mode=mode):
                other, report = candidate(source, mode)
                before = [m.SerializeToString() for m in (source, other)]
                result = graphwise(source, other, feeds=[{"x": self.x}], report=report)
                self.assertEqual(before, [m.SerializeToString() for m in (source, other)])
                rows = {r["kind"]: r for r in result["observed"]}
                self.assertEqual(rows["weight"]["reference"], "w")
                self.assertEqual(rows["weight"]["mse"], 0. if mode == "fp16" else .0625)
                self.assertEqual(rows["output"]["candidate"], "y")
                self.assertEqual(result["omitted"], [])
                source.doc_string = "changed"
                with self.assertRaisesRegex(ValueError, "report"):
                    graphwise(source, other, feeds=[{"x": self.x}], report=report)
                source.ClearField("doc_string")

    def test_replay_generator_across_renamed_fp16_island(self):
        source = model([h.make_node("Relu", ["x"], ["middle"], name="relu"),
                        h.make_node("Sigmoid", ["middle"], ["y"], name="sigmoid")])
        other, report = candidate(source, "fp16")
        feeds = ({"x": self.x * i} for i in range(3))
        with patch("xslim.graphwise._GROUP_SIZE", 1):
            result = graphwise(source, other, feeds=feeds, report=report)
        rows = {r["reference"]: r for r in result["observed"]}
        self.assertEqual(rows["middle"]["kind"], "intermediate")
        self.assertNotEqual(rows["middle"]["candidate"], "middle")
        self.assertEqual(rows["middle"]["samples"], 3)
        self.assertEqual(rows["y"]["elements"], 6)
        self.assertIsNone(rows["middle"]["snr_db"])
        json.dumps(result, allow_nan=False)

    def test_shared_weight_uses_consumer_specific_dq(self):
        left = h.make_node("MatMul", ["x", "w"], ["a"], name="first")
        right = h.make_node("MatMul", ["x", "w"], ["b"], name="second")
        add = h.make_node("Add", ["a", "b"], ["y"])
        w = [[2., 1.], [1., 0.]]
        ref = model([left, right, add], w=w)
        dq = h.make_node("DequantizeLinear", ["codes", "s", "zp"], ["dequant"], axis=0)
        q_left = h.make_node("MatMul", ["x", "dequant"], ["a"], name="first")
        other = model([dq, q_left, right, add], w=w, s=[1., .5])
        for name, data in (("codes", [[3, 2], [4, 1]]), ("zp", [1, 2])):
            other.graph.initializer.append(nh.from_array(np.asarray(data, np.int8), name))
        result = graphwise(ref, other, feeds=[{"x": self.x}] * 3)
        rows = {r["node"]: r for r in result["observed"] if r["kind"] == "weight"}
        self.assertEqual(rows["first"]["mse"], .0625)
        self.assertEqual(rows["first"]["samples"], 1)
        self.assertEqual(rows["second"]["mse"], 0)
        self.assertEqual(rows["second"]["candidate"], "w")

    def test_omissions_and_zero_energy(self):
        ref = model([h.make_node("Neg", ["x"], ["hidden"]), h.make_node("Neg", ["hidden"], ["y"])])
        result = graphwise(ref, self.source, feeds=[{"x": self.x * 0}])
        self.assertEqual(result["omitted"][0]["reference"], "hidden")
        self.assertEqual(result["observed"][0]["mse"], 0)
        json.dumps(result, allow_nan=False)

    def test_fail_loud_before_publishing(self):
        dst = self.root / "assessment.md"
        for args in ({}, {"feeds": []}, {"samples": []}, {"samples": [], "feeds": []},
                     {"feeds": [{"bad": self.x}]}, {"feeds": [{"x": np.array([[np.nan, 0.]], np.float32)}]}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                graphwise(self.source, self.shift, **args, output=dst)
            self.assertFalse(dst.exists())
        wrong = model([h.make_node("Identity", ["x"], ["z"])], "z")
        invalid = model([h.make_node("Div", ["x", "zero"], ["y"])], zero=0.)
        for model_ in (wrong, invalid):
            with self.assertRaises(ValueError):
                graphwise(self.source, model_, feeds=[{"x": self.x}], output=dst)
            self.assertFalse(dst.exists())
