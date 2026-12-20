"""Check static-region boundaries against the exported QDQ graph and real ORT execution."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from xslim.precision import plan_model
from xslim.static_region import convert_static_regions


def model(nodes, weights, inputs, outputs):
    graph = helper.make_graph(nodes, "static_regions", inputs, outputs, initializer=weights)
    result = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    helper.set_model_props(result, {"key": "identity"})
    return result


def value(name, shape=(1, 2)):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def infer(graph, **feeds):
    onnx.checker.check_model(graph, full_check=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.add_session_config_entry("session.x64quantprecision", "1")
    session = ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    return session.run(None, feeds)


class TestStaticRegion(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.samples = np.array([[0.5, 2.0]], dtype=np.float32)

    def config(self, data=None):
        data = self.samples if data is None else data
        np.save(self.work / "sample.npy", data)
        listing = self.work / "inputs.txt"
        listing.write_text("sample.npy\n" * 10)
        return {
            "schema_version": 2,
            "calibration_parameters": {
                "input_parameters": [{"input_name": "x", "file_type": "npy", "data_list_path": str(listing)}],
                "calibration_step": 10, "calibration_device": "cpu", "calibration_type": "minmax",
            },
            "quantization_parameters": {"finetune_level": 0},
        }

    def test_two_regions_residual_shared_initializer_and_unselected_op(self):
        weight = numpy_helper.from_array(np.array([[1, 0.5], [-1, 1]], dtype=np.float32), "w")
        # h goes to a float consumer and a residual in another PPQ region.
        make = helper.make_node
        source = model([
            make("MatMul", ["x", "w"], ["h"], name="first"),
            make("Sin", ["h"], ["s"], name="PPQ_Operation_2"),
            make("Add", ["h", "s"], ["r"], name="sum"),
            make("MatMul", ["r", "w"], ["y"], name="last"),
            make("MatMul", ["x", "w"], ["float"], name="untouched"),
        ], [weight], [value("x")], [value("float"), value("r"), value("y")])
        original = source.SerializeToString()
        from xslim.ppq_decorator import OnnxParser

        calls = []
        build = OnnxParser.build

        def trace(parser, subgraph):
            calls.append([n.op_type for n in subgraph.graph.node])
            return build(parser, subgraph)

        report = {}
        with mock.patch.object(OnnxParser, "build", trace):
            converted = convert_static_regions(source, [[0], [2, 3]], {}, self.config(), report=report)
        self.assertEqual(calls, [["MatMul"], ["Add", "MatMul"]])
        self.assertEqual(source.SerializeToString(), original)
        self.assertEqual(converted.metadata_props, source.metadata_props)
        self.assertEqual(converted.graph.output, source.graph.output)
        self.assertEqual(report["regions"][1]["inputs"], ["h", "s"])
        self.assertEqual(report["regions"][1]["outputs"], ["r", "y"])
        self.assertTrue(all(item["domains"] for item in report["regions"]))
        nodes = {n.name: n for n in converted.graph.node}
        producers = {output: n for n in converted.graph.node for output in n.output}
        self.assertEqual(len(nodes), len(converted.graph.node))
        # Both sides of this residual observe the same h with the same qparams.
        # The downstream region must reuse the upstream reconstructed edge.
        self.assertEqual(nodes["sum"].input[0], "h")
        for name in ["first", "sum", "last"]:
            self.assertTrue(all(producers[x].op_type == "DequantizeLinear" for x in nodes[name].input))
        self.assertEqual(nodes["untouched"], source.graph.node[-1])
        expected = infer(source, x=self.samples)
        actual = infer(converted, x=self.samples)
        np.testing.assert_array_equal(actual[0], expected[0])
        for left, right in zip(actual[1:], expected[1:]):
            np.testing.assert_allclose(left, right, rtol=0, atol=0.1)

    def test_conv_weight_shared_across_regions_remains_independent(self):
        shape = [1, 2, 1, 2]
        x = np.array([[[[1, -1]], [[0.5, -0.5]]]], dtype=np.float32)
        w = numpy_helper.from_array(np.array([1, 0.25, -0.2, 1], dtype=np.float32).reshape(2, 2, 1, 1), "w")
        source = model([
            helper.make_node("Conv", ["x", "w"], ["PPQ_Variable_3"], name="PPQ_Operation_2"),
            helper.make_node("Relu", ["PPQ_Variable_3"], ["r"], name="float_island"),
            helper.make_node("Conv", ["r", "w"], ["y"], name="second"),
        ], [w], [value("x", shape)], [value("y", shape)])
        profiles = {0: {"weight": {"granularity": "per_channel"}}, 2: {"weight": {"granularity": "per_tensor"}}}
        result = convert_static_regions(source, [[0], [2]], profiles, self.config(x))
        by_name = {v.name: v for v in result.graph.initializer}
        producers = {name: n for n in result.graph.node for name in n.output}
        dqs = [producers[node.input[1]] for node in result.graph.node if node.op_type == "Conv"]
        self.assertNotEqual(dqs[0].input[0], dqs[1].input[0])
        self.assertEqual([list(by_name[n.input[1]].dims) for n in dqs], [[2], []])
        np.testing.assert_allclose(infer(result, x=x)[0], infer(source, x=x)[0], rtol=0, atol=0.1)

    def test_auto_tensor_calibration_uses_the_selected_parameters(self):
        source = model([helper.make_node("Relu", ["x"], ["y"], name="relu")], [], [value("x")], [value("y")])
        profile = {"activation": {"dtype": "uint8", "calibration": "auto", "selection": "tensor",
                                  "candidates": [{"method": "minmax"}, {"method": "kl"}]}}
        report = {}
        result = convert_static_regions(source, [[0]], {0: profile}, self.config(), report=report)
        region = report["regions"][0]
        self.assertEqual(len(region["selections"]), 2)
        choice = next(s for s in region["selections"] if s["tensor"] == "x")
        actual = next(d for d in region["domains"] if d["tensor"] == "x")
        self.assertEqual(choice["statistics"]["batches"], 10)
        self.assertEqual(actual["dtype"], "uint8")
        self.assertEqual((choice["scale"], choice["zero_point"]), (actual["scale"], actual["zero_point"]))
        np.testing.assert_allclose(infer(result, x=self.samples)[0], self.samples, rtol=0, atol=0.01)

    def test_incompatible_shared_domain_profiles_rejected(self):
        source = model([
            helper.make_node("Relu", ["x"], ["a"], name="relu"),
            helper.make_node("Add", ["a", "x"], ["y"], name="add"),
        ], [], [value("x")], [value("y")])
        profiles = {0: {"activation": {"calibration": "kl"}}, 1: {"activation": {"calibration": "mse"}}}
        with self.assertRaisesRegex(ValueError, "shared domain"):
            convert_static_regions(source, [[0, 1]], profiles, self.config())

    def test_missing_samples_and_unsupported_requested_policy_fail_before_calibration(self):
        source = model([helper.make_node("Relu", ["x"], ["y"], name="relu")], [], [value("x")], [value("y")])
        with self.assertRaisesRegex(ValueError, "MISSING_INPUTS"):
            convert_static_regions(source, [[0]], {}, {})
        with self.assertRaisesRegex(ValueError, "search-local"):
            convert_static_regions(source, [[0]], {0: {"activation": {"selection": "block"}}}, self.config())

    def test_different_scales_on_the_same_source_must_not_be_reused(self):
        source = model([
            helper.make_node("Relu", ["x"], ["a"], name="unsigned"),
            helper.make_node("Relu", ["x"], ["b"], name="signed"),
        ], [], [value("x")], [value("a"), value("b")])
        profiles = {0: {"activation": {"dtype": "uint8"}}, 1: {"activation": {"symmetric": True}}}
        result = convert_static_regions(source, [[0], [1]], profiles, self.config())
        points = {v.name: v.data_type for v in result.graph.initializer}
        dtypes = [points[n.input[2]] for n in result.graph.node if n.op_type == "QuantizeLinear" and n.input[0] == "x"]
        self.assertCountEqual(dtypes, [TensorProto.INT8, TensorProto.UINT8])
        for out in infer(result, x=self.samples):
            np.testing.assert_allclose(out, self.samples, rtol=0, atol=0.02)

    def test_overridable_initializer_cannot_be_frozen_in_static_region(self):
        source = model([helper.make_node("Add", ["x", "offset"], ["y"], name="sum")],
                       [numpy_helper.from_array(self.samples, "offset")],
                       [value("x"), value("offset")], [value("y")])
        policy = {"int8_mode": "static", "default": "int8", "fallback": ["fp32"]}
        config = {"schema_version": 2, "precision_policy": policy}
        self.assertEqual(plan_model(source, config)["nodes"][0]["precision"], "fp32")
        policy["rules"] = [{"id": "forced", "match": {"name": "sum"}, "use": "int8"}]
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED"):
            plan_model(source, config)
        with self.assertRaisesRegex(ValueError, "overridable"):
            convert_static_regions(source, [[0]], {}, self.config())

    def test_default_falls_back_for_unsupported_static_profile(self):
        weight = numpy_helper.from_array(np.ones((1, 1, 3, 3), np.float32), "w")
        source = model([helper.make_node("ConvTranspose", ["x", "w"], ["y"], name="up", pads=[0, 0, 1, 1])],
                       [weight], [value("x", [1, 1, 2, 2])], [value("y", [1, 1, 3, 3])])
        policy = {"int8_mode": "static", "default": "int8", "fallback": ["fp16", "fp32"]}
        config = {"schema_version": 2, "precision_policy": policy}
        node, = plan_model(source, config)["nodes"]
        self.assertEqual((node["precision"], node["fallback_from"]), ("fp16", "int8"))
        policy["rules"] = [{"id": "forced", "match": {"name": "up"}, "use": "int8"}]
        with self.assertRaisesRegex(ValueError, "uniform explicit padding"):
            plan_model(source, config)

    def test_runtime_gemm_bias_stays_floating(self):
        source = model([helper.make_node("Gemm", ["x", "w", "b"], ["y"], name="gemm")],
                       [numpy_helper.from_array(np.eye(2, dtype=np.float32), "w")],
                       [value("x"), value("b")], [value("y")])
        cfg = self.config()
        params = cfg["calibration_parameters"]["input_parameters"]
        params.append(dict(params[0], input_name="b"))
        result = convert_static_regions(source, [[0]], {0: {"bias": {"dtype": "fp32"}}}, cfg)
        gemm = next(n for n in result.graph.node if n.op_type == "Gemm")
        self.assertEqual(gemm.input[2], "b")
        self.assertNotEqual(gemm.input[0], "x")
        np.testing.assert_allclose(infer(result, x=self.samples, b=self.samples)[0], 2 * self.samples,
                                   rtol=0, atol=.04)
        with self.assertRaisesRegex(ValueError, "constant"):
            convert_static_regions(source, [[0]], {0: {"bias": {"dtype": "int32"}}}, cfg)

    def test_convolution_transpose_uses_a_real_per_channel_weight_and_integer_bias(self):
        shape = [1, 2, 1, 2]
        x = np.array([[[[0.3, 0.4]], [[0.5, 0.6]]]], dtype=np.float32)
        w = numpy_helper.from_array(np.arange(1, 5, dtype=np.float32).reshape(2, 2, 1, 1) / 4, "w")
        b = numpy_helper.from_array(np.array([0.2, 0.3], dtype=np.float32), "b")
        source = model([helper.make_node("ConvTranspose", ["x", "w", "b"], ["y"], name="target")],
                       [w, b], [value("x", shape)], [value("y", shape)])
        profiles = {0: {"weight": {"granularity": "per_channel"}, "bias": {"dtype": "int32"}}}
        result = convert_static_regions(source, [[0]], profiles, self.config(x))
        dqs = {v: n for n in result.graph.node for v in n.output if n.op_type == "DequantizeLinear"}
        conv = next(n for n in result.graph.node if n.name == "target")
        wdq, bdq = (dqs[v] for v in conv.input[1:])
        self.assertEqual([a.i for a in wdq.attribute if a.name == "axis"], [1])
        params = {v.name: v for v in result.graph.initializer}
        self.assertEqual(params[bdq.input[0]].data_type, TensorProto.INT32)
        np.testing.assert_allclose(infer(result, x=x)[0], infer(source, x=x)[0], rtol=0, atol=0.1)

    def test_multi_input_reference_taps_share_one_forward_per_batch(self):
        from xslim.calibration_v2 import replay

        make = helper.make_node
        source = model([
            make("Abs", ["x"], ["a"], name="left"),
            make("Abs", ["z"], ["b"], name="right"),
            make("Sub", ["a", "b"], ["difference"], name="sub"),
            make("Relu", ["b"], ["positive"], name="relu"),
        ], [], [value("x"), value("z")], [value("difference"), value("positive")])
        z = np.array([[0.25, 0.5]], dtype=np.float32)
        np.save(self.work / "z.npy", z[0])
        inputs = self.work / "z.txt"
        inputs.write_text("z.npy\n" * 10)
        config = self.config()
        config["calibration_parameters"]["input_parameters"].insert(
            0, {"input_name": "z", "file_type": "npy", "data_list_path": str(inputs)})
        real_session = replay.session
        sessions = []

        def trace(tapped):
            session = mock.Mock(wraps=real_session(tapped))
            sessions.append(session)
            return session

        with mock.patch.object(replay, "session", trace):
            result = convert_static_regions(source, [[2], [3]], {}, config)
        self.assertEqual([s.run.call_count for s in sessions], [10])
        difference, positive = infer(result, x=self.samples, z=z)
        np.testing.assert_allclose(difference, self.samples - z, rtol=0, atol=0.02)
        np.testing.assert_allclose(positive, z, rtol=0, atol=0.01)

        inputs.write_text("z.npy\n" * 9)
        with self.assertRaisesRegex(ValueError, "same nonzero sample count"):
            convert_static_regions(source, [[2], [3]], {}, config)
