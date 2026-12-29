# Copyright (c) 2026 SpacemiT. All rights reserved.
"""V3 activation quantization, typed controls and shared boundaries on CPU ORT."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from xslim import plan_model
from xslim.calibration_v2.replay import session
from xslim.mixed import apply_plan
from xslim.static_region import validate_static_profile


def port(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def model(nodes, inputs, outputs, **params):
    weights = [nh.from_array(np.asarray(value), name) for name, value in params.items()]
    graph = h.make_graph(nodes, "domains", inputs, outputs, weights)
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)


def rounded(x, graph, node):
    params = {t.name: nh.to_array(t) for t in graph.initializer}
    scale, zero = (params[key] for key in node.input[1:])
    limits = np.iinfo(zero.dtype)
    return (np.clip(np.rint(x / scale) + zero, limits.min, limits.max) - zero) * scale


class TestStaticDomains(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = {
            "schema_version": 3,
            "precision_policy": {"default": "s", "profiles": {"s": {"mode": "static_int8"}}},
            "calibration_parameters": {"calibration_step": 10, "calibration_device": "cpu",
                                       "calibration_type": "minmax", "input_parameters": []},
            "quantization_parameters": {"finetune_level": 0},
        }

    def sample(self, name, value, count=10):
        np.save(self.root / (name + ".npy"), value)
        listing = self.root / (name + ".txt")
        listing.write_text(f"{name}.npy\n" * count)
        self.config["calibration_parameters"]["input_parameters"].append({
            "input_name": name, "file_type": "npy", "data_list_path": str(listing)})

    def convert(self, source, cache=None):
        data = source.SerializeToString()
        plan = plan_model(source, self.config)
        result, report = apply_plan(source, plan, self.config, region_cache=cache)
        onnx.checker.check_model(result, full_check=True)
        self.assertEqual(data, source.SerializeToString())
        self.assertEqual(result.graph.input, source.graph.input)
        self.assertEqual(result.graph.output, source.graph.output)
        return result, report

    def test_dynamic_shape_and_public_fork_share_one_code_domain(self):
        x = np.linspace(-1, 2, 30, dtype=np.float32).reshape(1, 2, 3, 5)
        self.sample("x", x)
        source = model([
            h.make_node("MaxPool", ["x"], ["p"], name="pool", kernel_shape=[2, 2]),
            h.make_node("Transpose", ["p"], ["t"], name="transpose", perm=[0, 2, 3, 1]),
            h.make_node("Reshape", ["t", "shape"], ["r"], name="reshape"),
            h.make_node("Flatten", ["r"], ["f"], name="flatten"),
            h.make_node("Identity", ["x"], ["side"], name="bypass"),
        ], [port("x", ["batch", 2, 3, 5])],
            [port("p", ["batch", 2, 2, 4]), port("f", ["batch", 16]), port("side", ["batch", 2, 3, 5])],
            shape=[0, -1])
        source.graph.node[2].metadata_props.add(key="note", value="keep")
        self.config["precision_policy"]["rules"] = [
            {"id": "bypass", "match": {"name": "bypass"}, "use": "fp32", "locked": True}]
        for mode in ("reference", "progressive"):
            with self.subTest(mode=mode):
                self.config["calibration_parameters"]["source"] = mode
                result, report = self.convert(source)
                nodes = {n.name: n for n in result.graph.node}
                self.assertEqual(nodes["reshape"].input[1], "shape")
                self.assertEqual(nodes["reshape"].metadata_props, source.graph.node[2].metadata_props)
                self.assertEqual(nodes["transpose"].input[0], nodes["pool"].output[0])
                self.assertEqual(nodes["flatten"].input[0], nodes["reshape"].output[0])
                self.assertEqual([i["representation"] for i in report["realized"][:4]], ["integer_domain"] * 4)
                self.assertEqual(sum(n.op_type == "DequantizeLinear" for n in nodes.values()), 2)
                q, = [n for n in nodes.values() if n.op_type == "QuantizeLinear"]
                data = np.concatenate([x, x / 2, x / 3])
                pool, flattened, side = session(result).run(None, {"x": data})
                expected = rounded(data[:, :, 1:, 1:], result.graph, q)
                np.testing.assert_array_equal(pool, expected)
                np.testing.assert_array_equal(flattened, expected.transpose(0, 2, 3, 1).reshape(3, 16))
                np.testing.assert_array_equal(side, data)

    def test_gather_split_preserve_integer_ports_and_broadcast_is_opt_in(self):
        x = np.linspace(-1, 1, 7, dtype=np.float32).reshape(1, 7)
        idx = np.array([3, -2, 6, 0, 1], np.int32)
        self.sample("x", x)
        self.sample("idx", idx, count=1)
        source = model([
            h.make_node("Gather", ["x", "idx"], ["g"], name="pick", axis=1),
            h.make_node("Split", ["g", "counts"], ["a", "b"], name="split", axis=1),
        ], [port("x", ["n", 7]), port("idx", [5], T.INT32)],
            [port("a", ["n", 3]), port("b", ["n", 2])], counts=[3, 2])
        with self.assertRaisesRegex(ValueError, "same nonzero"):
            self.convert(source)
        self.config["calibration_parameters"].update(broadcast_single=True, calibration_batch_size=2)
        result, report = self.convert(source)
        self.assertEqual(report["regions"][0]["calibration_batches"], 5)
        q, = [n for n in result.graph.node if n.op_type == "QuantizeLinear"]
        a, b = session(result).run(None, {"x": x, "idx": idx})
        np.testing.assert_array_equal(np.concatenate((a, b), 1), rounded(x[:, idx], result.graph, q))

    def test_dynamic_lookup_with_constant_data_and_unsigned_codes(self):
        idx = np.array([-1, 0, 2], np.int32)
        table = np.linspace(-2, 1, 15, dtype=np.float32).reshape(5, 3)
        order = np.array([[0, 1], [1, 0], [0, 1]], np.int64)
        self.sample("idx", idx)
        self.config["precision_policy"]["profiles"]["s"]["activation"] = {"dtype": "uint8"}
        source = model([
            h.make_node("Gather", ["table", "idx"], ["g"], name="lookup"),
            h.make_node("Slice", ["g", "starts", "ends", "axes", "steps"], ["s"], name="slice"),
            h.make_node("GatherElements", ["s", "order"], ["a"], name="sort", axis=1),
            h.make_node("Unsqueeze", ["a", "last"], ["b"], name="expand"),
            h.make_node("Squeeze", ["b", "last"], ["y"], name="collapse"),
        ], [port("idx", [3], T.INT32)], [port("y", [3, 2])],
            table=table, order=order, starts=[-3], ends=[3], axes=[1], steps=[2], last=[-1])
        result, report = self.convert(source)
        q, = [n for n in result.graph.node if n.op_type == "QuantizeLinear"]
        self.assertEqual(q.input[0], "table")
        self.assertEqual([row["outputs"] for row in report["realized"]], [["UINT8"]] * 5)
        y, = session(result).run(None, {"idx": idx})
        expected = np.take_along_axis(table[idx, ::2], order, axis=1)
        np.testing.assert_array_equal(y, rounded(expected, result.graph, q))

    def test_constant_weight_alias_is_not_an_activation(self):
        source = model([
            h.make_node("Identity", ["w"], ["alias"], name="alias"),
            h.make_node("MatMul", ["x", "alias"], ["y"], name="projection"),
        ], [port("x", [1, 4])], [port("y", [1, 2])], w=np.ones((4, 2), np.float32))
        self.config["precision_policy"]["fallback"] = ["fp32"]
        result, report = self.convert(source)
        self.assertEqual(report["regions"], [])
        self.assertEqual(result.graph.node, source.graph.node)

    def test_concat_common_range_and_change_of_profile(self):
        a = np.array([[0.02, 0.1]], np.float32)
        b = np.array([[-30, 12, 1]], np.float32)
        self.sample("a", a)
        self.sample("b", b)
        source = model([
            h.make_node("Concat", ["a", "b"], ["c"], name="cat", axis=1),
            h.make_node("Identity", ["c"], ["y"], name="change"),
        ], [port("a", [1, 2]), port("b", [1, 3])], [port("c", [1, 5]), port("y", [1, 5])])
        policy = self.config["precision_policy"]
        policy["profiles"]["u"] = {"mode": "static_int8", "activation": {"dtype": "uint8"}}
        policy["rules"] = [{"id": "unsigned", "match": {"name": "change"}, "use": "u"}]
        result, _ = self.convert(source)
        q1, q2, q3 = [n for n in result.graph.node if n.op_type == "QuantizeLinear"]
        self.assertEqual(q1.input[1:], q2.input[1:])
        self.assertEqual(q3.input[0], "c")
        codes = {t.name: t.data_type for t in result.graph.initializer}
        self.assertEqual((codes[q1.input[2]], codes[q3.input[2]]), (T.INT8, T.UINT8))
        c, y = session(result).run(None, {"a": a, "b": b})
        np.testing.assert_array_equal(c, rounded(np.concatenate((a, b), 1), result.graph, q1))
        np.testing.assert_array_equal(y, rounded(c, result.graph, q3))

    def test_concat_only_reuses_the_exact_common_grid(self):
        x = np.array([[-4., 0., 2., 6.]], np.float32)
        self.sample("x", x)
        source = model([
            h.make_node("Split", ["x", "sizes"], ["lo", "hi"], name="split", axis=1),
            h.make_node("Concat", ["hi", "lo"], ["y"], name="join", axis=1),
        ], [port("x", [1, 4])], [port("y", [1, 4])], sizes=[2, 2])
        result, report = self.convert(source)
        nodes = {n.name: n for n in result.graph.node}
        self.assertEqual(nodes["join"].input, nodes["split"].output[::-1])
        q, = [n for n in nodes.values() if n.op_type == "QuantizeLinear"]
        self.assertEqual(report["realized"][1]["activation_scale"], q.input[1])
        y, = session(result).run(None, {"x": x})
        np.testing.assert_array_equal(y, rounded(x[:, [2, 3, 0, 1]], result.graph, q))
        # A narrow slice needs a different grid when it is repeated on both ports.
        source.graph.node[1].input[:] = ["hi", "hi"]
        result, _ = self.convert(source)
        q1, q2 = [n for n in result.graph.node if n.op_type == "QuantizeLinear"]
        self.assertEqual(q2.input[0], "hi")
        y, = session(result).run(None, {"x": x})
        np.testing.assert_array_equal(y, rounded(rounded(x[:, [2, 3, 2, 3]], result.graph, q1), result.graph, q2))

    def test_standard_activation_policies_preserve_auxiliary_tensors(self):
        x = np.linspace(-1, 1, 16, dtype=np.float32).reshape(1, 2, 2, 4)
        self.sample("x", x)
        self.config["calibration_parameters"]["calibration_type"] = "percentile"
        fixtures = {
            "AveragePool": ([], {"kernel_shape": [1, 1]}), "LRN": ([], {"size": 1}),
            "PRelu": (["slope"], {}), "GroupNormalization": (["gamma", "beta"], {"num_groups": 1}),
            "InstanceNormalization": (["gamma", "beta"], {}), "Pad": (["pads"], {}),
            "Resize": (["", "scale"], {}), "ReduceMean": (["axes"], {}),
        }
        params = {"slope": np.float32(.25), "gamma": np.ones(2, "f"), "beta": np.zeros(2, "f"),
                  "pads": [0] * 8, "scale": np.ones(4, "f"), "axes": [0]}
        for op in ("Sigmoid", "HardSigmoid", "HardSwish", "LeakyRelu", "Gelu", *fixtures):
            with self.subTest(op=op):
                aux, attrs = fixtures.get(op, ([], {}))
                node = h.make_node(op, ["x", *aux], ["y"], name="a", **attrs)
                source = model([node], [port("x", x.shape)], [port("y", x.shape)],
                               **{k: params[k] for k in aux if k})
                source.opset_import[0].version = 24
                result, report = self.convert(source)
                realized, = report["realized"]
                self.assertEqual(realized["representation"], "activation_qdq")
                self.assertEqual(realized["input_values"][1:], aux)
                self.assertEqual(report["op_counts"]["QuantizeLinear"], 2)
                expected, = session(source).run(None, {"x": x})
                actual, = session(result).run(None, {"x": x})
                np.testing.assert_allclose(actual, expected, atol=0.025, rtol=0)

    def test_norm_pool_and_activation_leave_parameters_float_and_bind_cache(self):
        x = np.linspace(-1, 2, 18, dtype=np.float32).reshape(1, 2, 3, 3)
        self.sample("x", x)
        source = model([
            h.make_node("LayerNormalization", ["x", "gamma"], ["n"], name="norm"),
            h.make_node("Clip", ["n", "", "max"], ["z"], name="clip"),
            h.make_node("GlobalAveragePool", ["z"], ["p"], name="pool"),
            h.make_node("Flatten", ["p"], ["y"], name="flat"),
        ], [port("x", x.shape)], [port("y", [1, 2])], gamma=np.ones(3, np.float32), max=np.float32(.25))
        cache = self.root / "cache"
        result, first = self.convert(source, cache)
        self.assertEqual([r["cache"] for r in first["regions"]], ["miss"] * 4)
        second, report = self.convert(source, cache)
        self.assertEqual([r["cache"] for r in report["regions"]], ["hit"] * 4)
        self.assertEqual(second, result)
        self.assertEqual([i["representation"] for i in report["realized"][:3]], ["activation_qdq"] * 3)
        nodes = {n.name: n for n in result.graph.node}
        self.assertEqual(nodes["clip"].input[1:], ["", "max"])
        self.assertEqual(nodes["norm"].input[1:], ["gamma"])
        self.assertEqual(sum(n.op_type == "QuantizeLinear" for n in nodes.values()), 4)
        actual, = session(result).run(None, {"x": x})
        reference, = session(source).run(None, {"x": x})
        np.testing.assert_allclose(actual, reference, atol=0.01, rtol=0)
        np.save(self.root / "x.npy", x * 2)
        _, changed = self.convert(source, cache)
        self.assertEqual(changed["regions"][0]["cache"], "miss")
        (cache / (first["regions"][0]["cache_key"] + ".json")).write_text("{}")
        np.save(self.root / "x.npy", x)
        with self.assertRaisesRegex(ValueError, "EVIDENCE_MISMATCH"):
            self.convert(source, cache)

    def test_ppq_dense_to_integer_to_dense_with_constant_weight(self):
        x = np.arange(15, dtype=np.float32).reshape(1, 1, 3, 5)
        self.sample("x", x)
        source = model([
            h.make_node("Constant", [], ["w"], name="literal", value=nh.from_array(np.ones((1, 1, 1, 1), "f"))),
            h.make_node("Conv", ["x", "w"], ["a"], name="conv", kernel_shape=[1, 1]),
            h.make_node("MaxPool", ["a"], ["p"], name="pool", kernel_shape=[2, 2]),
            h.make_node("Flatten", ["p"], ["f"], name="flat"),
            h.make_node("Gemm", ["f", "b"], ["y"], name="projection"),
        ], [port("x", x.shape)], [port("y", [1, 3]), port("p", [1, 1, 2, 4])],
            b=np.eye(8, 3, dtype=np.float32))
        self.config["precision_policy"]["fallback"] = ["fp32"]
        for mode in ("reference", "progressive"):
            with self.subTest(mode=mode):
                self.config["calibration_parameters"]["source"] = mode
                result, report = self.convert(source)
                nodes = {n.name: n for n in result.graph.node}
                self.assertEqual(nodes["pool"].output[0], nodes["flat"].input[0])
                self.assertEqual(report["regions"][1]["inherited_from"], "a")
                # Progressive calibration sees the exact upstream grid here. Reference calibration
                # sees FP32 values, so the PPQ input needs a distinct requantization step.
                reused = report["regions"][-1]["domains"][0].get("reused_tensor")
                self.assertEqual(reused, "f" if mode == "progressive" else None)
                self.assertEqual(nodes["projection"].input[0] == "f", mode == "progressive")
                actual, pool = session(result).run(None, {"x": x})
                np.testing.assert_allclose(actual, [[6, 7, 8]], atol=0.12, rtol=0)
                np.testing.assert_allclose(pool, x[:, :, 1:, 1:], atol=0.12, rtol=0)

    def test_mismatched_scale_after_byte_chain_is_rejected(self):
        from xslim.static_domains import lower_domains

        x = np.array([[.2, .7]], np.float32)
        self.sample("x", x)
        source = model([
            h.make_node("Identity", ["x"], ["a"], name="start"),
            h.make_node("Transpose", ["a"], ["y"], name="end"),
        ], [port("x", x.shape)], [port("y", [2, 1])])

        def corrupt(graph, *args):
            lower_domains(graph, *args)
            dq, = [n for n in graph.node if n.op_type == "DequantizeLinear"]
            graph.initializer.append(nh.from_array(np.float32(1), "bad_scale"))
            dq.input[1] = "bad_scale"

        with (patch("xslim.static_region.lower_domains", side_effect=corrupt),
              self.assertRaisesRegex(ValueError, "Inconsistent INT8")):
            self.convert(source)

    def test_indexed_maxpool_and_normalization_statistics_stay_float(self):
        source = model([
            h.make_node("MaxPool", ["x"], ["p", "i"], name="pool", kernel_shape=[2, 2]),
            h.make_node("LayerNormalization", ["p", "gamma"], ["y", "mean"], name="norm"),
        ], [port("x", [1, 1, 3, 3])],
            [port("y", [1, 1, 2, 2]), port("mean", [1, 1, 2, 1]), port("i", [1, 1, 2, 2], T.INT64)],
            gamma=np.ones(2, np.float32))
        self.config["precision_policy"]["fallback"] = ["fp32"]
        result, report = self.convert(source)
        self.assertEqual(report["regions"], [])
        self.assertEqual(result.graph.node, source.graph.node)
        # V2 continues to reject the new domains.
        node = h.make_node("Flatten", ["x"], ["y"], name="flat")
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED_REGION"):
            validate_static_profile(node, {}, {}, {})
