"""Check the packed INT4 wire format and its actual saturation behavior."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, numpy_helper as nh
import onnxruntime as ort
import torch
from torch import nn

if importlib.util.find_spec("torchao"):
    from torchao.quantization.pt2e import FakeQuantizeBase
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e

    from xslim.torch import prepare
    from xslim.torch.pt2e import XSlimQuantizer, export_onnx


@unittest.skipUnless(importlib.util.find_spec("torchao"), "requires the torchao extra")
class TestPackedExport(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.compiler.reset)

    def test_relu6_has_no_pre_activation_low_bit_barrier(self):
        # A step above 6 before ReLU6 would put every value at a zero derivative.
        model = nn.Sequential(nn.Conv2d(1, 1, 1, bias=False), nn.ReLU6(), nn.Conv2d(1, 1, 1, bias=False)).train()
        for layer in (model[0], model[2]):
            nn.init.ones_(layer.weight)
        x = torch.tensor([[[[-100.0, -1.0, 3.0, 100.0]]]])
        q = XSlimQuantizer(weight_bits=4, activation_bits=4, is_qat=True, qparam_init="ptq")
        prepared = prepare(model, (x,), quantizer=q)
        prepared(x)
        self.assertEqual([d["output_observer"] for d in q.decisions], [None, None])
        q.initialize_qat(prepared)
        # One tensor at each input, with a distinct post-ReLU6 range.
        sites = [m for m in prepared.modules() if isinstance(m, FakeQuantizeBase) and not m.is_per_channel]
        self.assertEqual(len(sites), 2)
        self.assertGreater(sites[0].scale.item(), 6)
        self.assertLess(sites[1].scale.item(), 0.5)

    @unittest.skipUnless(importlib.util.find_spec("onnxscript"), "requires onnxscript")
    def test_odd_weight_count_signed_saturation_and_round_trip(self):
        example = torch.tensor([[-1.0, 0.0, 3.0]])
        for wb, ab in ((4, 4), (4, 8), (8, 8)):
            with self.subTest(w=wb, a=ab), tempfile.TemporaryDirectory() as tmp:
                model = nn.Linear(3, 3, bias=False).eval()
                with torch.no_grad():
                    model.weight.copy_(torch.diag(torch.tensor([1.0, -1.0, 1.0])))
                q = XSlimQuantizer(weight_bits=wb, activation_bits=ab)
                p = prepare(model, (example,), quantizer=q)
                p(example)
                converted = convert_pt2e(p)
                dst = Path(tmp) / "probe.onnx"
                export_onnx(converted, (example,), dst, input_names=["x"])
                with self.assertRaises(FileExistsError):
                    export_onnx(converted, (example,), dst)
                proto = onnx.load(dst)
                self.assertEqual(proto.opset_import[0].version, 21 if wb == 4 else 18)
                weights = {v.name: v for v in proto.graph.initializer}
                (w,) = [t for t in weights.values() if list(t.dims) == [3, 3]]
                self.assertEqual(w.data_type, T.INT4 if wb == 4 else T.INT8)
                self.assertEqual(len(w.raw_data), 5 if wb == 4 else 9)
                raw = next(
                    n
                    for n in converted.graph.nodes
                    if n.target == torch.ops.quantized_decomposed.dequantize_per_channel.default
                )
                np.testing.assert_array_equal(
                    nh.to_array(w).astype(np.int8), getattr(converted, raw.args[0].target).numpy()
                )
                (act,) = [n for n in proto.graph.node if n.op_type == "QuantizeLinear" and n.input[0] == "x"]
                self.assertEqual(weights[act.input[2]].data_type, T.INT4 if ab == 4 else T.INT8)
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                sess = ort.InferenceSession(str(dst), options, providers=["CPUExecutionProvider"])
                high = torch.tensor([[-100.0, 100.0, 0.125]])
                (actual,) = sess.run(None, {"x": high.numpy()})
                np.testing.assert_allclose(actual, converted(high).numpy(), rtol=1e-5, atol=1e-6)

    def test_shared_zero_point_and_out_of_range_weight(self):
        from xslim.torch.pt2e.export import _pack_int4

        # The W4 DQ and the A8 Q/DQ may share a deduplicated INT8 zero.
        h = onnx.helper
        model = h.make_model(
            h.make_graph(
                [
                    h.make_node("QuantizeLinear", ["x", "s", "z"], ["qx"]),
                    h.make_node("DequantizeLinear", ["qx", "s", "z"], ["a"]),
                    h.make_node("DequantizeLinear", ["w", "s", "z"], ["b"]),
                    h.make_node("Add", ["a", "b"], ["y"]),
                ],
                "shared",
                [h.make_tensor_value_info("x", T.FLOAT, [1])],
                [h.make_tensor_value_info("y", T.FLOAT, [1])],
                [
                    nh.from_array(np.array(0.25, np.float32), "s"),
                    nh.from_array(np.array(0, np.int8), "z"),
                    nh.from_array(np.array([8], np.int8), "w"),
                ],
            ),
            opset_imports=[h.make_opsetid("", 21)],
            ir_version=10,
        )
        with self.assertRaisesRegex(ValueError, "outside"):
            _pack_int4(model, 8)
        model.graph.initializer[2].CopyFrom(nh.from_array(np.array([-8], np.int8), "w"))
        _pack_int4(model, 8)
        onnx.checker.check_model(model, full_check=True)
        weights = {v.name: v.data_type for v in model.graph.initializer}
        self.assertEqual(weights[model.graph.node[0].input[2]], T.INT8)
        self.assertEqual(weights[model.graph.node[2].input[2]], T.INT4)
