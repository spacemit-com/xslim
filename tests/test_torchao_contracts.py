"""Protect the float branch, call-site identity and exported input contract."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e

import xslim.torch as native
from xslim.torch.pt2e import XSlimQuantizer, export_onnx


class NativeContracts(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.compiler.reset)

    def test_folding_cannot_overwrite_float_side_parameter(self):
        class Fork(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(1, 1, 1, bias=False)
                self.conv.weight_bias = nn.Parameter(torch.tensor([9.]))
                self.bn = nn.BatchNorm2d(1)

            def forward(self, x):
                return self.bn(self.conv(x)), self.conv.weight_bias * x

        x = torch.arange(1., 5.).view(1, 1, 2, 2)
        for qat in (False, True):
            with self.subTest(qat=qat):
                model = Fork().train(qat)
                with self.assertRaisesRegex(ValueError, r"conv\.weight_bias"):
                    native.prepare(model, (x,), quantizer=XSlimQuantizer(is_qat=qat), freeze_bn=qat)
                self.assertEqual(model.bn.training, qat)
                self.assertTrue(torch.equal(model(x)[1], 9 * x))

    def test_excluded_call_site_is_independent_of_tied_weight_owner(self):
        class Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(2, 2)
                self.b = nn.Linear(2, 2)
                self.b.weight = self.a.weight

            def forward(self, x):
                return self.a(x), self.b(x)

        x = torch.tensor([[1., -.25], [.3, -2.]])
        for i, excluded in enumerate(("a", "b")):
            with self.subTest(excluded=excluded):
                model = Tied().eval()
                ref = model(x)[i].detach()
                q = XSlimQuantizer(exclude_modules=[excluded])
                prepared = native.prepare(model, (x,), quantizer=q)
                self.assertEqual([d["module"] for d in q.decisions], ["a", "b"])
                self.assertEqual([d["module"] for d in q.decisions if d["precision"] == "fp32"], [excluded])
                prepared(x)
                converted = convert_pt2e(prepared)
                ops = [n for n in converted.graph.nodes if n.target == torch.ops.aten.linear.default]
                self.assertEqual(ops[i].args[1].op, "get_attr")
                self.assertEqual(ops[1 - i].args[1].target, torch.ops.quantized_decomposed.dequantize_per_channel.default)
                self.assertTrue(torch.equal(converted(x)[i], ref))

    def test_strict_nested_sequential_tied_call_sites(self):
        from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e

        model = nn.Sequential(nn.Sequential(nn.Linear(2, 2, bias=False)), nn.Linear(2, 2, bias=False)).eval()
        model[1].weight = model[0][0].weight
        captured = torch.export.export(model, (torch.ones(2, 2),), strict=True).module()
        q = XSlimQuantizer(exclude_modules=["0"])
        prepare_pt2e(captured, q)
        self.assertEqual([d["module"] for d in q.decisions], ["0.0", "1"])
        self.assertEqual([d["module"] for d in q.decisions if d["precision"] == "fp32"], ["0.0"])

    def test_dynamic_batch_survives_ptq_and_initialized_qat(self):
        x = torch.tensor([[-.25, .75], [1., -.5]])
        for wb, ab in ((8, 8), (4, 8), (4, 4)):
            for qat in (False, True):
                with self.subTest(wb=wb, ab=ab, qat=qat), TemporaryDirectory() as tmp:
                    model = nn.Linear(2, 2, bias=False).train(qat)
                    with torch.no_grad():
                        model.weight.copy_(torch.eye(2))
                    q = XSlimQuantizer(weight_bits=wb, activation_bits=ab, is_qat=qat, qparam_init="ptq" if qat else None)
                    batch = torch.export.Dim("batch", min=1, max=8)
                    prepared = native.prepare(model, (x,), quantizer=q, dynamic_shapes=({0: batch},))
                    prepared(x)
                    if qat:
                        q.initialize_qat(prepared)
                        prepared(x).sum().backward()
                    converted = convert_pt2e(prepared)
                    path = Path(tmp) / "dynamic.onnx"
                    export_onnx(converted, (x,), path, input_names=["features"])
                    proto = onnx.load(path)
                    for port in (*proto.graph.input, *proto.graph.output):
                        self.assertTrue(port.type.tensor_type.shape.dim[0].dim_param, port)
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 1
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
                    for n in (1, 2, 8):
                        test = x.repeat(4, 1)[:n]
                        actual, = session.run(None, {"features": test.numpy()})
                        np.testing.assert_allclose(actual, converted(test).detach().numpy(), rtol=1e-5, atol=1e-6)

    def test_frozen_dynamic_axis_fails_before_publishing(self):
        x = torch.ones(2, 2)
        batch = torch.export.Dim("batch", min=1, max=8)
        prepared = native.prepare(nn.Linear(2, 2).eval(), (x,), quantizer=XSlimQuantizer(),
                                  dynamic_shapes={"input": {0: batch}})
        prepared(x)
        converted = convert_pt2e(prepared)
        real_export = torch.onnx.export

        def drop_request(*args, **kwargs):
            kwargs.pop("dynamic_shapes", None)
            return real_export(*args, **kwargs)

        with TemporaryDirectory() as tmp, patch("torch.onnx.export", side_effect=drop_request):
            path = Path(tmp) / "frozen.onnx"
            with self.assertRaisesRegex(ValueError, "dynamic"):
                export_onnx(converted, (x,), path)
            self.assertFalse(path.exists())

    def test_public_frontend_rejects_missing_calibration_and_initialization(self):
        self.assertIs(native.XSlimQuantizer, XSlimQuantizer)
        self.assertIs(native.export_onnx, export_onnx)
        x = torch.randn(2, 2)
        for qat in (False, True):
            with self.subTest(qat=qat):
                q = native.XSlimQuantizer(is_qat=qat, qparam_init="ptq" if qat else None)
                prepared = native.prepare(nn.Linear(2, 2).train(qat), (x,), quantizer=q)
                if qat:
                    prepared(x)
                with self.assertRaisesRegex(ValueError, "initialize_qat" if qat else "calibrat"):
                    native.convert(prepared)
                if qat:
                    q.initialize_qat(prepared)
                else:
                    prepared(x)
                converted = native.convert(prepared)
                self.assertEqual(converted(x).shape, (2, 2))
                with self.assertRaisesRegex(ValueError, "prepared"):
                    native.convert(converted)
