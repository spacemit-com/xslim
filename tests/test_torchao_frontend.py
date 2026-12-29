"""Integration boundaries for the optional native Torch PT2E workflow."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from xslim.torch import prepare


class TestOptionalFrontend(unittest.TestCase):
    def test_legacy_entrypoints_do_not_import_torchao(self):
        code = """
import sys
sys.modules['torchao'] = None
import xslim
import xslim.torch
from xslim.commands import capabilities, main
assert 'xslim.torch.pt2e' not in sys.modules
assert capabilities()['routes'] == ['static','dynamic','none']
assert main(['torch','capabilities','--json']) == 0
try:
    from xslim.torch.pt2e import XSlimQuantizer
except ImportError as error:
    assert 'xslim[torchao]' in str(error), error
else:
    raise AssertionError('expected a missing extra')
"""
        proc = subprocess.run([sys.executable, "-c", code], check=True, text=True, capture_output=True)
        result = json.loads(proc.stdout)["result"]
        self.assertFalse(result["available"])
        self.assertEqual(result["workflows"], [])
        self.assertFalse(result["onnx_export_available"])


@unittest.skipUnless(importlib.util.find_spec("torchao"), "requires the torchao extra")
class TestNativePrepare(unittest.TestCase):
    def setUp(self):
        from xslim.torch.pt2e import XSlimQuantizer

        self.addCleanup(torch.compiler.reset)
        self.quantizer = XSlimQuantizer

    def test_training_can_be_available_without_the_exporter(self):
        from xslim.torch import capabilities

        with patch.dict(sys.modules, {"onnxscript": None}):
            result = capabilities()
        self.assertTrue(result["available"])
        self.assertFalse(result["onnx_export_available"])
        self.assertIn("onnxscript", result["onnx_export_reason"])

    def test_frozen_bn_preserves_epsilon_and_source_mode(self):
        from torchao.quantization.pt2e import disable_fake_quant

        x = torch.randn(2, 3, 8, 8)
        net = nn.Sequential(nn.Conv2d(3, 4, 3, bias=False), nn.BatchNorm2d(4, eps=1e-3))
        net[1].running_var.fill_(1e-4)
        with torch.no_grad():
            ref = net.eval()(x)
        net.train()
        p = prepare(net, (x,), quantizer=self.quantizer(is_qat=True), freeze_bn=True)
        self.assertTrue(net[1].training)
        p.apply(disable_fake_quant)
        torch.testing.assert_close(p(x), ref, atol=2e-5, rtol=1e-5)

    def test_refuse_unsafe_folding(self):
        class Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, 1)
                self.bn = nn.BatchNorm2d(4)

            def forward(self, x):
                out = self.conv(x)
                return self.bn(out), out

        x = torch.randn(2, 3, 8, 8)
        with self.assertRaisesRegex(ValueError, "multiple users"):
            prepare(Shared().eval(), (x,), quantizer=self.quantizer())
        with self.assertRaisesRegex(ValueError, "unshared"):
            conv = nn.Conv2d(3, 3, 1)
            prepare(nn.Sequential(conv, nn.BatchNorm2d(3), conv).eval(), (x,), quantizer=self.quantizer())

    def test_model_mode_and_repeated_preparation(self):
        x = torch.randn(1, 4)
        q = self.quantizer()
        m = nn.Linear(4, 3)
        with self.assertRaisesRegex(ValueError, "eval"):
            prepare(m, (x,), quantizer=q)
        observed = prepare(m.eval(), (x,), quantizer=q)
        with self.assertRaisesRegex(ValueError, "unquantized"):
            prepare(observed, (x,), quantizer=q)

    @unittest.skipUnless(importlib.util.find_spec("onnxscript"), "requires onnxscript")
    def test_signed_onnx_round_trip(self):
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e

        x = torch.tensor([[-2.0, 0.0, 1.0, 3.0]])
        for qat in (False, True):
            with self.subTest(qat=qat), tempfile.TemporaryDirectory() as tmp:
                m = nn.Linear(4, 3, bias=False).train(qat)
                with torch.no_grad():
                    m.weight.copy_(torch.eye(3, 4))
                p = prepare(m, (x,), quantizer=self.quantizer(is_qat=qat))
                p(x)
                converted = convert_pt2e(p)
                path = Path(tmp) / "model.onnx"
                torch.onnx.export(converted, (x,), str(path), dynamo=True, opset_version=18, external_data=False)
                onnx.checker.check_model(str(path), full_check=True)
                graph = onnx.load(path).graph
                self.assertIn("QuantizeLinear", {node.op_type for node in graph.node})
                weights = [t for t in graph.initializer if len(t.dims) == 2]
                self.assertEqual([t.data_type for t in weights], [onnx.TensorProto.INT8])
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
                (result,) = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})
                np.testing.assert_allclose(result, converted(x).detach().numpy(), atol=1e-6, rtol=1e-5)
