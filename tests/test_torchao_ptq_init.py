"""End-to-end PTQ observer handoff, LSQ export and invalid state transitions."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

if importlib.util.find_spec("torchao"):
    from torchao.quantization.pt2e import FakeQuantizeBase, ObserverBase
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_qat_pt2e

    from xslim.torch import prepare
    from xslim.torch.pt2e import XSlimQuantizer
    from xslim.torch.pt2e.lsq import ScaleFakeQuantize


@unittest.skipUnless(importlib.util.find_spec("torchao"), "requires the torchao extra")
class TestPTQInit(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.compiler.reset)
        self.x = torch.tensor([[-2.0, 1.0, 0.1], [0.5, 3.0, -0.6]])
        self.model = nn.Linear(3, 2).train()
        with torch.no_grad():
            self.model.weight.copy_(torch.tensor([[0.2, 0.7, -0.1], [-0.9, 0.1, 0.2]]))
            self.model.bias.fill_(0.5)

    def test_legacy_and_invalid_combinations(self):
        self.assertEqual(XSlimQuantizer(is_qat=True).qparam_update, "ema")
        self.assertEqual(XSlimQuantizer(is_qat=True, qparam_init="ptq").qparam_update, "frozen")
        for kwargs in (
            {"qparam_init": "ptq"},
            {"is_qat": True, "qparam_update": "lsq"},
            {"is_qat": True, "qparam_init": "ptq", "qparam_update": "ema"},
            {"is_qat": True, "qparam_init": "typo"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                XSlimQuantizer(**kwargs)
        q = XSlimQuantizer(is_qat=True, qparam_init="ptq")
        with self.assertRaisesRegex(ValueError, "freeze_bn"):
            prepare(nn.Sequential(self.model, nn.BatchNorm1d(2)), (self.x,), quantizer=q)
        graph = torch.export.export(self.model, (self.x,), strict=True).module()
        with self.assertRaisesRegex(ValueError, "initialize_qat"):
            prepare_qat_pt2e(graph, q)

    def test_initialization_is_atomic_and_requires_calibration(self):
        q = XSlimQuantizer(is_qat=True, qparam_init="ptq")
        graph = prepare(self.model, (self.x,), quantizer=q)
        observers = [m for m in graph.modules() if isinstance(m, ObserverBase)]
        self.assertEqual(len(observers), 3)
        graph(self.x)
        saved = observers[-1].max_val.clone()
        observers[-1].max_val.fill_(-torch.inf)
        with self.assertRaisesRegex(ValueError, "uncalibrated"):
            q.initialize_qat(graph)
        self.assertFalse(any(isinstance(m, FakeQuantizeBase) for m in graph.modules()))
        observers[-1].max_val.copy_(saved)
        self.assertIs(q.initialize_qat(graph), graph)
        with self.assertRaises(ValueError):
            q.initialize_qat(graph)

    def test_shared_observer_aliases(self):
        q = XSlimQuantizer(is_qat=True, qparam_init="ptq", qparam_update="lsq")
        graph = prepare(self.model, (self.x,), quantizer=q)
        calls = [n for n in graph.graph.nodes if n.op == "call_module"]
        first, last = calls[0].target, calls[-1].target
        graph.set_submodule(last, graph.get_submodule(first))
        graph(self.x)
        q.initialize_qat(graph)
        self.assertIs(graph.get_submodule(first), graph.get_submodule(last))
        self.assertEqual(sum(isinstance(m, ScaleFakeQuantize) for m in graph.modules()), 2)

    @unittest.skipUnless(importlib.util.find_spec("onnxscript"), "requires onnxscript")
    def test_frozen_and_learned_scales_survive_conversion(self):
        import copy

        reference = prepare(copy.deepcopy(self.model).eval(), (self.x,), quantizer=XSlimQuantizer())
        reference(self.x)
        values = [m.calculate_qparams() for m in reference.modules() if isinstance(m, ObserverBase)]
        for update in ("frozen", "lsq"):
            q = XSlimQuantizer(is_qat=True, qparam_init="ptq", qparam_update=update)
            graph = prepare(copy.deepcopy(self.model), (self.x,), quantizer=q)
            with torch.no_grad():
                self.assertTrue(torch.equal(graph(self.x), self.model(self.x)))
            q.initialize_qat(graph)
            sites = [m for m in graph.modules() if isinstance(m, ScaleFakeQuantize)]
            self.assertEqual(len(sites), len(values))
            for mod, (s, z) in zip(sites, values):
                self.assertTrue(torch.equal(mod.scale, s))
                self.assertTrue(torch.equal(mod.zero_point, z))
                self.assertEqual(isinstance(mod.scale, nn.Parameter), update == "lsq")
            optimizer = torch.optim.SGD(graph.parameters(), lr=1e-4)
            graph(self.x).sum().backward()
            optimizer.step()
            for mod, (s, z) in zip(sites, values):
                self.assertEqual(torch.equal(mod.scale, s), update == "frozen")
                self.assertTrue(torch.equal(mod.zero_point, z))
            expected = graph(self.x).detach()
            converted = convert_pt2e(graph)
            torch.testing.assert_close(converted(self.x), expected, rtol=1e-5, atol=1e-6)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.onnx"
                torch.onnx.export(
                    converted, (self.x,), str(path), opset_version=18, dynamo=True, external_data=False, verbose=False
                )
                onnx.checker.check_model(str(path), full_check=True)
                g = onnx.load(path).graph
                data = {p.name: onnx.numpy_helper.to_array(p) for p in g.initializer}
                for channel in (True, False):
                    scales = [
                        data[n.input[1]].reshape(-1)
                        for n in g.node
                        if (
                            n.op_type == "DequantizeLinear" and n.input[0] in data
                            if channel
                            else n.op_type == "QuantizeLinear"
                        )
                    ]
                    golden = [m.scale.detach().numpy() for m in sites if m.is_per_channel == channel]
                    self.assertEqual(len(scales), len(golden))
                    for actual, ref in zip(scales, golden):
                        np.testing.assert_array_equal(actual, ref)
