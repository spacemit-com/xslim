"""PT2E signed 4-bit code ranges in INT8 carrier tensors."""

import copy
import importlib.util
import math
import unittest

import torch
from torch import nn

if importlib.util.find_spec("torchao"):
    from torchao.quantization.pt2e import ObserverBase
    from torchao.quantization.pt2e.observer import HistogramObserver, PerChannelMinMaxObserver
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e

    from xslim.torch import prepare
    from xslim.torch.pt2e import XSlimQuantizer
    from xslim.torch.pt2e.lsq import ScaleFakeQuantize


@unittest.skipUnless(importlib.util.find_spec("torchao"), "requires the torchao extra")
class TestW4Quantization(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.compiler.reset)
        self.x = torch.tensor([[-1.5, 1.5, 0.125], [-0.25, 2.0, 0.75]])
        self.layer = nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            self.layer.weight.copy_(torch.tensor([[-2.0, 2.0, -0.125], [0.1, 0.3, -0.5]]))

    def test_invalid_combinations(self):
        for bits in ((8, 4), (4, 3), (3, 8), (8.0, 8), (4, True)):
            with self.subTest(bits=bits), self.assertRaises((TypeError, ValueError)):
                XSlimQuantizer(weight_bits=bits[0], activation_bits=bits[1])
        with self.assertRaisesRegex(ValueError, "qparam_init='ptq'"):
            XSlimQuantizer(is_qat=True, weight_bits=4, qparam_init="ema")

    def test_calibration_key_rejects_wrong_grid_before_switching(self):
        q = XSlimQuantizer(is_qat=True, weight_bits=4, activation_bits=8, qparam_init="ptq")
        graph = prepare(self.layer, (self.x,), quantizer=q)
        graph(self.x)
        for w, a in ((4, 4), (8, 8)):
            bad = XSlimQuantizer(is_qat=True, weight_bits=w, activation_bits=a, qparam_init="ptq")
            with self.assertRaisesRegex(ValueError, "calibrated XSlim graph"):
                bad.initialize_qat(graph)
            self.assertFalse(any(isinstance(m, ScaleFakeQuantize) for m in graph.modules()))
        q.initialize_qat(graph)

    def test_both_grids_reuse_raw_ptq_statistics_and_convert_all_modes(self):
        # Reuse the W4A8 input histogram, but recompute qparams for the selected grid.
        reference = prepare(copy.deepcopy(self.layer).eval(), (self.x,), quantizer=XSlimQuantizer(weight_bits=4))
        reference(self.x)
        state = reference.state_dict()
        for bits in (8, 4):
            q = XSlimQuantizer(weight_bits=4, activation_bits=bits)
            ptq = prepare(copy.deepcopy(self.layer).eval(), (self.x,), quantizer=q)
            ptq(self.x)
            self.assertEqual(q.decisions[0]["precision"], f"w4a{bits}")
            observers = [m for m in ptq.modules() if isinstance(m, ObserverBase)]
            self.assertEqual(len(observers), 2)
            self.assertEqual([m.dst_nbins for m in observers if isinstance(m, HistogramObserver)], [2**bits])
            params = [m.calculate_qparams() for m in observers]
            self._check_codes(convert_pt2e(ptq), bits)
            for mode in ("frozen", "lsq"):
                with self.subTest(activation_bits=bits, mode=mode):
                    q = XSlimQuantizer(
                        weight_bits=4, activation_bits=bits, is_qat=True, qparam_init="ptq", qparam_update=mode
                    )
                    graph = prepare(copy.deepcopy(self.layer), (self.x,), quantizer=q)
                    graph.load_state_dict(state, strict=True)
                    q.initialize_qat(graph)
                    sites = [m for m in graph.modules() if isinstance(m, ScaleFakeQuantize)]
                    self.assertEqual(len(sites), len(params))
                    for site, (scale, zero) in zip(sites, params):
                        self.assertTrue(torch.equal(site.scale, scale))
                        self.assertTrue(torch.equal(site.zero_point, zero))
                        self.assertEqual(site.scale.requires_grad, mode == "lsq")
                    opt = torch.optim.SGD(graph.parameters(), lr=1e-5)
                    graph(self.x).square().mean().backward()
                    opt.step()
                    changed = [not torch.equal(m.scale, p[0]) for m, p in zip(sites, params)]
                    self.assertEqual(any(changed), mode == "lsq")
                    self._check_codes(convert_pt2e(graph), bits)

    def _check_codes(self, converted, bits):
        ops = torch.ops.quantized_decomposed
        nodes = list(converted.graph.nodes)
        (weight,) = [n for n in nodes if n.target == ops.dequantize_per_channel.default]
        self.assertEqual(weight.args[3:], (0, -8, 7, torch.int8))
        codes = getattr(converted, weight.args[0].target)
        self.assertEqual(codes.dtype, torch.int8)
        self.assertTrue(((codes >= -8) & (codes <= 7)).all())
        self.assertTrue((codes < 0).any() and (codes > 0).any())
        activations = [n for n in nodes if n.target == ops.quantize_per_tensor.default]
        self.assertEqual(len(activations), 1)
        bound = 2 ** (bits - 1)
        for n in activations:
            self.assertEqual(n.args[-3:], (-bound, bound - 1, torch.int8))
        self.assertTrue(torch.isfinite(converted(self.x)).all())

    def test_int4_affine_gradient_uses_logical_bounds_and_fixed_negative_zero_point(self):
        observer = HistogramObserver(dtype=torch.int8, qscheme=torch.per_tensor_affine, quant_min=-8, quant_max=7)
        observer(torch.tensor([-5.0, 10.0]))
        q = ScaleFakeQuantize(observer, learnable=True)
        q.scale.detach().fill_(1.0)
        q.zero_point.fill_(-3)
        x = torch.tensor([[-20.0, -1.5, 0.5, 1.25, 9.5, 20.0]], requires_grad=True)
        y = q(x)
        self.assertTrue(torch.equal(y, torch.tensor([[-5.0, -2.0, 0.0, 1.0, 10.0, 10.0]])))
        y.sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 0.0]])))
        expected = (-5 - 0.5 - 0.5 - 0.25 + 0.5 + 10) / math.sqrt(6 * 7)
        torch.testing.assert_close(q.scale.grad, torch.tensor([expected]), rtol=1e-6, atol=1e-7)

    def test_int4_weight_gradient_is_normalized_per_channel(self):
        observer = PerChannelMinMaxObserver(
            dtype=torch.int8, qscheme=torch.per_channel_symmetric, ch_axis=0, quant_min=-8, quant_max=7
        )
        observer(self.layer.weight)
        q = ScaleFakeQuantize(observer, learnable=True)
        q.scale.detach().copy_(torch.tensor([0.5, 2.0]))
        x = torch.tensor([[-6.0, 0.125, 0.75], [1.5, 1.0, 22.0]], requires_grad=True)
        y = q(x)
        self.assertTrue(torch.equal(y, torch.tensor([[-4.0, 0.0, 1.0], [2.0, 0.0, 14.0]])))
        y.sum().backward()
        expected = torch.tensor([-8 - 0.25 + 0.5, 0.25 - 0.5 + 7]) / math.sqrt(3 * 7)
        torch.testing.assert_close(q.scale.grad, expected, rtol=1e-6, atol=1e-7)
