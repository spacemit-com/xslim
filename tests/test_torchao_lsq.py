"""Check the signed PTQ scale contract independently from the training loop."""

import importlib.util
import math
import unittest

import torch

HAS_TORCHAO = importlib.util.find_spec("torchao") is not None
if HAS_TORCHAO:
    from torchao.quantization.pt2e.observer import HistogramObserver, PerChannelMinMaxObserver

    from xslim.torch.pt2e.lsq import ScaleFakeQuantize


def _activation_observer():
    observer = HistogramObserver(dtype=torch.int8, qscheme=torch.per_tensor_affine)
    observer(torch.tensor([-2.0, 5.0]))
    return observer


def _weight_observer():
    observer = PerChannelMinMaxObserver(dtype=torch.int8, qscheme=torch.per_channel_symmetric, ch_axis=0)
    observer(torch.tensor([[-2.0, 3.0], [-0.25, 0.125]]))
    return observer


@unittest.skipUnless(HAS_TORCHAO, "requires the torchao extra")
class TestScaleFakeQuantize(unittest.TestCase):
    def test_activation_signed_zero_point_clipping_rounding_and_ste(self):
        # A negative, odd zero point distinguishes round(x/s) + z from
        # round(x/s + z). Include saturated values and ties on both sides.
        q = ScaleFakeQuantize(_activation_observer(), learnable=True)
        q.scale.detach().fill_(1.0)
        q.zero_point.fill_(-3)
        x = torch.tensor([[-180.0, -2.5, -1.5, 0.25, 1.5, 2.5, 180.0]], requires_grad=True)
        grad = torch.tensor([[0.5, -1.0, 1.5, 2.0, -0.5, 0.1, 0.75]])
        y = q(x)
        self.assertTrue(torch.equal(y, torch.fake_quantize_per_tensor_affine(x.detach(), 1.0, -3, -128, 127)))
        y.backward(grad)
        self.assertTrue(torch.equal(x.grad, grad * torch.tensor([0, 1, 1, 1, 1, 1, 0])))
        # The clipped derivatives use [qmin-z, qmax-z], per-element errors use nearest even.
        terms = torch.tensor([-125.0, 0.5, -0.5, -0.25, 0.5, -0.5, 130.0])
        expected = (terms * grad).sum() / math.sqrt(7 * 127)
        torch.testing.assert_close(q.scale.grad, expected.reshape(1), rtol=1e-6, atol=1e-7)

    def test_weight_gradient_is_scaled_by_values_per_output_channel(self):
        q = ScaleFakeQuantize(_weight_observer(), learnable=True)
        q.scale.detach().copy_(torch.tensor([0.5, 2.0]))
        values = torch.tensor([[-140.0, 1.25, 2.5, 0.0], [1.5, 0.25, -0.125, 140.0]])
        x = (values * q.scale.detach()[:, None]).view(2, 1, 2, 2).requires_grad_()
        result = q(x)
        reference = torch.fake_quantize_per_channel_affine(x.detach(), q.scale.detach(), q.zero_point, 0, -128, 127)
        self.assertTrue(torch.equal(result, reference))
        result.sum().backward()
        expected = torch.tensor([-128.0 - 0.25 - 0.5, 0.5 - 0.25 + 0.125 + 127.0]) / math.sqrt(4 * 127)
        torch.testing.assert_close(q.scale.grad, expected, rtol=1e-6, atol=1e-7)
        self.assertEqual(x.grad[0, 0, 0, 0].item(), 0.0)
        self.assertEqual(x.grad[1, 0, 1, 1].item(), 0.0)
        self.assertEqual(x.grad.sum().item(), 6.0)

    def test_frozen_and_lsq_share_initial_values_and_keep_observer_frozen(self):
        observer = _activation_observer()
        frozen = ScaleFakeQuantize(observer, learnable=False)
        learned = ScaleFakeQuantize(observer, learnable=True)
        self.assertEqual(list(frozen.parameters()), [])
        self.assertEqual(list(dict(learned.named_parameters())), ["scale"])
        original_scale, original_zp = observer.calculate_qparams()
        histogram = observer.histogram.clone()
        x = torch.tensor([-3.0, 0.25, 1.5, 2.75, 5.75], requires_grad=True)
        self.assertTrue(torch.equal(frozen(x), learned(x)))
        frozen(x).sum().backward()
        dx = x.grad.clone()
        x.grad = None
        optimizer = torch.optim.SGD(learned.parameters(), lr=1e-5)
        # One learned parameter shared by two uses in a single autograd graph.
        (learned(x) + learned(x)).sum().backward()
        self.assertTrue(torch.equal(x.grad, 2 * dx))
        optimizer.step()
        self.assertFalse(torch.equal(learned.calculate_qparams()[0], original_scale))
        self.assertTrue(torch.equal(learned.calculate_qparams()[1], original_zp))
        self.assertTrue(torch.equal(frozen.calculate_qparams()[0], original_scale))
        self.assertTrue(torch.equal(observer.histogram, histogram))
        self.assertFalse(learned.observer_enabled.item())
        learned.disable_fake_quant()
        self.assertIs(learned(x), x)

    def test_state_dict_keeps_trained_scale_and_projects_an_invalid_step(self):
        q = ScaleFakeQuantize(_weight_observer(), learnable=True)
        q.scale.detach().copy_(torch.tensor([-1.0, 0.75]))
        restored = ScaleFakeQuantize(_weight_observer(), learnable=True)
        restored.load_state_dict(q.state_dict())
        scale, _ = restored.calculate_qparams()
        self.assertTrue((scale > 0).all())
        self.assertEqual(scale[1].item(), 0.75)
        restored.scale.detach().fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "scale"):
            restored.calculate_qparams()

    def test_rejects_uncalibrated_or_unsupported_observers(self):
        for observer in (
            HistogramObserver(dtype=torch.int8, qscheme=torch.per_tensor_affine),
            PerChannelMinMaxObserver(dtype=torch.int8, qscheme=torch.per_channel_symmetric),
        ):
            with self.assertRaisesRegex(ValueError, "uncalibrated"):
                ScaleFakeQuantize(observer, learnable=True)
        wrong_axis = PerChannelMinMaxObserver(dtype=torch.int8, qscheme=torch.per_channel_symmetric, ch_axis=1)
        with self.assertRaisesRegex(ValueError, "axis-0"):
            ScaleFakeQuantize(wrong_axis, learnable=True)
        bad = _activation_observer()
        bad.max_val.fill_(float("inf"))
        with self.assertRaisesRegex(ValueError, "range"):
            ScaleFakeQuantize(bad, learnable=False)
