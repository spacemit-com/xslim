"""Static PTQ parameters reused for frozen-scale or learned-step-size QAT."""

import math

import torch
from torch import nn
from torchao.quantization.pt2e import FakeQuantizeBase
from torchao.quantization.pt2e.observer import HistogramObserver, PerChannelMinMaxObserver


class _LSQ(torch.autograd.Function):
    """Use native fake-quant rounding and STE masks, adding an LSQ scale gradient."""

    @staticmethod
    def forward(ctx, x, scale, zero_point, per_channel, qmin, qmax):
        ctx.qmin, ctx.qmax = qmin, qmax
        if per_channel:
            y, mask = torch.ops.aten.fake_quantize_per_channel_affine_cachemask(x, scale, zero_point, 0, qmin, qmax)
        else:
            y, mask = torch.ops.aten.fake_quantize_per_tensor_affine_cachemask(
                x, scale.item(), zero_point.item(), qmin, qmax
            )
        # Retain the input by reference. Compute the full-size scale derivative
        # only during backward instead of caching it for every activation.
        ctx.save_for_backward(x, scale, zero_point, mask)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, scale, zero_point, mask = ctx.saved_tensors
        shape = (scale.numel(),) + (1,) * (x.ndim - 1)
        lower = (ctx.qmin - zero_point).view(shape)
        upper = (ctx.qmax - zero_point).view(shape)
        u = x * scale.reciprocal().view(shape)
        # Inside the real-valued clipping range use round(u) - u. Outside
        # it only the clipped integer (relative to zero_point) contributes.
        delta = u.round().clamp_(lower, upper)
        u.masked_fill_((u <= lower) | (u >= upper), 0)
        delta.sub_(u).mul_(grad)
        n = x.numel() // scale.numel()
        ds = delta.reshape(scale.numel(), n).sum(1) / math.sqrt(n * ctx.qmax)
        return grad * mask, ds, None, None, None, None


class ScaleFakeQuantize(FakeQuantizeBase):
    """Reuse a calibrated signed INT4 or INT8 observer with fixed zero point and optional LSQ."""

    def __init__(self, observer, *, learnable: bool):
        super().__init__()
        if not isinstance(learnable, bool):
            raise TypeError("learnable must be a bool")
        if not isinstance(observer, (HistogramObserver, PerChannelMinMaxObserver)):
            raise TypeError("Expected a calibrated HistogramObserver or PerChannelMinMaxObserver")
        self.dtype = observer.dtype
        self.quant_min, self.quant_max = observer.quant_min, observer.quant_max
        self.qscheme = observer.qscheme
        self.is_dynamic = observer.is_dynamic
        self.ch_axis = getattr(observer, "ch_axis", -1)
        self.is_per_channel = isinstance(observer, PerChannelMinMaxObserver)
        if (
            self.dtype != torch.int8
            or self.is_dynamic
            or (self.quant_min, self.quant_max) not in ((-128, 127), (-8, 7))
            or (self.is_per_channel and (self.qscheme != torch.per_channel_symmetric or self.ch_axis != 0))
            or (not self.is_per_channel and self.qscheme != torch.per_tensor_affine)
        ):
            raise ValueError(
                "Expected static signed INT4/INT8 per-tensor affine or axis-0 per-channel symmetric quantization"
            )
        lo, hi = observer.min_val, observer.max_val
        if lo.numel() == 0 or not (torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all():
            raise ValueError("Observer is uncalibrated or its range is invalid")
        scale, zero = observer.calculate_qparams()
        if scale.numel() != lo.numel() or zero.shape != scale.shape or not (torch.isfinite(scale) & (scale > 0)).all():
            raise ValueError("Invalid calibrated scale or zero-point shape")
        if not ((zero >= self.quant_min) & (zero <= self.quant_max)).all() or (self.is_per_channel and zero.any()):
            raise ValueError("Invalid calibrated zero point")
        self.activation_post_process = observer  # TorchAO conversion detects the observer submodule.
        self.disable_observer()
        self.learnable = learnable
        scale = scale.detach().clone()
        if learnable:
            self.scale = nn.Parameter(scale)
        else:
            self.register_buffer("scale", scale)
        self.register_buffer("zero_point", zero.detach().to(torch.int32).clone())
        self.to(scale.device)

    def calculate_qparams(self):
        if not torch.isfinite(self.scale).all():
            raise ValueError("Non-finite quantization scale")
        if self.learnable:
            # Project only on violation, avoiding in-place version changes when
            # the same module is used by multiple edges before a backward pass.
            if (self.scale <= 0).any():
                with torch.no_grad():
                    self.scale.clamp_(min=torch.finfo(self.scale.dtype).eps)
        elif (self.scale <= 0).any():
            raise ValueError("Invalid frozen quantization scale")
        return self.scale.detach(), self.zero_point

    def forward(self, x):
        if self.observer_enabled[0]:
            raise RuntimeError("PTQ-initialized QAT requires frozen observers")
        if not self.fake_quant_enabled[0]:
            return x
        if self.is_per_channel and x.shape[0] != self.scale.numel():
            raise ValueError("Weight channels do not match the calibrated scale count")
        scale, zero = self.calculate_qparams()
        if self.learnable and x.numel():
            return _LSQ.apply(x, self.scale, zero, self.is_per_channel, self.quant_min, self.quant_max)
        if self.is_per_channel:
            return torch.fake_quantize_per_channel_affine(x, scale, zero, self.ch_axis, self.quant_min, self.quant_max)
        return torch.fake_quantize_per_tensor_affine(x, scale, zero, self.quant_min, self.quant_max)
