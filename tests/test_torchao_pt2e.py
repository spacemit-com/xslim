"""Edge-level and conversion contracts for the optional native Torch quantizer."""

import importlib.util
import unittest

import torch
from torch import nn

HAS_TORCHAO = importlib.util.find_spec("torchao") is not None
if HAS_TORCHAO:
    from torchao.quantization.pt2e import FakeQuantizeBase, move_exported_model_to_eval
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e, prepare_qat_pt2e

    from xslim.torch.pt2e import XSlimQuantizer


def _capture(model, *inputs):
    return torch.export.export(model, inputs, strict=True).module()


@unittest.skipUnless(HAS_TORCHAO, "requires the torchao extra")
class TestXSlimQuantizer(unittest.TestCase):
    def setUp(self):
        # Strict exports of unrelated toy modules share Dynamo's wrapper cache.
        torch.compiler.reset()

    def test_ptq_signed_per_channel_depthwise_and_linear(self):
        x = torch.randn(2, 4, 6, 6)
        model = nn.Sequential(
            nn.Conv2d(4, 4, 3, groups=4, bias=False), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(), nn.Linear(64, 3)
        ).eval()
        quantizer = XSlimQuantizer()
        prepared = prepare_pt2e(_capture(model, x), quantizer)
        self.assertEqual([d["module"] for d in quantizer.decisions], ["0", "4"])
        self.assertFalse(any(isinstance(m, FakeQuantizeBase) for m in prepared.modules()))
        prepared(x)
        converted = convert_pt2e(prepared)
        ops = torch.ops.quantized_decomposed
        weights = [n for n in converted.graph.nodes if n.target == ops.dequantize_per_channel.default]
        self.assertEqual(len(weights), 2)
        for n, channels in zip(weights, (4, 3)):
            value, scale, zero, axis, low, high, dtype = n.args
            self.assertEqual((axis, low, high, dtype), (0, -128, 127, torch.int8))
            self.assertEqual(getattr(converted, value.target).dtype, torch.int8)
            self.assertEqual(getattr(converted, scale.target).numel(), channels)
            self.assertEqual(torch.count_nonzero(getattr(converted, zero.target)).item(), 0)
        activations = [n for n in converted.graph.nodes if n.target == ops.quantize_per_tensor.default]
        # Input + pre-ReLU output + classifier input and output.
        self.assertEqual(len(activations), 4)
        self.assertTrue(all(n.args[-3:] == (-128, 127, torch.int8) for n in activations))
        self.assertEqual(converted(x).shape, (2, 3))
        with self.assertRaisesRegex(ValueError, "Already annotated or quantized"):
            XSlimQuantizer().annotate(converted)

    def test_string_padding_does_not_drop_a_conv_in_a_mixed_graph(self):
        x = torch.randn(2, 3, 6, 6)
        for qat in (False, True):
            with self.subTest(qat=qat):
                net = nn.Sequential(nn.Conv2d(3, 4, 3, padding="same"), nn.Conv2d(4, 5, 1)).train(qat)
                q = XSlimQuantizer(is_qat=qat)
                prepared = (prepare_qat_pt2e if qat else prepare_pt2e)(_capture(net, x), q)
                self.assertEqual([d["module"] for d in q.decisions], ["0", "1"])
                prepared(x)
                if qat:
                    move_exported_model_to_eval(prepared)
                converted = convert_pt2e(prepared)
                dq = torch.ops.quantized_decomposed.dequantize_per_channel.default
                self.assertEqual(sum(n.target == dq for n in converted.graph.nodes), 2)
                self.assertEqual(converted(x).shape, (2, 5, 6, 6))

    def test_string_padding_training_bn_requires_freezing(self):
        x = torch.randn(2, 3, 6, 6)
        model = nn.Sequential(nn.Conv2d(3, 4, 3, padding="same"), nn.BatchNorm2d(4)).train()
        with self.assertRaisesRegex(ValueError, "freeze_bn=True"):
            prepare_qat_pt2e(_capture(model, x), XSlimQuantizer(is_qat=True))

    def test_qat_batch_norm_weight_updates_and_conversion(self):
        torch.manual_seed(42)
        x = torch.randn(2, 3, 6, 6)
        model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.SiLU()).train()
        quantizer = XSlimQuantizer(is_qat=True)
        prepared = prepare_qat_pt2e(_capture(model, x), quantizer)
        fake = [m for m in prepared.modules() if isinstance(m, FakeQuantizeBase)]
        self.assertEqual(len(fake), 3)
        self.assertTrue(all(m.fake_quant_enabled.item() and m.dtype == torch.int8 for m in fake))
        weight = prepared.get_parameter("0.weight")
        original = weight.detach().clone()
        optimizer = torch.optim.SGD(prepared.parameters(), lr=1e-3)
        prepared(x).square().mean().backward()
        self.assertTrue(torch.isfinite(weight.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(weight, original))
        move_exported_model_to_eval(prepared)
        converted = convert_pt2e(prepared)
        self.assertTrue(torch.isfinite(converted(x)).all())
        self.assertFalse(any(n.target == torch.ops.aten.batch_norm.default for n in converted.graph.nodes))

    def test_nondefault_training_bn_is_not_silently_replaced(self):
        x = torch.randn(2, 3, 6, 6)
        model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4, eps=1e-3)).train()
        with self.assertRaisesRegex(ValueError, "freeze_bn=True"):
            prepare_qat_pt2e(_capture(model, x), XSlimQuantizer(is_qat=True))

    def test_side_paths_and_broadcast_add_stay_float(self):
        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(4, 4)
                self.b = nn.Linear(4, 4)

            def forward(self, x, offset):
                y = self.a(x)
                return self.b(y) + offset, torch.relu(y)

        x, b = torch.randn(2, 4), torch.randn(4)
        graph = _capture(Branch().eval(), x, b)
        q = XSlimQuantizer()
        prepared = prepare_pt2e(graph, q)
        self.assertEqual([d["output_observer"] for d in q.decisions], [None, None])
        prepared(x, b)
        converted = convert_pt2e(prepared)
        for op in (torch.ops.aten.relu.default, torch.ops.aten.add.Tensor):
            node = next(n for n in converted.graph.nodes if n.target == op)
            self.assertEqual(node.args[0].target, torch.ops.aten.linear.default)

    def test_exclude_subtree_and_reject_misspellings(self):
        x = torch.randn(2, 4)
        model = nn.Sequential(nn.Sequential(nn.Linear(4, 4)), nn.Linear(4, 4)).eval()
        with self.assertRaisesRegex(ValueError, "missing"):
            prepare_pt2e(_capture(model, x), XSlimQuantizer(exclude_modules=["missing"]))
        q = XSlimQuantizer(exclude_modules=["0"])
        graph = prepare_pt2e(_capture(model, x), q)
        self.assertEqual([d["precision"] for d in q.decisions], ["fp32", "int8"])
        graph(x)
        converted = convert_pt2e(graph)
        self.assertEqual(converted.get_parameter("0.0.weight").dtype, torch.float32)
        self.assertEqual(sum(b.dtype == torch.int8 for b in converted.buffers()), 1)

    def test_no_eligible_or_nonconstant_weight(self):
        class DynamicWeight(nn.Module):
            def forward(self, x, w):
                return nn.functional.linear(x, w)

        x = torch.randn(2, 4)
        with self.assertRaisesRegex(ValueError, "No eligible"):
            prepare_pt2e(_capture(nn.ReLU(), x), XSlimQuantizer())
        with self.assertRaisesRegex(ValueError, "constant weight"):
            prepare_pt2e(_capture(DynamicWeight(), x, torch.randn(4, 4)), XSlimQuantizer())
