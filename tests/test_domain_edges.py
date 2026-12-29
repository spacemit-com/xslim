"""Cases in which apparently consecutive activation boundaries must stay distinct."""
import unittest

import numpy as np
from onnx import helper as h, numpy_helper as nh, TensorProto as T

from xslim.policy import read_config
from xslim.domain_propagation import propagate


class DomainEdges(unittest.TestCase):
    def setUp(self):
        self.params = {"sx": np.float32(.25), "sy": np.float32(6 / 255), "z": np.int8(-128),
                       "lo": np.float32(0), "hi": np.float32(6)}
        self.ops = [
            ("Conv", ["x", "weight"], "raw", "producer"),
            ("QuantizeLinear", ["raw", "sx", "z"], "a", "q1"),
            ("DequantizeLinear", ["a", "sx", "z"], "b", "dq1"),
            ("Clip", ["b", "lo", "hi"], "c", "clip"),
            ("QuantizeLinear", ["c", "sy", "z"], "d", "q2"),
            ("DequantizeLinear", ["d", "sy", "z"], "y", "dq2"),
        ]
        self.groups = {name: ("s", "int8") for name in ("producer", "clip", "join")}

    def run_pass(self, **kwargs):
        labels = {**self.params, **kwargs}
        graph = h.make_graph([h.make_node(op, inputs, [output], name=name) for op, inputs, output, name in self.ops],
                             "edges", [], [h.make_tensor_value_info("y", T.FLOAT, [1])],
                             [nh.from_array(np.asarray(value), name) for name, value in labels.items()])
        actions = propagate(graph, self.groups, set(self.groups))
        return actions, graph.node

    def test_clip_saturation_needs_compatible_scalar_bounds_and_grid(self):
        for inputs in ({"hi": np.float32(7)}, {"lo": np.float32(-1)}, {"z": np.int8(0)},
                       {"sy": np.float32(6.5/255)}, {"sy": np.array([6/255], np.float32)}):
            with self.subTest(inputs=inputs):
                self.assertFalse(self.run_pass(**inputs)[0])
        actions, nodes = self.run_pass()
        self.assertEqual([n.op_type for n in nodes], ["Conv", "QuantizeLinear", "DequantizeLinear"])
        self.assertEqual(actions[0]["kind"], "relu6")
        self.assertFalse(self.run_pass(z=np.uint8(0))[0])

    def test_bypass_only_the_private_add_input_and_preserve_fanout(self):
        self.ops[3:] = [
            ("Identity", ["b"], "side", "side"),
            ("QuantizeLinear", ["b", "sy", "z"], "c", "q2"),
            ("DequantizeLinear", ["c", "sy", "z"], "d", "dq2"),
            ("Add", ["other", "d"], "y", "join"),
        ]
        actions, nodes = self.run_pass()
        self.assertEqual(actions[0]["kind"], "residual")
        self.assertEqual(list(nodes[-1].input), ["other", "b"])
        self.assertEqual(nodes[-2].input[0], "b")
        self.groups["join"] = ("second", "int8")
        self.assertFalse(self.run_pass()[0])
        self.groups["join"] = ("s", "int8")
        self.ops.append(("Identity", ["d"], "extra", "extra"))
        self.assertFalse(self.run_pass()[0])

    def test_flag_is_boolean_and_extended_static_v3_only(self):
        cfg = {"schema_version": 3, "precision_policy": {"preset": "static_int8"},
               "quantization_parameters": {"propagate_domains": True}}
        self.assertTrue(read_config(cfg)["quantization_parameters"]["propagate_domains"])
        for other in (dict(cfg, model_parameters={"operator_set": "v2"}),
                      dict(cfg, precision_policy={"preset": "dynamic_int8"}),
                      dict(cfg, quantization_parameters={"propagate_domains": 1}),
                      dict(cfg, schema_version=2, precision_policy={"default": "int8", "int8_mode": "static"})):
            with self.assertRaises(ValueError):
                read_config(other)

    def test_layout_domain_reaches_add_without_bypassing_a_locked_layout(self):
        self.ops[2:] = [
            ("Flatten", ["a"], "flat", "layout"),
            ("DequantizeLinear", ["flat", "sx", "z"], "b", "decode"),
            ("QuantizeLinear", ["b", "sy", "z"], "c", "q2"),
            ("DequantizeLinear", ["c", "sy", "z"], "d", "dq2"),
            ("Add", ["d", "other"], "y", "join"),
        ]
        self.assertFalse(self.run_pass()[0])
        self.groups["layout"] = self.groups["join"]
        actions, nodes = self.run_pass()
        self.assertEqual(actions[0]["inherited_from"], "b")
        self.assertEqual(nodes[-1].input[0], "b")
        self.assertIn("layout", {n.name for n in nodes})
