from __future__ import annotations

import json
import unittest

import onnx
from onnx import TensorProto, helper

from xslim.structure import (
    PATTERN_DEPTHWISE_CONV,
    PATTERN_SQUEEZE_EXCITATION,
    inspect_structure,
)


def _make_float_tensor(name: str, dims: list[int], fill: float = 0.1) -> onnx.TensorProto:
    size = 1
    for dim in dims:
        size *= dim
    return helper.make_tensor(name, TensorProto.FLOAT, dims, [fill] * size)


def _make_model(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: list[onnx.TensorProto] | None = None,
    opset: int = 13,
) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes,
        "test_structure_graph",
        inputs,
        outputs,
        initializer=initializers or [],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def _build_se_block(
    prefix: str,
    pool_input: str,
    scale_input: str,
    output_name: str,
    *,
    channels: int = 4,
    hidden: int = 2,
    expand_out_channels: int | None = None,
    pool_op: str = "GlobalAveragePool",
    act_kind: str = "relu",
    reduce_kernel: tuple[int, int] = (1, 1),
    expand_kernel: tuple[int, int] = (1, 1),
    include_sigmoid: bool = True,
    reverse_mul_inputs: bool = False,
    node_name: str = "",
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    e_out = channels if expand_out_channels is None else expand_out_channels
    w1_name = f"{prefix}_w1"
    w2_name = f"{prefix}_w2"
    inits = [
        _make_float_tensor(w1_name, [hidden, channels, reduce_kernel[0], reduce_kernel[1]]),
        _make_float_tensor(w2_name, [e_out, hidden, expand_kernel[0], expand_kernel[1]]),
    ]

    p_out = f"{prefix}_pool"
    r_out = f"{prefix}_reduce"
    a_out = f"{prefix}_act"
    e_out_t = f"{prefix}_expand"
    g_out = f"{prefix}_gate"

    nodes: list[onnx.NodeProto] = [
        helper.make_node(pool_op, [pool_input], [p_out], name=node_name),
        helper.make_node("Conv", [p_out, w1_name], [r_out], name=node_name),
    ]

    if act_kind == "relu":
        nodes.append(helper.make_node("Relu", [r_out], [a_out], name=node_name))
    elif act_kind == "silu_op":
        nodes.append(helper.make_node("SiLU", [r_out], [a_out], name=node_name))
    elif act_kind == "silu_decomposed":
        s_inner = f"{prefix}_silu_sig"
        nodes.append(helper.make_node("Sigmoid", [r_out], [s_inner], name=node_name))
        nodes.append(helper.make_node("Mul", [r_out, s_inner], [a_out], name=node_name))
    elif act_kind == "tanh":
        nodes.append(helper.make_node("Tanh", [r_out], [a_out], name=node_name))
    elif act_kind == "none":
        a_out = r_out
    else:
        raise ValueError(f"Unsupported act_kind: {act_kind}")

    nodes.append(helper.make_node("Conv", [a_out, w2_name], [e_out_t], name=node_name))

    if include_sigmoid:
        nodes.append(helper.make_node("Sigmoid", [e_out_t], [g_out], name=node_name))
        mul_gate = g_out
    else:
        mul_gate = e_out_t

    mul_inputs = [mul_gate, scale_input] if reverse_mul_inputs else [scale_input, mul_gate]
    nodes.append(helper.make_node("Mul", mul_inputs, [output_name], name=node_name))
    return nodes, inits


class TestInspectStructure(unittest.TestCase):
    def test_depthwise_conv_matches_initializer_multiplier_and_constant_weight(self) -> None:
        w_dw1 = _make_float_tensor("w_dw1", [4, 1, 3, 3])
        w_dw2 = _make_float_tensor("w_dw2", [8, 1, 3, 3])
        w_const_val = _make_float_tensor("w_const_val", [8, 1, 5, 5])

        nodes = [
            helper.make_node("Conv", ["x", "w_dw1"], ["h1"], group=4),
            helper.make_node("Conv", ["h1", "w_dw2"], ["h2"], group=4),
            helper.make_node("Constant", [], ["w_const"], value=w_const_val),
            helper.make_node("Conv", ["h2", "w_const"], ["y"], group=8),
        ]
        model = _make_model(
            nodes,
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 2, 2])],
            initializers=[w_dw1, w_dw2],
        )

        result = inspect_structure(model)
        self.assertEqual(
            result["patterns"],
            {PATTERN_DEPTHWISE_CONV: 3, PATTERN_SQUEEZE_EXCITATION: 0},
        )
        self.assertEqual(
            result["matches"],
            [
                {"pattern": PATTERN_DEPTHWISE_CONV, "roles": {"conv": 0}},
                {"pattern": PATTERN_DEPTHWISE_CONV, "roles": {"conv": 1}},
                {"pattern": PATTERN_DEPTHWISE_CONV, "roles": {"conv": 3}},
            ],
        )

    def test_depthwise_conv_excludes_grouped_single_channel_pointwise_and_dynamic_weight(self) -> None:
        w_grouped = _make_float_tensor("w_grouped", [8, 2, 3, 3])
        w_single_in = _make_float_tensor("w_single_in", [8, 1, 3, 3])
        w_pw = _make_float_tensor("w_pw", [8, 8, 1, 1])

        nodes = [
            helper.make_node("Conv", ["x8", "w_grouped"], ["h1"], group=4),
            helper.make_node("Conv", ["x1", "w_single_in"], ["h2"], group=1),
            helper.make_node("Conv", ["h1", "w_pw"], ["h3"], group=1),
            helper.make_node("Conv", ["x4", "dyn_w"], ["y"], group=4),
        ]
        model = _make_model(
            nodes,
            [
                helper.make_tensor_value_info("x8", TensorProto.FLOAT, [1, 8, 8, 8]),
                helper.make_tensor_value_info("x1", TensorProto.FLOAT, [1, 1, 8, 8]),
                helper.make_tensor_value_info("x4", TensorProto.FLOAT, [1, 4, 8, 8]),
                helper.make_tensor_value_info("dyn_w", TensorProto.FLOAT, [4, 1, 3, 3]),
            ],
            [
                helper.make_tensor_value_info("h2", TensorProto.FLOAT, [1, 8, 6, 6]),
                helper.make_tensor_value_info("h3", TensorProto.FLOAT, [1, 8, 6, 6]),
                helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6]),
            ],
            initializers=[w_grouped, w_single_in, w_pw],
        )

        result = inspect_structure(model)
        self.assertEqual(result["patterns"][PATTERN_DEPTHWISE_CONV], 0)
        self.assertEqual(result["matches"], [])

    def test_squeeze_excitation_relu_and_commutative_mul_with_skip(self) -> None:
        se1_nodes, se1_inits = _build_se_block("se1", "x", "x", "h1", act_kind="relu", reverse_mul_inputs=False)
        se2_nodes, se2_inits = _build_se_block("se2", "h1", "h1", "h2", act_kind="relu", reverse_mul_inputs=True)
        skip_add = helper.make_node("Add", ["x", "h2"], ["y"])

        model = _make_model(
            se1_nodes + se2_nodes + [skip_add],
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
            initializers=se1_inits + se2_inits,
        )

        result = inspect_structure(model)
        self.assertEqual(
            result["patterns"],
            {PATTERN_DEPTHWISE_CONV: 0, PATTERN_SQUEEZE_EXCITATION: 2},
        )
        self.assertEqual(
            result["matches"],
            [
                {
                    "pattern": PATTERN_SQUEEZE_EXCITATION,
                    "roles": {
                        "pool": 0,
                        "reduce": 1,
                        "activation": 2,
                        "expand": 3,
                        "gate": 4,
                        "scale": 5,
                    },
                },
                {
                    "pattern": PATTERN_SQUEEZE_EXCITATION,
                    "roles": {
                        "pool": 6,
                        "reduce": 7,
                        "activation": 8,
                        "expand": 9,
                        "gate": 10,
                        "scale": 11,
                    },
                },
            ],
        )

    def test_squeeze_excitation_silu_op_and_decomposed_silu(self) -> None:
        se1_nodes, se1_inits = _build_se_block("se1", "x", "x", "h1", act_kind="silu_op")
        se2_nodes, se2_inits = _build_se_block("se2", "h1", "h1", "y", act_kind="silu_decomposed")

        model = _make_model(
            se1_nodes + se2_nodes,
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
            initializers=se1_inits + se2_inits,
        )

        result = inspect_structure(model)
        self.assertEqual(result["patterns"][PATTERN_SQUEEZE_EXCITATION], 2)
        self.assertEqual(
            result["matches"][0]["roles"],
            {"pool": 0, "reduce": 1, "activation": 2, "expand": 3, "gate": 4, "scale": 5},
        )
        self.assertEqual(
            result["matches"][1]["roles"],
            {"pool": 6, "reduce": 7, "activation": 9, "expand": 10, "gate": 11, "scale": 12},
        )

    def test_squeeze_excitation_excludes_mismatched_source(self) -> None:
        nodes, inits = _build_se_block("fake", pool_input="x1", scale_input="x2", output_name="y")
        model = _make_model(
            nodes,
            [
                helper.make_tensor_value_info("x1", TensorProto.FLOAT, [1, 4, 8, 8]),
                helper.make_tensor_value_info("x2", TensorProto.FLOAT, [1, 4, 8, 8]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
            initializers=inits,
        )

        result = inspect_structure(model)
        self.assertEqual(result["patterns"][PATTERN_SQUEEZE_EXCITATION], 0)
        self.assertEqual(result["matches"], [])

    def test_squeeze_excitation_excludes_fake_se_variants(self) -> None:
        cases = [
            ("non_1x1_reduce", {"reduce_kernel": (3, 3)}),
            ("non_1x1_expand", {"expand_kernel": (3, 3)}),
            ("wrong_activation", {"act_kind": "tanh"}),
            ("missing_activation", {"act_kind": "none"}),
            ("wrong_pooling", {"pool_op": "GlobalMaxPool"}),
            ("missing_sigmoid", {"include_sigmoid": False}),
            ("channel_mismatch", {"expand_out_channels": 8}),
        ]
        for label, kwargs in cases:
            with self.subTest(case=label):
                nodes, inits = _build_se_block(label, "x", "x", "y", **kwargs)
                model = _make_model(
                    nodes,
                    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
                    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
                    initializers=inits,
                )
                result = inspect_structure(model)
                self.assertEqual(result["patterns"][PATTERN_SQUEEZE_EXCITATION], 0)
                self.assertEqual(result["matches"], [])

        with self.subTest(case="internal_gate_branch_leak"):
            nodes, inits = _build_se_block("leak", "x", "x", "y")
            nodes.append(helper.make_node("Relu", ["leak_gate"], ["z"]))
            model = _make_model(
                nodes,
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
                [
                    helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8]),
                    helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 4, 1, 1]),
                ],
                initializers=inits,
            )
            result = inspect_structure(model)
            self.assertEqual(result["patterns"][PATTERN_SQUEEZE_EXCITATION], 0)
            self.assertEqual(result["matches"], [])

    def test_name_independence_combined_mbconv_json_and_non_mutating(self) -> None:
        def build_mbconv(node_name: str) -> onnx.ModelProto:
            w_dw = _make_float_tensor("w_dw", [4, 1, 3, 3])
            w_pw = _make_float_tensor("w_pw", [8, 4, 1, 1])
            se_nodes, se_inits = _build_se_block("se", "feat", "feat", "se_out", node_name=node_name)
            nodes = [
                helper.make_node("Conv", ["x", "w_dw"], ["dw_out"], group=4, name=node_name),
                helper.make_node("SiLU", ["dw_out"], ["feat"], name=node_name),
                *se_nodes,
                helper.make_node("Conv", ["se_out", "w_pw"], ["y"], group=1, name=node_name),
            ]
            return _make_model(
                nodes,
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 6, 6])],
                initializers=[w_dw, w_pw, *se_inits],
            )

        anon_model = build_mbconv(node_name="")
        dup_model = build_mbconv(node_name="duplicate_name")

        raw_before = anon_model.SerializeToString()
        res_anon = inspect_structure(anon_model)
        res_dup = inspect_structure(dup_model)

        self.assertEqual(anon_model.SerializeToString(), raw_before)
        self.assertEqual(res_anon, res_dup)
        self.assertEqual(
            res_anon["patterns"],
            {PATTERN_DEPTHWISE_CONV: 1, PATTERN_SQUEEZE_EXCITATION: 1},
        )
        self.assertEqual(
            res_anon["matches"],
            [
                {"pattern": PATTERN_DEPTHWISE_CONV, "roles": {"conv": 0}},
                {
                    "pattern": PATTERN_SQUEEZE_EXCITATION,
                    "roles": {
                        "pool": 2,
                        "reduce": 3,
                        "activation": 4,
                        "expand": 5,
                        "gate": 6,
                        "scale": 7,
                    },
                },
            ],
        )
        self.assertEqual(json.loads(json.dumps(res_anon)), res_anon)
        for match in res_anon["matches"]:
            for idx in match["roles"].values():
                self.assertIs(type(idx), int)

    def test_empty_graph_and_invalid_input_type(self) -> None:
        empty_model = _make_model(
            [],
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
        )
        self.assertEqual(
            inspect_structure(empty_model),
            {
                "patterns": {PATTERN_DEPTHWISE_CONV: 0, PATTERN_SQUEEZE_EXCITATION: 0},
                "matches": [],
            },
        )
        with self.assertRaises(TypeError):
            inspect_structure(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
