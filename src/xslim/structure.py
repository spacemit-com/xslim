from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import onnx

PATTERN_DEPTHWISE_CONV = "depthwise_conv"
PATTERN_SQUEEZE_EXCITATION = "squeeze_excitation"

_STD_DOMAINS = frozenset(("", "ai.onnx"))


@dataclass
class _GraphIndex:
    nodes: Sequence[onnx.NodeProto]
    producer: dict[str, int]
    consumers: dict[str, list[int]]
    constant_dims: dict[str, tuple[int, ...]]
    identities: dict[str, str]

    def has_exact_consumers(self, tensor_name: str, expected: tuple[int, ...]) -> bool:
        actual = self.consumers.get(tensor_name, ())
        return len(actual) == len(expected) and set(actual) == set(expected)


def _build_graph_index(graph: onnx.GraphProto) -> _GraphIndex:
    # ONNX nodes are topologically ordered. Propagate only shape-preserving
    # aliases. An initializer listed as a graph input may be overridden.
    overridable = {v.name for v in graph.input}
    constant_dims = {w.name: tuple(w.dims) for w in graph.initializer if w.name not in overridable}
    producer, identities = {}, {}
    consumers = defaultdict(list)
    for idx, node in enumerate(graph.node):
        for name in node.input:
            if name:
                consumers[name].append(idx)
        for name in node.output:
            if name:
                producer[name] = idx
        if node.domain not in _STD_DOMAINS or not node.output:
            continue
        output = node.output[0]
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    constant_dims[output] = tuple(attr.t.dims)
        if node.op_type in ("Cast", "Identity") and node.input:
            source = node.input[0]
            if source in constant_dims:
                constant_dims[output] = constant_dims[source]
            if node.op_type == "Identity":
                identities[output] = identities.get(source, source)
    return _GraphIndex(graph.node, producer, consumers, constant_dims, identities)


def _get_int_attr(node: onnx.NodeProto, name: str, default: int) -> int:
    for attr in node.attribute:
        if attr.name == name and attr.type == onnx.AttributeProto.INT:
            return int(attr.i)
    return default


def _get_ints_attr(node: onnx.NodeProto, name: str) -> tuple[int, ...] | None:
    for attr in node.attribute:
        if attr.name == name and attr.type == onnx.AttributeProto.INTS:
            return tuple(int(v) for v in attr.ints)
    return None


def _is_depthwise_conv(node: onnx.NodeProto, index: _GraphIndex) -> bool:
    """Match 2D depthwise Conv: constant 4D weight, group > 1, C_in/group == 1, C_out % group == 0."""
    if node.op_type != "Conv" or node.domain not in _STD_DOMAINS:
        return False
    if len(node.input) < 2 or not node.input[0] or not node.input[1]:
        return False
    group = _get_int_attr(node, "group", 1)
    if group <= 1:
        return False
    w_dims = index.constant_dims.get(node.input[1])
    if w_dims is None or len(w_dims) != 4:
        return False
    c_out, c_in_per_group, kh, kw = w_dims
    return c_in_per_group == 1 and c_out > 0 and c_out % group == 0 and kh > 0 and kw > 0


def _get_1x1_conv_channels(node: onnx.NodeProto, index: _GraphIndex) -> tuple[int, int] | None:
    """Return (c_in, c_out) if node is a non-grouped 1x1 Conv with constant 4D weight."""
    if node.op_type != "Conv" or node.domain not in _STD_DOMAINS:
        return None
    if len(node.input) < 2 or not node.input[0] or not node.input[1]:
        return None
    if _get_int_attr(node, "group", 1) != 1:
        return None
    w_dims = index.constant_dims.get(node.input[1])
    if w_dims is None or len(w_dims) != 4:
        return None
    c_out, c_in, kh, kw = w_dims
    if c_out <= 0 or c_in <= 0 or kh != 1 or kw != 1:
        return None

    kernel_shape = _get_ints_attr(node, "kernel_shape")
    if kernel_shape is not None and kernel_shape != (1, 1):
        return None
    strides = _get_ints_attr(node, "strides")
    if strides is not None and any(s != 1 for s in strides):
        return None
    pads = _get_ints_attr(node, "pads")
    if pads is not None and any(p != 0 for p in pads):
        return None
    dilations = _get_ints_attr(node, "dilations")
    if dilations is not None and any(d != 1 for d in dilations):
        return None
    return c_in, c_out


def _match_se_activation(act_out: str, expand_idx: int, index: _GraphIndex) -> tuple[int, str] | None:
    """Match Relu, SiLU, or standard ONNX decomposed SiLU (h * Sigmoid(h))."""
    if not index.has_exact_consumers(act_out, (expand_idx,)):
        return None
    act_idx = index.producer.get(act_out)
    if act_idx is None:
        return None
    act_node = index.nodes[act_idx]

    if act_node.op_type in ("Relu", "SiLU") and act_node.domain in _STD_DOMAINS:
        if len(act_node.input) < 1 or not act_node.input[0]:
            return None
        reduce_out = act_node.input[0]
        if not index.has_exact_consumers(reduce_out, (act_idx,)):
            return None
        return act_idx, reduce_out

    if act_node.op_type == "Mul" and act_node.domain in _STD_DOMAINS and len(act_node.input) == 2:
        in0, in1 = act_node.input[0], act_node.input[1]
        if not in0 or not in1 or in0 == in1:
            return None
        for reduce_out, sig_out in ((in0, in1), (in1, in0)):
            if not index.has_exact_consumers(sig_out, (act_idx,)):
                continue
            sig_idx = index.producer.get(sig_out)
            if sig_idx is None:
                continue
            sig_node = index.nodes[sig_idx]
            if (
                sig_node.op_type == "Sigmoid"
                and sig_node.domain in _STD_DOMAINS
                and len(sig_node.input) >= 1
                and sig_node.input[0] == reduce_out
                and index.has_exact_consumers(reduce_out, (sig_idx, act_idx))
            ):
                return act_idx, reduce_out

    return None


def _match_squeeze_excitation(scale_idx: int, index: _GraphIndex) -> dict[str, int] | None:
    """Match GAP -> 1x1 Conv -> (Relu | SiLU) -> 1x1 Conv -> Sigmoid -> Mul gating the same feature."""
    scale_node = index.nodes[scale_idx]
    if scale_node.op_type != "Mul" or scale_node.domain not in _STD_DOMAINS or len(scale_node.input) != 2:
        return None
    in0, in1 = scale_node.input[0], scale_node.input[1]
    if not in0 or not in1 or in0 == in1:
        return None

    for feat_tensor, gate_tensor in ((in0, in1), (in1, in0)):
        if not index.has_exact_consumers(gate_tensor, (scale_idx,)):
            continue
        gate_idx = index.producer.get(gate_tensor)
        if gate_idx is None:
            continue
        gate_node = index.nodes[gate_idx]
        if (
            gate_node.op_type != "Sigmoid"
            or gate_node.domain not in _STD_DOMAINS
            or len(gate_node.input) < 1
            or not gate_node.input[0]
        ):
            continue

        expand_out = gate_node.input[0]
        if not index.has_exact_consumers(expand_out, (gate_idx,)):
            continue
        expand_idx = index.producer.get(expand_out)
        if expand_idx is None:
            continue
        expand_node = index.nodes[expand_idx]
        expand_channels = _get_1x1_conv_channels(expand_node, index)
        if expand_channels is None:
            continue

        act_match = _match_se_activation(expand_node.input[0], expand_idx, index)
        if act_match is None:
            continue
        act_idx, reduce_out = act_match

        reduce_idx = index.producer.get(reduce_out)
        if reduce_idx is None:
            continue
        reduce_node = index.nodes[reduce_idx]
        reduce_channels = _get_1x1_conv_channels(reduce_node, index)
        if reduce_channels is None:
            continue

        r_in, r_out = reduce_channels
        e_in, e_out = expand_channels
        if r_out != e_in or r_in != e_out:
            continue

        pool_out = reduce_node.input[0]
        if not index.has_exact_consumers(pool_out, (reduce_idx,)):
            continue
        pool_idx = index.producer.get(pool_out)
        if pool_idx is None:
            continue
        pool_node = index.nodes[pool_idx]
        if (
            pool_node.op_type != "GlobalAveragePool"
            or pool_node.domain not in _STD_DOMAINS
            or len(pool_node.input) < 1
            or not pool_node.input[0]
        ):
            continue

        source = pool_node.input[0]
        if index.identities.get(source, source) != index.identities.get(feat_tensor, feat_tensor):
            continue

        roles = {
            "pool": pool_idx,
            "reduce": reduce_idx,
            "activation": act_idx,
            "expand": expand_idx,
            "gate": gate_idx,
            "scale": scale_idx,
        }
        if len(set(roles.values())) != len(roles):
            continue
        return roles

    return None


def inspect_structure(model: onnx.ModelProto) -> dict[str, Any]:
    """Inspect structural patterns in an ONNX model without mutating it.

    Returns a JSON-serializable dict:
    ``{"patterns": {pattern_name: count}, "matches": [{"pattern": str, "roles": {role: node_idx}}]}``.
    """
    if not isinstance(model, onnx.ModelProto):
        raise TypeError(f"Expected onnx.ModelProto, got {type(model).__name__}")

    index = _build_graph_index(model.graph)
    patterns: dict[str, int] = {
        PATTERN_DEPTHWISE_CONV: 0,
        PATTERN_SQUEEZE_EXCITATION: 0,
    }
    matches: list[dict[str, Any]] = []

    for node_idx, node in enumerate(index.nodes):
        if _is_depthwise_conv(node, index):
            patterns[PATTERN_DEPTHWISE_CONV] += 1
            matches.append({"pattern": PATTERN_DEPTHWISE_CONV, "roles": {"conv": node_idx}})
            continue

        se_roles = _match_squeeze_excitation(node_idx, index)
        if se_roles is not None:
            patterns[PATTERN_SQUEEZE_EXCITATION] += 1
            matches.append({"pattern": PATTERN_SQUEEZE_EXCITATION, "roles": se_roles})

    return {"patterns": patterns, "matches": matches}
