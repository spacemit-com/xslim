"""Conservative standard-ONNX simplifications with source-node provenance."""
import onnx

from .mixed import _normalized
from .precision import read_model
from .precision_v3 import source_opset


def simplify(source, opset, domain_policy, report):
    if domain_policy not in ("standard", "preserve"):
        raise ValueError("Expected standard or preserve domain policy")
    src = read_model(source)
    version = source_opset(src, preserve=domain_policy == "preserve")
    if any(a.type in (a.GRAPH, a.GRAPHS) for n in src.graph.node for a in n.attribute):
        raise ValueError("UNSUPPORTED_REGION: simplification cannot rename implicit captures")
    model = _normalized(src, {"schema_version": 3, "modes": {}}, version if opset is None else opset)
    graph = model.graph
    protected = {v.name for v in (*graph.input, *graph.output)}
    protected.update(a.tensor_name for a in graph.quantization_annotation)
    protected.update(p.value for a in graph.quantization_annotation for p in a.quant_parameter_tensor_names)
    aliases, kept, mapping = {}, [], []
    for i, node in enumerate(graph.node):
        for j, x in enumerate(node.input):
            if x in aliases:
                node.input[j] = aliases[x]
        entry = {"index": i, "source": src.graph.node[i].name, "node": node.name}
        mapping.append(entry)
        if (node.domain not in ("", "ai.onnx") or len(node.output) != 1 or node.output[0] in protected or
                node.metadata_props or node.doc_string):
            kept.append(node)
            continue
        y = node.output[0]
        if node.op_type == "Identity" and len(node.input) == 1:
            aliases[y] = node.input[0]
            entry.update(node=None, alias=aliases[y])
        elif (model.ir_version >= 4 and node.op_type == "Constant" and len(node.attribute) == 1
              and node.attribute[0].name == "value" and node.attribute[0].type == onnx.AttributeProto.TENSOR):
            value = graph.initializer.add()
            value.CopyFrom(node.attribute[0].t)
            value.name = y
            entry.update(node=None, initializer=y)
        else:
            kept.append(node)
    del graph.node[:]
    graph.node.extend(kept)
    for i in reversed(range(len(graph.value_info))):
        if graph.value_info[i].name in aliases:
            del graph.value_info[i]
    if src.graph.input != graph.input or src.graph.output != graph.output:
        raise ValueError("Optimization changed public I/O")
    report.update(node_mapping=mapping, domain_policy=domain_policy, removed_nodes=len(mapping) - len(kept))
    return model
