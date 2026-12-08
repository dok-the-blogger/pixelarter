"""Adapt the exported Pixelarter ONNX graph to WebGPU storage-buffer limits."""

from pathlib import Path

import onnx
from onnx import helper

MAX_CONCAT_INPUTS = 4


def max_concat_inputs(path: Path) -> int:
    """Return the maximum input arity among standard Concat nodes in an ONNX model."""
    model = onnx.load(path)
    arities = [
        len(node.input)
        for node in model.graph.node
        if node.op_type == "Concat" and node.domain in ("", "ai.onnx")
    ]
    return max(arities, default=0)


def bound_concat_inputs(path: Path) -> bool:
    """Replace wide concatenations with ordered, bit-exact trees in the export.

    Returns True if the graph was rewritten, False if it was already WebGPU-safe.
    """
    model = onnx.load(path)
    graph = model.graph
    used = {value.name for value in (*graph.input, *graph.output, *graph.initializer)}
    used.update(name for node in graph.node for name in (*node.output, node.name))
    nodes = []
    for node in graph.node:
        if (
            node.op_type != "Concat"
            or node.domain not in ("", "ai.onnx")
            or len(node.input) <= MAX_CONCAT_INPUTS
        ):
            nodes.append(node)
            continue
        axis = next(attr.i for attr in node.attribute if attr.name == "axis")
        inputs = list(node.input)
        serial = 0
        while len(inputs) > MAX_CONCAT_INPUTS:
            next_level = []
            for start in range(0, len(inputs), MAX_CONCAT_INPUTS):
                group = inputs[start : start + MAX_CONCAT_INPUTS]
                if len(group) == 1:
                    next_level.append(group[0])
                    continue
                while True:
                    name = f"{node.output[0]}/webgpu_concat_{serial}"
                    serial += 1
                    if name not in used:
                        break
                used.add(name)
                nodes.append(helper.make_node("Concat", group, [name], name=name, axis=axis))
                next_level.append(name)
            inputs = next_level
        del node.input[:]
        node.input.extend(inputs)
        nodes.append(node)

    if len(nodes) > len(graph.node):
        del graph.node[:]
        graph.node.extend(nodes)
        onnx.checker.check_model(model)
        onnx.save(model, path)
        return True
    return False
