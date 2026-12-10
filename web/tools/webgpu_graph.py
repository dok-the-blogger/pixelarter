"""Adapt and validate exported Pixelarter ONNX graphs for WebGPU execution."""

from pathlib import Path

import onnx
from onnx import helper

MAX_CONCAT_INPUTS = 4
FORBIDDEN_WEBGPU_OPS = frozenset(
    {
        "Einsum",
        "ScatterElements",
        "ScatterND",
        "BitwiseOr",
        "Softplus",
    }
)


def max_concat_inputs(path: Path) -> int:
    """Return the maximum input arity among standard Concat nodes in an ONNX model."""
    model = onnx.load(path)
    arities = [
        len(node.input)
        for node in model.graph.node
        if node.op_type == "Concat" and node.domain in ("", "ai.onnx")
    ]
    return max(arities, default=0)


def find_forbidden_ops(path: Path) -> list[str]:
    """Return sorted unique ONNX op types known to break or fall back on WebGPU EP."""
    model = onnx.load(path)
    found = {
        node.op_type
        for node in model.graph.node
        if node.domain in ("", "ai.onnx") and node.op_type in FORBIDDEN_WEBGPU_OPS
    }
    return sorted(found)


def validate_webgpu_graph(path: Path) -> dict[str, object]:
    """Validate Concat arity and absence of WebGPU-unsafe ONNX operators."""
    observed_max_concat = max_concat_inputs(path)
    if observed_max_concat > MAX_CONCAT_INPUTS:
        raise ValueError(
            f"ONNX Concat arity {observed_max_concat} exceeds WebGPU limit {MAX_CONCAT_INPUTS}"
        )
    forbidden = find_forbidden_ops(path)
    if forbidden:
        raise ValueError(f"ONNX graph contains WebGPU-unsafe operators: {', '.join(forbidden)}")
    return {
        "max_concat_inputs": observed_max_concat,
        "forbidden_ops": forbidden,
    }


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
