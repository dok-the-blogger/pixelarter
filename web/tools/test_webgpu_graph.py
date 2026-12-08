import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper
from webgpu_graph import MAX_CONCAT_INPUTS, bound_concat_inputs


@pytest.mark.parametrize("count", [4, 16, 17])
def test_concat_preserves_order_and_output(tmp_path, count):
    names = [f"input_{i}" for i in range(count)]
    # Use a name the rewriter might otherwise generate.
    names[0] = "joined/webgpu_concat_0"
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2]) for name in names]
    output = helper.make_tensor_value_info("joined", TensorProto.FLOAT, [1, 2 * count])
    concat = helper.make_node("Concat", names, ["joined"], axis=-1)
    graph = helper.make_graph([concat], "fusion", inputs, [output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    path = tmp_path / "model.onnx"
    onnx.save(model, path)

    bound_concat_inputs(path)
    rewritten = onnx.load(path)
    assert all(len(node.input) <= MAX_CONCAT_INPUTS for node in rewritten.graph.node)
    feeds = {name: np.array([[i, -i]], dtype=np.float32) for i, name in enumerate(names)}
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (actual,) = session.run(["joined"], feeds)
    np.testing.assert_array_equal(actual, np.concatenate(list(feeds.values()), axis=-1))

    previous = path.read_bytes()
    bound_concat_inputs(path)
    assert path.read_bytes() == previous
