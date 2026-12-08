from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from export_release import export_checkpoint
from onnx import TensorProto, helper
from webgpu_graph import MAX_CONCAT_INPUTS, bound_concat_inputs, max_concat_inputs

from pixelarter.config import ModelConfig
from pixelarter.models.factory import build_model


@pytest.mark.parametrize("count", [4, 16, 17])
def test_concat_preserves_order_and_output(tmp_path: Path, count: int) -> None:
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

    rewritten = bound_concat_inputs(path)
    assert rewritten is (count > MAX_CONCAT_INPUTS)
    assert max_concat_inputs(path) <= MAX_CONCAT_INPUTS
    rewritten_model = onnx.load(path)
    assert all(len(node.input) <= MAX_CONCAT_INPUTS for node in rewritten_model.graph.node)
    feeds = {name: np.array([[i, -i]], dtype=np.float32) for i, name in enumerate(names)}
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (actual,) = session.run(["joined"], feeds)
    np.testing.assert_array_equal(actual, np.concatenate(list(feeds.values()), axis=-1))

    previous = path.read_bytes()
    assert bound_concat_inputs(path) is False
    assert path.read_bytes() == previous


@pytest.mark.parametrize("flat_state", [False, True])
def test_gated_residual_cnn_exports_natively_for_webgpu(tmp_path: Path, flat_state: bool) -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(name="gated_residual_cnn", base_channels=16, num_blocks=2)
    model = build_model(cfg).eval()
    ckpt_path = tmp_path / ("weights.pth" if flat_state else "latest_model.pth")
    if flat_state:
        torch.save(model.state_dict(), ckpt_path)
    else:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": {
                    "model": {
                        "name": "gated_residual_cnn",
                        "in_channels": 3,
                        "out_channels": 3,
                        "base_channels": 16,
                        "num_blocks": 2,
                        "head_type": "rgb",
                    },
                    "dataset": {"input_size": 32, "target_size": 16},
                },
                "epoch": 99,
            },
            ckpt_path,
        )

    out_dir = tmp_path / "export"
    result = export_checkpoint(
        ckpt_path,
        out_dir,
        model_name="gated_residual_cnn" if flat_state else None,
        base_channels=16,
        num_blocks=2,
        input_size=32,
        target_size=16,
        epochs_completed=100 if flat_state else None,
    )
    assert result["model"]["name"] == "gated_residual_cnn"
    assert result["epochs_completed"] == 100
    assert result["webgpu_max_concat_inputs"] <= MAX_CONCAT_INPUTS
    assert result["webgpu_graph_rewritten"] is False
    assert result["synthetic_cpu_check_max_abs_error"] < 1e-4
    assert (out_dir / "model.onnx").is_file()
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "config.json").is_file()
