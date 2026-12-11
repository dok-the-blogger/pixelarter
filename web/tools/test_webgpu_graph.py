import json
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from export_release import build_cascade_config, export_checkpoint
from onnx import TensorProto, helper
from webgpu_graph import (
    MAX_CONCAT_INPUTS,
    bound_concat_inputs,
    find_forbidden_ops,
    max_concat_inputs,
    validate_webgpu_graph,
)

from pixelarter.config import ModelConfig
from pixelarter.models import is_polish_param_name
from pixelarter.models.factory import build_model
from pixelarter.models.palette_refiner import (
    extract_candidate_palette,
    extract_global_canvas_palette,
    extract_stage82_candidate_palette,
)

PALETTE_EXTRACTOR_JS = Path(__file__).resolve().parents[1] / "space" / "palette-extractor.mjs"


def _strip_stage82_meta_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Build a Stage 8.1 (v1, K=48, 3-channel) state_dict by omitting Stage 8.2 meta_*_proj keys."""
    return {
        k: v.clone()
        for k, v in state_dict.items()
        if not k.startswith("pointer_head.meta_key_proj.")
        and not k.startswith("pointer_head.meta_logit_proj.")
    }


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


@pytest.mark.parametrize("op_type", ["Einsum", "ScatterElements", "ScatterND", "BitwiseOr", "Softplus"])
def test_forbidden_webgpu_ops_rejected(tmp_path: Path, op_type: str) -> None:
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node(op_type, ["x"], ["y"])
    graph = helper.make_graph([node], "bad_graph", [x_info], [y_info])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    path = tmp_path / f"bad_{op_type}.onnx"
    onnx.save(model, path)

    assert find_forbidden_ops(path) == [op_type]
    with pytest.raises(ValueError, match="WebGPU-unsafe"):
        validate_webgpu_graph(path)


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
    assert result["supports_polish"] is False
    assert result["webgpu_max_concat_inputs"] <= MAX_CONCAT_INPUTS
    assert result["webgpu_graph_rewritten"] is False
    assert result["forbidden_webgpu_ops"] == []
    assert result["synthetic_cpu_check_max_abs_error"] < 1e-4
    assert (out_dir / "model.onnx").is_file()
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "config.json").is_file()


def test_polished_gated_cnn_exports_optional_polish_input_for_webgpu(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = ModelConfig(name="polished_gated_cnn", base_channels=16, num_blocks=2)
    model = build_model(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if is_polish_param_name(name):
                p.normal_(0.0, 0.25)

    ckpt_path = tmp_path / "stage6_weights.pth"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
    out_dir = tmp_path / "export_stage6"
    result = export_checkpoint(
        ckpt_path,
        out_dir,
        model_name="polished_gated_cnn",
        base_channels=16,
        num_blocks=2,
        input_size=32,
        target_size=16,
        epochs_completed=40,
    )
    assert result["model"]["name"] == "polished_gated_cnn"
    assert result["supports_polish"] is True
    assert result["default_polish"] == pytest.approx(1.0)
    assert result["webgpu_max_concat_inputs"] == 0
    assert result["webgpu_graph_rewritten"] is False
    assert result["forbidden_webgpu_ops"] == []
    assert result["synthetic_cpu_check_max_abs_error"] < 1e-4

    session = ort.InferenceSession(str(out_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(3).random((1, 3, 32, 32), dtype=np.float32)
    (out_default,) = session.run(["output"], {"input": x})
    (out_s1,) = session.run(["output"], {"input": x, "polish": np.ones((1, 1, 1, 1), dtype=np.float32)})
    (out_s0,) = session.run(["output"], {"input": x, "polish": np.zeros((1, 1, 1, 1), dtype=np.float32)})
    np.testing.assert_allclose(out_default, out_s1, rtol=1e-5, atol=1e-6)
    assert not np.allclose(out_s0, out_s1, atol=1e-3)


def test_palette_refiner_cnn_stage82_and_stage81_export_webgpu_safe(tmp_path: Path) -> None:
    torch.manual_seed(17)
    cfg = ModelConfig(name="palette_refiner_cnn", base_channels=16, num_blocks=2)
    model = build_model(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.15)

    # 1. Stage 8.2 (v2, K=64, 5-channel [R, G, B, global_conf, local_conf])
    ckpt_v2 = tmp_path / "stage82_weights.pth"
    torch.save(model.state_dict(), ckpt_v2)
    out_v2 = tmp_path / "export_stage82"
    res_v2 = export_checkpoint(
        ckpt_v2,
        out_v2,
        model_name="palette_refiner_cnn",
        base_channels=16,
        num_blocks=2,
        input_size=64,
        target_size=16,
        epochs_completed=40,
    )
    assert res_v2["model"]["name"] == "palette_refiner_cnn"
    assert res_v2["requires_palette"] is True
    assert res_v2["palette_size"] == 64
    assert res_v2["palette_channels"] == 5
    assert res_v2["palette_mode"] == "global_exact_v2"
    assert res_v2["webgpu_max_concat_inputs"] <= MAX_CONCAT_INPUTS
    assert res_v2["forbidden_webgpu_ops"] == []
    assert res_v2["synthetic_cpu_check_max_abs_error"] <= 1e-5

    sess_v2 = ort.InferenceSession(str(out_v2 / "model.onnx"), providers=["CPUExecutionProvider"])
    canvas_f = _build_parity_canvases(24, 28)["gradient"]
    gp = extract_global_canvas_palette(canvas_f)
    tile = torch.from_numpy(_extract_reflect_tile(canvas_f, 0, 0, 64, 16)[None])
    with torch.no_grad():
        pal_v2 = extract_stage82_candidate_palette(tile, palette_size=64, global_palette=gp)
        pt_out = model(tile, polish_strength=1.0, palette=pal_v2)[:, :, 24:40, 24:40].clamp(0, 1).numpy()
    (ort_out,) = sess_v2.run(["output"], {"input": tile.numpy(), "palette": pal_v2.numpy()})
    np.testing.assert_allclose(ort_out, pt_out, rtol=1e-5, atol=1e-5)

    # 2. Legacy Stage 8.1 (v1, K=48, 3-channel [R, G, B])
    ckpt_v1 = tmp_path / "stage81_weights.pth"
    torch.save(_strip_stage82_meta_keys(model.state_dict()), ckpt_v1)
    out_v1 = tmp_path / "export_stage81"
    res_v1 = export_checkpoint(
        ckpt_v1,
        out_v1,
        model_name="palette_refiner_cnn",
        base_channels=16,
        num_blocks=2,
        input_size=64,
        target_size=16,
        epochs_completed=40,
    )
    assert res_v1["palette_size"] == 48
    assert res_v1["palette_channels"] == 3
    assert res_v1["palette_mode"] == "local_bucket_v1"
    assert res_v1["palette_fine_buckets"] is True
    assert res_v1["webgpu_max_concat_inputs"] <= MAX_CONCAT_INPUTS
    assert res_v1["forbidden_webgpu_ops"] == []
    assert res_v1["synthetic_cpu_check_max_abs_error"] <= 1e-5

    cascade_cfg = build_cascade_config(
        {
            "model": {"name": "polished_gated_cnn", "base_channels": 16, "num_blocks": 2},
            "input_size": 64,
            "target_size": 16,
            "epochs_completed": 32,
            "supports_polish": True,
            "default_polish": 1.0,
            "onnx_sha256": "a" * 64,
            "webgpu_max_concat_inputs": 0,
            "synthetic_cpu_check_max_abs_error": 1e-7,
        },
        res_v2,
        cascade_id="stage7-plus-stage82-pass2",
        display_name="Stage 7 → Stage 8.2 Two-Pass Cascade",
        pass2_label="stage82-pass2-refiner64x8",
    )
    assert cascade_cfg["pipeline"] == "two_pass_cascade"
    assert len(cascade_cfg["passes"]) == 2
    assert cascade_cfg["passes"][1]["requires_palette"] is True
    assert cascade_cfg["passes"][1]["palette_size"] == 64
    assert cascade_cfg["passes"][1]["palette_channels"] == 5
    assert cascade_cfg["passes"][1]["palette_mode"] == "global_exact_v2"


def _run_js_palette_batch(patches: list[np.ndarray], tmp_path: Path) -> list[np.ndarray]:
    payload = [p.astype(np.float32).ravel().tolist() for p in patches]
    in_json = tmp_path / "patches.json"
    in_json.write_text(json.dumps(payload), encoding="utf-8")
    runner = tmp_path / "run_palettes.mjs"
    runner.write_text(
        f"import fs from 'node:fs';\n"
        f"import {{ createPaletteExtractor }} from {json.dumps(PALETTE_EXTRACTOR_JS.as_uri())};\n"
        f"const patches = JSON.parse(fs.readFileSync(process.argv[2], 'utf-8'));\n"
        f"const ext = createPaletteExtractor(64 * 64);\n"
        f"const out = patches.map(arr => Array.from(ext.extract(Float32Array.from(arr), 64, 64, 48, true)));\n"
        f"process.stdout.write(JSON.stringify(out));\n",
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(runner), str(in_json)], capture_output=True, text=True, check=True)
    raw = json.loads(proc.stdout)
    return [np.array(item, dtype=np.float32).reshape(1, 48, 3) for item in raw]


def _reflect_idx(i: int, n: int) -> int:
    if n == 1:
        return 0
    p = 2 * (n - 1)
    i = ((i % p) + p) % p
    return i if i < n else p - i


def _extract_reflect_tile(canvas: np.ndarray, x: int, y: int, n: int, t: int) -> np.ndarray:
    _, h, w = canvas.shape
    before = (n - t) // 2
    ys = [_reflect_idx(y + j - before, h) for j in range(n)]
    xs = [_reflect_idx(x + i - before, w) for i in range(n)]
    return canvas[:, ys, :][:, :, xs].astype(np.float32)


def _build_parity_canvases(h: int, w: int) -> dict[str, np.ndarray]:
    grad = np.zeros((3, h, w), dtype=np.float32)
    for y in range(h):
        for x in range(w):
            v = ((x // 2) * 3 + (y // 3) * 2) % 256
            grad[:, y, x] = [v / 255.0, ((v + 17) % 256) / 255.0, ((v + 41) % 256) / 255.0]

    flat = np.zeros((3, h, w), dtype=np.float32)
    colors = [(0.1, 0.2, 0.3), (0.8, 0.2, 0.1), (0.2, 0.7, 0.4), (0.9, 0.85, 0.2), (0.5, 0.5, 0.5)]
    for y in range(h):
        for x in range(w):
            flat[:, y, x] = colors[(y // 8 + x // 10) % len(colors)]
    flat[:, 12, 14] = [1.0, 0.0, 1.0]

    solid = np.full((3, h, w), 0.37, dtype=np.float32)
    noisy = np.random.default_rng(99).random((3, h, w), dtype=np.float32)
    return {"gradient": grad, "flat_lt24": flat, "solid": solid, "noisy": noisy}


def _run_stage1_pair(
    canvas: np.ndarray, pass1: torch.nn.Module, sess1: ort.InferenceSession, n: int, t: int
) -> tuple[np.ndarray, np.ndarray]:
    _, h, w = canvas.shape
    pt_p1 = np.zeros_like(canvas)
    onnx_p1 = np.zeros_like(canvas)
    for y in range(0, h, t):
        for x in range(0, w, t):
            tile = _extract_reflect_tile(canvas, x, y, n, t)
            bh, bw = min(t, h - y), min(t, w - x)
            with torch.no_grad():
                pt_tile = (
                    pass1(torch.from_numpy(tile[None]), polish_strength=1.0)[:, :, 24:40, 24:40]
                    .clamp(0, 1)
                    .numpy()[0]
                )
            onnx_tile = sess1.run(["output"], {"input": tile[None]})[0][0]
            pt_p1[:, y : y + bh, x : x + bw] = pt_tile[:, :bh, :bw]
            onnx_p1[:, y : y + bh, x : x + bw] = onnx_tile[:, :bh, :bw]
    return pt_p1, onnx_p1


def _run_stage2_pair(
    pt_p1: np.ndarray,
    onnx_p1: np.ndarray,
    pass2: torch.nn.Module,
    sess2: ort.InferenceSession,
    tmp_path: Path,
    n: int,
    t: int,
) -> tuple[np.ndarray, np.ndarray]:
    _, h, w = pt_p1.shape
    coords = [(x, y) for y in range(0, h, t) for x in range(0, w, t)]
    onnx_tiles = [_extract_reflect_tile(onnx_p1, x, y, n, t) for x, y in coords]
    js_palettes = _run_js_palette_batch(onnx_tiles, tmp_path)

    pt_final = np.zeros_like(pt_p1)
    onnx_final = np.zeros_like(onnx_p1)
    polish_one = np.ones((1, 1, 1, 1), dtype=np.float32)
    for (x, y), tile_onnx, js_pal in zip(coords, onnx_tiles, js_palettes, strict=True):
        tile_pt = _extract_reflect_tile(pt_p1, x, y, n, t)
        bh, bw = min(t, h - y), min(t, w - x)
        with torch.no_grad():
            pt_pal = extract_candidate_palette(torch.from_numpy(tile_pt[None]), palette_size=48, fine_buckets=True)
            pt_tile = (
                pass2(torch.from_numpy(tile_pt[None]), polish_strength=1.0, palette=pt_pal)[:, :, 24:40, 24:40]
                .clamp(0, 1)
                .numpy()[0]
            )
        onnx_tile = sess2.run(["output"], {"input": tile_onnx[None], "palette": js_pal, "polish": polish_one})[0][0]
        pt_final[:, y : y + bh, x : x + bw] = pt_tile[:, :bh, :bw]
        onnx_final[:, y : y + bh, x : x + bw] = onnx_tile[:, :bh, :bw]
    return pt_final, onnx_final


def test_two_pass_cascade_pytorch_vs_js_onnx_end_to_end_parity(tmp_path: Path) -> None:
    """Golden Stage 8.1 parity test: full-canvas 2-pass PyTorch cascade vs JS extractCandidatePalette + ONNX."""
    torch.manual_seed(2026)
    pass1 = build_model(ModelConfig(name="polished_gated_cnn", base_channels=16, num_blocks=2)).eval()
    pass2 = build_model(ModelConfig(name="palette_refiner_cnn", base_channels=16, num_blocks=2)).eval()
    with torch.no_grad():
        for name, p in pass1.named_parameters():
            if is_polish_param_name(name):
                p.normal_(0.0, 0.2)
        for p in pass2.parameters():
            p.normal_(0.0, 0.15)

    v1_state = _strip_stage82_meta_keys(pass2.state_dict())
    pass2.load_state_dict(v1_state, strict=True)

    p1_ckpt, p2_ckpt = tmp_path / "p1.pth", tmp_path / "p2.pth"
    torch.save(pass1.state_dict(), p1_ckpt)
    torch.save(v1_state, p2_ckpt)

    p1_dir, p2_dir = tmp_path / "export_p1", tmp_path / "export_p2"
    export_checkpoint(
        p1_ckpt, p1_dir, model_name="polished_gated_cnn", base_channels=16, num_blocks=2, input_size=64, target_size=16
    )
    export_checkpoint(
        p2_ckpt, p2_dir, model_name="palette_refiner_cnn", base_channels=16, num_blocks=2, input_size=64, target_size=16
    )

    sess1 = ort.InferenceSession(str(p1_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    sess2 = ort.InferenceSession(str(p2_dir / "model.onnx"), providers=["CPUExecutionProvider"])

    for case_name, canvas in _build_parity_canvases(24, 28).items():
        pt_p1, onnx_p1 = _run_stage1_pair(canvas, pass1, sess1, 64, 16)
        pt_final, onnx_final = _run_stage2_pair(pt_p1, onnx_p1, pass2, sess2, tmp_path, 64, 16)
        max_err = float(np.max(np.abs(pt_final - onnx_final)))
        assert max_err <= 1e-5, f"Two-pass cascade parity failed on {case_name}: max_abs_error={max_err:.3e}"
