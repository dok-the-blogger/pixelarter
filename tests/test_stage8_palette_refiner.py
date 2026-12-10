import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pixelarter.calib43_quasi.degradations import CASES, generate_quasi_inputs, isolated_1px_mask
from pixelarter.calib43_quasi.evaluator import scores
from pixelarter.config import DegradationConfig, ModelConfig, TrainingConfig, load_config
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.pass2_palette import apply_palette_drift_and_halo, apply_pass1_craft_and_dust
from pixelarter.models import PaletteRefinerCNN, build_model, extract_candidate_palette
from pixelarter.training.structural_loss import CraftFlatCoherentLoss, PaletteRefinerLoss


def _make_pixelart_canvas() -> np.ndarray:
    arr = np.full((32, 32, 3), [30, 50, 90], dtype=np.uint8)
    arr[4:28, 4:28] = [200, 180, 120]
    arr[8:24, 8:24] = [60, 140, 80]
    # Isolated 1px specular highlight (differs from all 4 cardinal neighbors)
    arr[15, 15] = [255, 255, 255]
    arr[10, 20] = [255, 20, 40]
    return arr


def test_extract_candidate_palette_captures_isolated_1px_outlier():
    arr = _make_pixelart_canvas()
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    palette = extract_candidate_palette(x, palette_size=32)
    assert palette.shape == (1, 32, 3)
    assert float(palette.min()) >= 0.0
    assert float(palette.max()) <= 1.0

    # Both isolated 1px highlights must be captured in the 32-color candidate palette
    white = torch.tensor([1.0, 1.0, 1.0])
    red = torch.tensor([1.0, 20.0 / 255.0, 40.0 / 255.0])
    assert float((palette[0] - white).abs().amax(dim=-1).min()) < 1e-4
    assert float((palette[0] - red).abs().amax(dim=-1).min()) < 1e-4


def test_extract_candidate_palette_handles_uniform_canvas():
    x = torch.full((2, 3, 16, 16), 0.5)
    palette = extract_candidate_palette(x, palette_size=16)
    assert palette.shape == (2, 16, 3)
    assert torch.allclose(palette, torch.full_like(palette, 0.5), atol=1e-4)


def test_palette_refiner_cnn_identity_override_and_gradients():
    cfg = ModelConfig(name="palette_refiner_cnn", base_channels=16, num_blocks=2)
    model = build_model(cfg)
    assert isinstance(model, PaletteRefinerCNN)
    assert getattr(model, "supports_polish_strength", False) is True

    arr = _make_pixelart_canvas()
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)

    # polish_strength=0.0 is exact identity
    out_zero = model(x, polish_strength=0.0)
    assert torch.equal(out_zero, x)

    # Step 0 with polish_strength=1.0 starts near identity on clean pixel-art
    out_init = model(x, polish_strength=1.0)
    assert out_init.shape == x.shape
    assert float((out_init - x).detach().abs().mean().item()) < 0.02

    # Explicit palette override (B, K, 3) works and shifts output toward provided palette
    forced_pal = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32)
    out_override = model(x, polish_strength=1.0, palette=forced_pal)
    assert out_override.shape == x.shape
    assert torch.isfinite(out_override).all()

    # Backward pass flows to trunk, pointer head, and log_beta
    loss = (out_init - x).pow(2).mean()
    loss.backward()
    assert model.pointer_head.query_proj.weight.grad is not None
    assert model.pointer_head.log_beta.grad is not None
    assert model.stem[0].weight.grad is not None


def test_structural_v5_zero_at_target_and_stronger_palette_penalty():
    v4 = CraftFlatCoherentLoss()
    v5 = PaletteRefinerLoss()

    target = (
        torch.from_numpy(_make_pixelart_canvas()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    )
    pred_exact = target.clone().requires_grad_(True)
    loss_zero, comps = v5.forward_with_components(pred_exact, target)
    assert set(comps.keys()) == {"pixel", "pair", "pal", "mse"}
    assert float(loss_zero.item()) == pytest.approx(0.0, abs=1e-6)
    loss_zero.backward()
    assert float(pred_exact.grad.abs().max().item()) == pytest.approx(0.0, abs=1e-5)

    # Slightly noisy prediction incurs strictly higher total loss in v5 than v4 due to palette+flat weights
    rng = torch.Generator().manual_seed(123)
    noisy = (target + 0.04 * torch.randn(target.shape, generator=rng)).clamp(0.0, 1.0)
    assert float(v5(noisy, target)) > float(v4(noisy, target))


def test_pass2_palette_v1_preserves_isolated_1px_and_config_loads():
    cfg = load_config("configs/palette_refiner_stage8_train.yaml")
    assert cfg.model.name == "palette_refiner_cnn"
    assert cfg.training.loss == "structural_v5"
    assert cfg.degradation.profile == "pass2_palette_v1"
    assert TrainingConfig(loss="structural_v5").loss == "structural_v5"

    arr = _make_pixelart_canvas()
    img = Image.fromarray(arr, mode="RGB")
    lock = isolated_1px_mask(arr)
    assert int(lock.sum()) == 2

    rng = np.random.default_rng(7)
    for _ in range(15):
        out_halo = np.asarray(apply_palette_drift_and_halo(img, rng))
        assert np.array_equal(out_halo[lock], arr[lock])
        out_craft = np.asarray(apply_pass1_craft_and_dust(img, rng))
        assert np.array_equal(out_craft[lock], arr[lock])

    pipeline = DegradationPipeline(DegradationConfig(enabled=True, profile="pass2_palette_v1"))
    for _ in range(25):
        degraded = pipeline.apply_local(img)
        assert degraded.size == img.size
        assert degraded.mode == "RGB"


def test_calib43_quasi_manifest_and_determinism():
    c43 = json.loads(Path("src/pixelarter/calib43/benchmark.json").read_text(encoding="utf-8"))
    cq = json.loads(Path("src/pixelarter/calib43_quasi/benchmark.json").read_text(encoding="utf-8"))
    assert cq["benchmark"] == "calib43_quasi"
    assert cq["archive_sha256"] == c43["archive_sha256"]
    assert cq["works"] == c43["works"]
    assert len(cq["works"]) == 43
    assert cq["visible_pixels_per_case"] == 137298
    assert tuple(cq["cases"]) == CASES

    arr = _make_pixelart_canvas()
    run1 = generate_quasi_inputs(arr, "test-work-01")
    run2 = generate_quasi_inputs(arr, "test-work-01")
    assert tuple(run1.keys()) == CASES
    for case in CASES:
        assert np.array_equal(run1[case], run2[case])
        assert run1[case].shape == arr.shape
        assert run1[case].dtype == np.uint8
    assert np.array_equal(run1["clean"], arr)

    hits = dict.fromkeys(CASES, 100)
    m = scores(hits, 100, [0.1, 0.2], iso_hits=9, iso_total=10)
    assert m["balanced"] == pytest.approx(100.0)
    assert m["raw_palette_bloat"] == pytest.approx(0.15)
    assert m["isolated_1px_recall"] == pytest.approx(90.0)
