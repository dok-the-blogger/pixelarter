"""Tests for Stage 8.1 rectified snap_gate, legacy Stage 8.0 compat, pass2_palette_v2, and Lab cascades."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pixelarter.calib43_quasi.degradations import isolated_1px_mask
from pixelarter.config import DegradationConfig, ModelConfig, load_config
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.pass2_palette import (
    _flat_interior_mask,
    apply_pass2_v2_craft,
    apply_pass2_v2_drift_and_halo,
    apply_pass2_v2_mild_ringing,
)
from pixelarter.lab import LabLiveWorkspace, LabRunner, ModelEntry, ModelRegistry
from pixelarter.models import PaletteRefinerCNN, build_model, extract_candidate_palette
from pixelarter.training.structural_loss import PaletteRefinerLoss


def _sprite_with_close_ramp_and_low_contrast_1px() -> np.ndarray:
    arr = np.full((32, 32, 3), [36, 42, 60], dtype=np.uint8)
    # Two close 6-bit ramp shades that fell into the same 5-bit bucket (36..39 vs 40..43)
    arr[4:16, 4:28] = [40, 48, 64]
    arr[16:28, 4:28] = [44, 52, 68]
    # Subtle low-contrast 1px authorial detail (+14 RGB above background)
    arr[10, 10] = [54, 62, 78]
    # High-contrast 1px glint
    arr[22, 22] = [250, 248, 220]
    return arr


def test_stage81_fine_buckets_preserve_close_ramp_and_rectified_snap_gate_identity() -> None:
    arr = _sprite_with_close_ramp_and_low_contrast_1px()
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)

    pal = extract_candidate_palette(x, palette_size=48, fine_buckets=True)
    assert pal.shape == (1, 48, 3)
    shade_a = torch.tensor([40.0 / 255.0, 48.0 / 255.0, 64.0 / 255.0])
    shade_b = torch.tensor([44.0 / 255.0, 52.0 / 255.0, 68.0 / 255.0])
    subtle_dot = torch.tensor([54.0 / 255.0, 62.0 / 255.0, 78.0 / 255.0])
    assert float((pal[0] - shade_a).abs().amax(dim=-1).min()) < 1e-5
    assert float((pal[0] - shade_b).abs().amax(dim=-1).min()) < 1e-5
    assert float((pal[0] - subtle_dot).abs().amax(dim=-1).min()) < 1e-5

    model = build_model(ModelConfig(name="palette_refiner_cnn", base_channels=16, num_blocks=2))
    assert isinstance(model, PaletteRefinerCNN)
    model.eval()

    # Driving snap_gate_proj bias inside the rectified deadzone (sigmoid(-4.0) < 0.03)
    # must yield bit-for-bit exact x_rgb identity across every pixel.
    with torch.no_grad():
        model.pointer_head.snap_gate_proj.weight.zero_()
        model.pointer_head.snap_gate_proj.bias.fill_(-4.0)
        out_closed = model(x)
    assert torch.equal(out_closed, x)

    # default_polish_strength attribute is honored when polish_strength=None
    with torch.no_grad():
        model.pointer_head.snap_gate_proj.bias.fill_(4.0)
        model.default_polish_strength = 0.0
        assert torch.equal(model(x), x)


def test_legacy_stage80_checkpoint_loads_strict_and_runs_v1_mode() -> None:
    torch.manual_seed(7)
    src = PaletteRefinerCNN(base_channels=16, num_blocks=2)
    # Build a Stage 8.0 state_dict lacking snap_gate_proj.* keys
    v1_state = {
        k: v.clone()
        for k, v in src.state_dict().items()
        if not k.startswith("pointer_head.snap_gate_proj.")
    }

    dst = PaletteRefinerCNN(base_channels=16, num_blocks=2)
    dst.load_state_dict(v1_state, strict=True)
    assert dst._legacy_v1_mode is True
    assert dst.pointer_head._legacy_v1_mode is True

    x = (
        torch.from_numpy(_sprite_with_close_ramp_and_low_contrast_1px())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .div_(255.0)
    )
    dst.eval()
    out_v1 = dst(x)
    assert out_v1.shape == x.shape
    assert torch.isfinite(out_v1).all()

    # Reloading a full Stage 8.1 state_dict switches back out of legacy v1 mode
    dst.load_state_dict(src.state_dict(), strict=True)
    assert dst._legacy_v1_mode is False
    assert dst.pointer_head._legacy_v1_mode is False


def test_pass2_palette_v2_bounds_interior_drift_and_locks_1px_details() -> None:
    cfg = load_config("configs/palette_refiner_stage81_train.yaml")
    assert cfg.model.name == "palette_refiner_cnn"
    assert cfg.model.base_channels == 64
    assert cfg.model.num_blocks == 8
    assert cfg.training.epochs == 40
    assert cfg.training.loss == "structural_v5"
    assert cfg.degradation.profile == "pass2_palette_v2"

    arr = _sprite_with_close_ramp_and_low_contrast_1px()
    img = Image.fromarray(arr, mode="RGB")
    lock = isolated_1px_mask(arr)
    flat = _flat_interior_mask(arr)
    assert int(lock.sum()) == 2

    rng = np.random.default_rng(19)
    for _ in range(20):
        d_halo = np.asarray(apply_pass2_v2_drift_and_halo(img, rng), dtype=np.int16)
        assert np.array_equal(d_halo[lock], arr[lock])
        # Flat-interior pixels must never suffer high-amplitude (>10 RGB) dust speckles!
        max_flat_delta = int(np.abs(d_halo[flat] - arr[flat].astype(np.int16)).max())
        assert max_flat_delta <= 10

        d_craft = np.asarray(apply_pass2_v2_craft(img, rng), dtype=np.int16)
        assert np.array_equal(d_craft[lock], arr[lock])
        # Craft generator touches boundaries only; flat interior stays bit-exact.
        assert np.array_equal(d_craft[flat], arr[flat])

        d_ring = np.asarray(apply_pass2_v2_mild_ringing(img, rng), dtype=np.int16)
        assert np.array_equal(d_ring[lock], arr[lock])

    pipe = DegradationPipeline(DegradationConfig(enabled=True, profile="pass2_palette_v2"))
    assert pipe.uses_detail_oversampling() is True
    assert pipe.uses_reflect_mcu_context() is True
    for _ in range(25):
        out = pipe.apply_local(img)
        assert out.size == img.size
        assert np.array_equal(np.asarray(out)[lock], arr[lock])

    # Verify PaletteRefinerLoss strongly protects the low-contrast (+14 RGB) 1px dot
    loss_fn = PaletteRefinerLoss()
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    erased = t.clone()
    erased[:, :, 10, 10] = torch.tensor([40.0 / 255.0, 48.0 / 255.0, 64.0 / 255.0]).view(1, 3)
    same_delta_flat = t.clone()
    same_delta_flat[:, :, 6, 20] = torch.tensor([54.0 / 255.0, 62.0 / 255.0, 78.0 / 255.0]).view(
        1, 3
    )
    _, comps_erased_1px = loss_fn.forward_with_components(erased, t)
    _, comps_flat_err = loss_fn.forward_with_components(same_delta_flat, t)
    assert comps_erased_1px["pixel"] > 2.5 * comps_flat_err["pixel"]


def test_lab_two_pass_cascade_reuses_pass1_cache_and_rejects_cycles(tmp_path: Path) -> None:
    lab_dir = tmp_path / "lab"
    w_pass1 = tmp_path / "weights" / "pass1.pth"
    w_pass2 = tmp_path / "weights" / "pass2.pth"
    w_pass1.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(101)
    m1 = build_model(ModelConfig(name="residual_cnn", base_channels=8, num_blocks=1))
    # Force m1 to shift color slightly so Pass 1 output != input
    with torch.no_grad():
        m1.head.bias.fill_(0.08)
    torch.save({"model_state_dict": m1.state_dict()}, w_pass1)

    torch.manual_seed(202)
    m2 = build_model(ModelConfig(name="palette_refiner_cnn", base_channels=8, num_blocks=1))
    with torch.no_grad():
        m2.pointer_head.snap_gate_proj.bias.fill_(3.0)
    torch.save({"model_state_dict": m2.state_dict()}, w_pass2)

    reg = ModelRegistry()
    reg.upsert(
        ModelEntry(
            alias="pass1-base",
            job_id="11111111-1111-4111-8111-111111111111",
            role="champion",
            architecture="residual_cnn",
            base_channels=8,
            num_blocks=1,
            input_size=16,
            target_size=8,
            weights_path=str(w_pass1),
        )
    )
    reg.upsert(
        ModelEntry(
            alias="pass2-standalone",
            job_id="22222222-2222-4222-8222-222222222222",
            role="baseline",
            architecture="palette_refiner_cnn",
            base_channels=8,
            num_blocks=1,
            input_size=16,
            target_size=8,
            weights_path=str(w_pass2),
        )
    )
    reg.upsert(
        ModelEntry(
            alias="pass1-plus-pass2",
            job_id="22222222-2222-4222-8222-222222222222",
            role="candidate",
            architecture="palette_refiner_cnn",
            base_channels=8,
            num_blocks=1,
            input_size=16,
            target_size=8,
            weights_path=str(w_pass2),
            base_model_alias="pass1-base",
        )
    )
    reg.set_ab_roles("pass1-base", "pass1-plus-pass2")
    reg.save(lab_dir / "models.json")
    reloaded = ModelRegistry.load(lab_dir / "models.json")
    assert reloaded.get("pass1-plus-pass2").base_model_alias == "pass1-base"
    assert reloaded.get("pass1-base").base_model_alias is None

    target_rgba = np.full((16, 16, 4), 255, dtype=np.uint8)
    target_rgba[:, :, :3] = [30, 60, 120]
    target_rgba[4:12, 4:12, :3] = [210, 170, 80]
    noisy_in = np.clip(target_rgba[:, :, :3].astype(np.int16) + 12, 0, 255).astype(np.uint8)
    palette = [[30, 60, 120], [210, 170, 80]]

    runner = LabRunner(lab_dir, device="cpu", batch_size=4)
    ui_paired, dig_paired = runner.evaluate_paired_cases(
        reloaded,
        [
            {
                "id": "w1",
                "title": "CascadeTest",
                "target_rgba": target_rgba,
                "palette_rgb": palette,
                "inputs": {"xy": noisy_in},
            }
        ],
    )
    # 3 entries evaluated on 1 case, but pass1-plus-pass2 MUST reuse pass1-base's cached raw_rgb,
    # resulting in exactly 3 model_forward_calls (1 for pass1, 1 for standalone pass2, 1 for cascade pass2)
    # and sharing a single loaded PyTorch instance for w_pass2!
    assert runner.model_forward_calls == 3
    assert len(runner._loaded_models) == 2

    # Verify cascade actually ran Pass 2 on Pass 1's raw_rgb rather than on noisy_in
    pass1_raw, _ = runner.infer_cached(
        reloaded.get("pass1-base"), noisy_in, np.asarray(palette, dtype=np.uint8), registry=reloaded
    )
    manual_pass2_raw, _ = runner.infer_cached(
        reloaded.get("pass2-standalone"),
        pass1_raw,
        np.asarray(palette, dtype=np.uint8),
        registry=reloaded,
    )
    cascade_raw, _ = runner.infer_cached(
        reloaded.get("pass1-plus-pass2"),
        noisy_in,
        np.asarray(palette, dtype=np.uint8),
        registry=reloaded,
    )
    assert np.array_equal(cascade_raw, manual_pass2_raw)
    assert runner.model_forward_calls == 3  # 100% cache hit!

    lb_by_alias = {row["alias"]: row for row in dig_paired["leaderboard"]}
    assert lb_by_alias["pass1-plus-pass2"]["base_model_alias"] == "pass1-base"
    assert "raw_palette_bloat" in lb_by_alias["pass1-plus-pass2"]
    assert "paired" in ui_paired or "leaderboard" in ui_paired

    runner.publish(reloaded, paired_ui=ui_paired, paired_digest=dig_paired)
    digest_json = json.loads((lab_dir / "ai_digest.json").read_text(encoding="utf-8"))
    models_by_alias = {m["alias"]: m for m in digest_json["models"]}
    assert models_by_alias["pass1-plus-pass2"]["base_model_alias"] == "pass1-base"

    # Live upload server works seamlessly with two-pass cascade as default_b
    ws = LabLiveWorkspace(lab_dir, device="cpu", batch_size=4)
    buf = io.BytesIO()
    Image.fromarray(np.repeat(np.repeat(noisy_in, 2, axis=0), 2, axis=1), mode="RGB").save(
        buf, format="PNG"
    )
    res = ws.upload_image(raw_bytes=buf.getvalue(), filename="cascade_live.png")
    assert "pass1-plus-pass2" in res["work"]["modes"]["medoid"]["models"]

    # Cyclic base_model_alias is rejected deterministically
    cyclic_reg = ModelRegistry(
        models=[
            ModelEntry(
                alias="cyc-a",
                job_id="11111111-1111-4111-8111-111111111111",
                role="champion",
                architecture="residual_cnn",
                base_channels=8,
                num_blocks=1,
                weights_path=str(w_pass1),
                base_model_alias="cyc-b",
            ),
            ModelEntry(
                alias="cyc-b",
                job_id="22222222-2222-4222-8222-222222222222",
                role="candidate",
                architecture="residual_cnn",
                base_channels=8,
                num_blocks=1,
                weights_path=str(w_pass2),
                base_model_alias="cyc-a",
            ),
        ]
    )
    with pytest.raises(ValueError, match="Cyclic base_model_alias"):
        runner.infer_cached(
            cyclic_reg.get("cyc-a"),
            noisy_in,
            np.asarray(palette, dtype=np.uint8),
            registry=cyclic_reg,
        )
