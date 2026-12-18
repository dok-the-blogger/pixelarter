from __future__ import annotations

import json
import random as py_rand
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pixelarter.config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    DegradationConfig,
    ModelConfig,
    TrainingConfig,
    load_config,
)
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.indexed import _decode_work
from pixelarter.data.strokes import (
    arc_candidates,
    corner_arc_candidates,
    corrupt_arcs,
)
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.lab.cache import RawPredKey, project_to_palette
from pixelarter.lab.registry import ModelEntry, ModelRegistry
from pixelarter.lab.runner import LabRunner
from pixelarter.lab.selector_probe import _score_arc_gaps, selector_probe_report
from pixelarter.models.factory import build_model
from pixelarter.models.pixelart import DEFAULT_PIXEL_SIZE, PixelArtImage
from pixelarter.models.selective_refiner import (
    BilateralCurveContextBlock,
    SelectiveMultiScaleRefinerCNN,
    SelectiveRefinerLoss,
)
from pixelarter.training.teacher_cache import Pass1TeacherCache, load_pass1_teacher


def _save_curved_sprite(path: Path, *, ink_hex: str = "#f04030", bg_hex: str = "#141824") -> Path:
    """Create a 32x32 .pixelart work containing a curved arch, a corner chamfer, and a free tip."""
    grid = np.zeros((32, 32), dtype=np.int32)
    # Top arch (horizontal span with raised 2px apex)
    grid[12, 8] = 1
    grid[11, 9] = 1
    grid[10, 10] = 1
    grid[10, 11] = 1
    grid[11, 12] = 1
    grid[12, 13] = 1
    # Corner chamfer (L-turn rounded by 1px diagonal step)
    for x in range(18, 22):
        grid[8, x] = 1
    grid[9, 22] = 1
    for y in range(10, 14):
        grid[y, 23] = 1
    # Free horizontal line tip ending at (22, 12) into open background (22, 13..20)
    for x in range(6, 13):
        grid[22, x] = 1
    work = PixelArtImage(
        width=32,
        height=32,
        palette_mode="embedded",
        palette_id=None,
        palette=[bg_hex, ink_hex, "#30a0f0", "#f8e060"],
        transparent_index=None,
        indices=grid,
        metadata={},
        pixel_size=DEFAULT_PIXEL_SIZE,
    )
    save_pixelart(work, str(path))
    return path


def _save_dummy_pass1_teacher(path: Path) -> Path:
    cfg = Config(
        dataset=DatasetConfig(data_dir=".", input_size=32, target_size=16, epoch_length=16),
        dataloader=DataLoaderConfig(
            batch_size=2, num_workers=0, persistent_workers=False, prefetch_factor=None
        ),
        model=ModelConfig(name="unified_palette_cnn", base_channels=16, num_blocks=2),
        training=TrainingConfig(epochs=1, lr=1e-4, device="cpu", loss="structural_v7"),
        degradation=DegradationConfig(enabled=True, profile="unified_art_v3"),
    )
    teacher = build_model(cfg.model).eval()
    torch.save(
        {
            "epoch": 0,
            "model_state_dict": teacher.state_dict(),
            "config": asdict(cfg),
        },
        path,
    )
    return path


def _make_eval_work_from_pixelart(work_id: str, path: Path) -> dict:
    dec = _decode_work(path)
    rgb = dec.rgb(dec.indices)
    rgba = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = 255
    return {
        "id": work_id,
        "title": work_id,
        "artist": "test",
        "target_rgba": rgba,
        "palette_rgb": dec.palette.copy(),
        "inputs": {"clean": rgb.copy()},
    }


def test_bilateral_curve_context_zero_on_all_8_free_tips_and_active_on_curved_arches() -> None:
    torch.manual_seed(19)
    block = BilateralCurveContextBlock(channels=32).eval()
    cy, cx = 10, 10
    bg_vec = torch.linspace(-0.4, 0.6, 32).view(1, 32, 1, 1)
    ink_vec = torch.linspace(0.9, -0.7, 32).view(1, 32, 1, 1)

    # 1. All 8 compass directions for a 1px free line tip terminating right before (cy, cx):
    compass_dirs = (
        (-1, 0),  # from N
        (1, 0),  # from S
        (0, -1),  # from W
        (0, 1),  # from E
        (-1, -1),  # from NW
        (-1, 1),  # from NE
        (1, -1),  # from SW
        (1, 1),  # from SE
    )
    for dy, dx in compass_dirs:
        canvas = bg_vec.expand(1, 32, 21, 21).clone()
        for step in range(1, 6):
            canvas[:, :, cy + step * dy, cx + step * dx] = ink_vec[:, :, 0, 0]
        bridge = block.forward_bridge_map(canvas)
        out = block(canvas)
        assert float(bridge.detach()[:, :, :, cy, cx].abs().amax()) <= 1e-7, (
            f"Nonzero tip bridge for {(dy, dx)}"
        )
        assert float((out - canvas).detach()[:, :, cy, cx].abs().amax()) <= 1e-7, (
            f"Nonzero tip residual for {(dy, dx)}"
        )

    # 2. Two-sided curved arches & diagonal gaps centered on missing apex (cy, cx) MUST fire:
    two_sided_patterns = [
        ((0, -1), (1, -2), (0, 1), (1, 2)),
        ((0, -1), (-1, -2), (0, 1), (-1, 2)),
        ((-1, 0), (-2, 1), (1, 0), (2, 1)),
        ((-1, 0), (-2, -1), (1, 0), (2, -1)),
        ((-1, -1), (-2, -2), (1, 1), (2, 2)),
    ]
    for pts in two_sided_patterns:
        canvas = bg_vec.expand(1, 32, 21, 21).clone()
        for dy, dx in pts:
            canvas[:, :, cy + dy, cx + dx] = ink_vec[:, :, 0, 0]
        bridge = block.forward_bridge_map(canvas)
        out = block(canvas)
        assert float(bridge.detach()[:, :, :, cy, cx].abs().amax()) > 1e-3
        assert float((out - canvas).detach()[:, :, cy, cx].abs().amax()) > 1e-5


def test_mode_film_decoupled_from_polish_strength_and_cache_key() -> None:
    torch.manual_seed(77)
    model = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        init_gate_bias=8.0,
        curve_context_blocks=2,
        film_conditioning=True,
    ).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.coarse_proj[-1].weight, mean=0.0, std=0.4)
        torch.nn.init.constant_(model.coarse_proj[-1].bias, 0.35)
        assert model.film_head is not None
        torch.nn.init.normal_(model.film_head.mlp[-1].weight, mean=0.0, std=0.8)

    f_raw_u8 = np.zeros((32, 32, 3), dtype=np.uint8)
    f_raw_u8[:, :] = (30, 40, 60)
    f_raw_u8[8:24, 8:24] = (220, 90, 50)

    out_mode0 = model.infer_full_canvas(
        f_raw_u8, window=32, target=16, polish_strength=1.0, refine_mode=0.0, gate_threshold=0.5
    )
    out_mode1 = model.infer_full_canvas(
        f_raw_u8, window=32, target=16, polish_strength=1.0, refine_mode=1.0, gate_threshold=0.5
    )
    out_s0_m0 = model.infer_full_canvas(
        f_raw_u8, window=32, target=16, polish_strength=0.0, refine_mode=0.0, gate_threshold=0.5
    )
    out_s0_m1 = model.infer_full_canvas(
        f_raw_u8, window=32, target=16, polish_strength=0.0, refine_mode=1.0, gate_threshold=0.5
    )

    assert not np.array_equal(out_mode0, f_raw_u8), "refine_mode=0.0 must still apply Pass-2 edits!"
    assert not np.array_equal(out_mode1, f_raw_u8), "refine_mode=1.0 must apply Pass-2 edits!"
    assert not np.array_equal(out_mode0, out_mode1), (
        "FiLM modes 0.0 and 1.0 must modulate differently!"
    )
    assert np.array_equal(out_s0_m0, f_raw_u8), "polish_strength=0.0 must stay exact identity!"
    assert np.array_equal(out_s0_m1, f_raw_u8), (
        "polish_strength=0.0 must stay exact identity in mode 1!"
    )

    k_none = RawPredKey("sha_w", "sha_in", 32, 32, 160, 64)
    k_m0 = RawPredKey("sha_w", "sha_in", 32, 32, 160, 64, refine_mode=0.0)
    k_m1 = RawPredKey("sha_w", "sha_in", 32, 32, 160, 64, refine_mode=1.0)
    assert len({k_none.digest, k_m0.digest, k_m1.digest}) == 3


def test_stage9e_224x24_auto_activation_param_count_and_legacy_bit_exactness() -> None:
    cfg = load_config("configs/selective_refiner_stage9e_train.yaml")
    assert cfg.dataset.input_size == 160
    assert cfg.dataset.target_size == 64
    assert cfg.model.base_channels == 224
    assert cfg.model.num_blocks == 24
    assert cfg.training.loss == "selective_refiner_v5"
    assert cfg.training.checkpoint_optimizer == "final_weights_only"

    model_9e = build_model(cfg.model)
    assert isinstance(model_9e, SelectiveMultiScaleRefinerCNN)
    assert model_9e.curve_context_blocks == 4
    assert model_9e.uses_film_conditioning is True
    param_count = sum(p.numel() for p in model_9e.parameters())
    fp32_bytes = param_count * 4
    assert 28_900_000 < param_count < 32_000_000
    assert 10_000_000 < fp32_bytes < 160_000_000

    for ch, nb in ((96, 8), (160, 16)):
        legacy = build_model(
            ModelConfig(name="selective_multiscale_refiner_cnn", base_channels=ch, num_blocks=nb)
        )
        assert legacy.curve_context_blocks == 0
        assert legacy.uses_film_conditioning is False
        assert not any("curve_blocks" in k or "film_" in k for k in legacy.state_dict())


def test_corner_arcs_and_clean_geometry_under_degraded_canvas(tmp_path: Path) -> None:
    work_path = _save_curved_sprite(tmp_path / "curved.pixelart")
    teacher_path = _save_dummy_pass1_teacher(tmp_path / "teacher.pth")

    dec = _decode_work(work_path)
    clean_u8 = dec.rgb(dec.indices)
    vis = np.ones(dec.indices.shape, dtype=bool)

    corners = list(corner_arc_candidates(clean_u8, vis))
    assert len(corners) >= 1
    all_arcs = list(arc_candidates(clean_u8, vis, lengths=(1, 2, 3, 4), include_corners=True))
    assert any(a.kind == "corner_arc" for a in all_arcs)

    rng = np.random.default_rng(123)
    noisy_source = np.clip(
        clean_u8.astype(np.int32) + rng.integers(-6, 7, size=clean_u8.shape), 0, 255
    ).astype(np.uint8)
    _, events_clean_geom = corrupt_arcs(
        clean_u8,
        vis,
        rng=np.random.default_rng(42),
        source=noisy_source,
        lengths=(1, 2, 3, 4),
        limit=6,
        include_corners=True,
        clean_geometry=True,
    )
    assert len(events_clean_geom) >= 1

    teacher, t_win, t_tgt = load_pass1_teacher(teacher_path)
    cache = Pass1TeacherCache(
        teacher,
        [work_path],
        window=t_win,
        target=t_tgt,
        clean_teacher_prob=0.0,
        degradation_config=DegradationConfig(enabled=True, profile="unified_art_v3"),
        include_source=True,
        stroke_gap_prob=0.0,
        arc_gap_prob=1.0,
        arc_gap_limit=6,
        arc_lengths=(1, 2, 3, 4),
        include_corner_arcs=True,
        pre_degrade_strokes=True,
        collect_clean_arcs=True,
        collect_line_tips=True,
        seed=8905,
    )
    cache.populate_all(torch.device("cpu"))
    entry = cache.get_selective_entry(work_path)
    assert entry is not None
    assert len(entry.arc_gaps) >= 1
    assert entry.refine_mode in (0.0, 1.0)

    pil_img = Image.fromarray(clean_u8, mode="RGB")
    pipe = DegradationPipeline(DegradationConfig(enabled=True, profile="unified_art_v3"))
    py_rand.seed(999)
    out_a = np.asarray(pipe.apply(pil_img))
    r_state_a = py_rand.getstate()

    py_rand.seed(999)
    out_b_img, mode_b, clean_b = pipe.apply_with_mode(pil_img)
    r_state_b = py_rand.getstate()
    assert np.array_equal(out_a, np.asarray(out_b_img))
    assert r_state_a == r_state_b
    assert mode_b in (0.0, 1.0)
    assert isinstance(clean_b, bool)


def test_selective_refiner_loss_v5_arc_seed_and_nonsaturating_logit_false_barrier() -> None:
    loss_v4 = SelectiveRefinerLoss.v4()
    loss_v5 = SelectiveRefinerLoss.v5()

    target = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    target[:, 0, 1, 1] = 1.0
    f_raw = torch.zeros_like(target)
    proposed_good = target.clone()
    arc_gap_mask = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    arc_gap_mask[:, :, 1, 1] = 1.0

    logits_v4 = torch.full((1, 1, 4, 4), -4.0, requires_grad=True)
    with torch.no_grad():
        logits_v4[0, 0, 0, 0] = 6.0
        logits_v4[0, 0, 1, 1] = 3.8
    logits_v5 = logits_v4.detach().clone().requires_grad_(True)

    comp4 = f_raw + torch.sigmoid(logits_v4) * (proposed_good - f_raw)
    tot4, _ = loss_v4(comp4, logits_v4, proposed_good, f_raw, target, gap_mask=arc_gap_mask)
    tot4.backward()

    comp5 = f_raw + torch.sigmoid(logits_v5) * (proposed_good - f_raw)
    tot5, metrics5 = loss_v5(
        comp5,
        logits_v5,
        proposed_good,
        f_raw,
        target,
        gap_mask=arc_gap_mask,
        arc_gap_mask=arc_gap_mask,
        refine_mode=torch.tensor([0.0]),
        is_clean_source=torch.tensor([1.0]),
    )
    tot5.backward()

    assert logits_v4.grad is not None and logits_v5.grad is not None
    assert float(logits_v5.grad[0, 0, 0, 0]) > 4.0 * float(logits_v4.grad[0, 0, 0, 0])
    assert float(logits_v5.grad[0, 0, 1, 1]) < 3.0 * float(logits_v4.grad[0, 0, 1, 1])
    assert "loss_prop_arc" in metrics5 and "arc_proposed_hit_rate" in metrics5


def test_final_weights_only_export_and_preflight_train_allow_deny(
    tmp_path: Path, monkeypatch
) -> None:
    teacher_path = _save_dummy_pass1_teacher(tmp_path / "teacher.pth")
    train_dir = tmp_path / "train_works"
    train_dir.mkdir()
    p_art = _save_curved_sprite(train_dir / "t_art.pixelart", ink_hex="#e04030", bg_hex="#101420")
    p_font = _save_curved_sprite(train_dir / "t_font.pixelart", ink_hex="#f0f0f0", bg_hex="#080808")
    p_base = _save_curved_sprite(train_dir / "t_base.pixelart", ink_hex="#40d070", bg_hex="#182018")
    train_manifest = tmp_path / "train-v5-synthetic.jsonl"
    train_manifest.write_text(
        "\n".join(
            [
                json.dumps({"path": str(p_art), "pool": "art_v4"}),
                json.dumps({"path": str(p_font), "pool": "fonts_ui"}),
                json.dumps({"path": str(p_base)}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    eval_dir = tmp_path / "eval_suite"
    eval_dir.mkdir()
    p_eval = _save_curved_sprite(
        eval_dir / "eval_only.pixelart", ink_hex="#8050ff", bg_hex="#221133"
    )
    paired_suite_path = eval_dir / "paired_suite.json"
    paired_suite_path.write_text("{}", encoding="utf-8")
    eval_works = [_make_eval_work_from_pixelart("eval_only", p_eval)]
    monkeypatch.setattr(
        "pixelarter.lab.selector_probe.load_paired_suite",
        lambda _path: ("calib_art_quasi", "1" * 64, eval_works),
    )

    def _make_registry(lab_folder: Path) -> ModelRegistry:
        reg = ModelRegistry()
        reg.upsert(
            ModelEntry(
                alias="stage87-teacher",
                job_id="00000000-0000-4000-8000-000000000087",
                role="baseline",
                architecture="unified_palette_cnn",
                base_channels=16,
                num_blocks=2,
                input_size=32,
                target_size=16,
                weights_path=str(teacher_path),
            )
        )
        reg.upsert(
            ModelEntry(
                alias="stage9e-preflight",
                job_id="00000000-0000-4000-8000-00000000009e",
                role="candidate",
                architecture="selective_multiscale_refiner_cnn",
                base_channels=32,
                num_blocks=4,
                input_size=32,
                target_size=16,
                base_model_alias="stage87-teacher",
                refine_mode=0.0,
            )
        )
        reg.save(lab_folder / "models.json")
        return reg

    # 1. DENY: wrong Lab directory name (outside lab-9e-preflight*)
    bad_dir = tmp_path / "lab-ordinary"
    bad_dir.mkdir()
    bad_reg = _make_registry(bad_dir)
    bad_spec = bad_dir / "selector_probe.json"
    bad_spec.write_text(
        json.dumps(
            {
                "version": 1,
                "probe_only": True,
                "model_alias": "stage9e-preflight",
                "base_model_alias": "stage87-teacher",
                "preflight_train": {
                    "train_manifest": str(train_manifest),
                    "epochs": 1,
                    "max_works": 3,
                    "epoch_length": 16,
                    "batch_size": 2,
                },
                "suites": [{"name": "eval", "paired_suite": str(paired_suite_path)}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lab-9e-preflight"):
        selector_probe_report(LabRunner(bad_dir, device="cpu", batch_size=2), bad_reg, bad_spec)

    # 2. DENY: holdout/calib manifest name rejected
    ok_dir = tmp_path / "lab-9e-preflight-unit"
    ok_dir.mkdir()
    ok_reg = _make_registry(ok_dir)
    holdout_manifest = tmp_path / "holdout-leak.jsonl"
    holdout_manifest.write_text(train_manifest.read_text(encoding="utf-8"), encoding="utf-8")
    leak_spec = ok_dir / "selector_probe.json"
    leak_spec.write_text(
        json.dumps(
            {
                "version": 1,
                "probe_only": True,
                "model_alias": "stage9e-preflight",
                "base_model_alias": "stage87-teacher",
                "preflight_train": {
                    "train_manifest": str(holdout_manifest),
                    "epochs": 1,
                    "max_works": 3,
                    "epoch_length": 16,
                    "batch_size": 2,
                },
                "suites": [{"name": "eval", "paired_suite": str(paired_suite_path)}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="train"):
        selector_probe_report(LabRunner(ok_dir, device="cpu", batch_size=2), ok_reg, leak_spec)

    # 3. DENY: RGB overlap between train manifest and evaluation suite rejected
    overlap_manifest = tmp_path / "train-overlap.jsonl"
    overlap_manifest.write_text(
        json.dumps({"path": str(p_eval), "pool": "art_v4"}) + "\n",
        encoding="utf-8",
    )
    overlap_spec = ok_dir / "selector_probe.json"
    overlap_spec.write_text(
        json.dumps(
            {
                "version": 1,
                "probe_only": True,
                "model_alias": "stage9e-preflight",
                "base_model_alias": "stage87-teacher",
                "preflight_train": {
                    "train_manifest": str(overlap_manifest),
                    "epochs": 1,
                    "max_works": 3,
                    "epoch_length": 16,
                    "batch_size": 2,
                },
                "suites": [{"name": "eval", "paired_suite": str(paired_suite_path)}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leakage"):
        selector_probe_report(LabRunner(ok_dir, device="cpu", batch_size=2), ok_reg, overlap_spec)

    # 4. ALLOW: valid 2-epoch preflight verifies final_weights_only FP32 export & strict Lab reload
    allow_spec = ok_dir / "selector_probe.json"
    allow_spec.write_text(
        json.dumps(
            {
                "version": 1,
                "probe_only": True,
                "model_alias": "stage9e-preflight",
                "base_model_alias": "stage87-teacher",
                "include_jpeg_cases": False,
                "include_arc_tip_cases": True,
                "thresholds": [0.5, 0.99],
                "hysteresis_grid": [
                    {
                        "name": "h0.99_l0.50_c24",
                        "high": 0.99,
                        "low": 0.5,
                        "connectivity": 8,
                        "max_component_pixels": 24,
                    }
                ],
                "preflight_train": {
                    "train_manifest": str(train_manifest),
                    "epochs": 2,
                    "max_works": 3,
                    "epoch_length": 16,
                    "batch_size": 2,
                    "amp": "off",
                    "checkpoint_optimizer": "final_weights_only",
                },
                "suites": [{"name": "eval", "paired_suite": str(paired_suite_path)}],
            }
        ),
        encoding="utf-8",
    )
    report = selector_probe_report(
        LabRunner(ok_dir, device="cpu", batch_size=2), ok_reg, allow_spec
    )
    pf_out = report["preflight_train"]
    assert pf_out["zero_eval_overlap_verified"] is True
    assert pf_out["under_160mb_limit"] is True
    assert pf_out["weights_only_load_ok"] is True
    assert pf_out["all_floating_tensors_fp32"] is True
    assert pf_out["lean_export_keys_ok"] is True
    assert pf_out["timing_matches_metrics_json"] is True
    assert pf_out["strict_lab_load_exact"] is True
    assert report["refine_mode"] == 0.0


def test_stage9e_mini_overfit_restores_broken_curved_arch_at_h099() -> None:
    torch.manual_seed(1234)
    bg = np.array([20, 24, 36], dtype=np.uint8)
    ink = np.array([240, 80, 48], dtype=np.uint8)
    palette_u8 = np.stack([bg, ink], axis=0)
    truth_u8 = np.broadcast_to(bg, (32, 32, 3)).copy()
    truth_u8[14, 10] = ink
    truth_u8[13, 11] = ink
    truth_u8[12, 12] = ink
    truth_u8[12, 13] = ink
    truth_u8[13, 14] = ink
    truth_u8[14, 15] = ink
    for x in range(7, 15):
        truth_u8[22, x] = ink

    vis = np.ones((32, 32), dtype=bool)
    arcs = [
        a for a in arc_candidates(truth_u8, vis, lengths=(2,)) if a.arc_path == ((12, 12), (12, 13))
    ]
    assert len(arcs) == 1
    corrupt_u8 = truth_u8.copy()
    for py, px in arcs[0].arc_path:
        corrupt_u8[py, px] = bg

    model = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        curve_context_blocks=2,
        film_conditioning=True,
    )
    criterion = SelectiveRefinerLoss.v5()
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)

    t_truth = torch.from_numpy(truth_u8).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    t_corrupt = torch.from_numpy(corrupt_u8).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    t_vis = torch.ones((1, 1, 32, 32), dtype=torch.float32)
    t_pal = torch.from_numpy(palette_u8).unsqueeze(0).float() / 255.0

    gap_m = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    arc_m = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    chord_m = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    tip_m = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    for py, px in arcs[0].arc_path:
        gap_m[0, 0, py, px] = 1.0
        arc_m[0, 0, py, px] = 1.0
    for py, px in arcs[0].chord_path:
        chord_m[0, 0, py, px] = 1.0
    for tx in (15, 16, 17):
        tip_m[0, 0, 22, tx] = 1.0

    model.train()
    for _ in range(55):
        opt.zero_grad(set_to_none=True)
        comp, logits, prop, coarse = model.forward_train_aux(
            t_corrupt,
            source_rgb=t_corrupt,
            visible_mask=t_vis,
            polish_strength=1.0,
            refine_mode=0.0,
            return_coarse=True,
        )
        loss, _ = criterion(
            comp,
            logits,
            prop,
            t_corrupt,
            t_truth,
            visible_mask=t_vis,
            target_palette=t_pal,
            coarse_rgb=coarse,
            gap_mask=gap_m,
            chord_mask=chord_m,
            tip_mask=tip_m,
            arc_gap_mask=arc_m,
            refine_mode=0.0,
            is_clean_source=0.0,
        )
        loss.backward()
        opt.step()

    model.eval()
    out_u8, prob_map, _ = model.infer_full_canvas_aux(
        corrupt_u8,
        source_rgb=corrupt_u8,
        visible_mask=vis,
        window=32,
        target=16,
        polish_strength=1.0,
        refine_mode=0.0,
        gate_threshold=0.50,
        gate_high_threshold=0.99,
        gate_max_component_pixels=24,
    )
    proj_u8 = project_to_palette(out_u8, palette_u8, vis)
    scored = _score_arc_gaps(truth_u8, proj_u8, arcs)
    assert scored["arc_whole"] == 1, (
        f"Expected broken arch restored at h0.99, got {dict(scored)}, "
        f"max_prob={prob_map[12, 12:14]}"
    )
    assert scored["chord_shortcut"] == 0
    assert np.array_equal(proj_u8[22, 15:19], truth_u8[22, 15:19])


def test_stage9e_gradient_checkpointing_vram_and_exact_grads() -> None:
    legacy = SelectiveMultiScaleRefinerCNN(base_channels=32, num_blocks=16)
    assert legacy.gradient_checkpointing is False

    torch.manual_seed(4242)
    m_ckpt = SelectiveMultiScaleRefinerCNN(base_channels=64, num_blocks=24)
    assert m_ckpt.gradient_checkpointing is True

    m_eager = SelectiveMultiScaleRefinerCNN(
        base_channels=64, num_blocks=24, gradient_checkpointing=False
    )
    assert m_eager.gradient_checkpointing is False
    assert list(m_ckpt.state_dict().keys()) == list(m_eager.state_dict().keys())
    m_eager.load_state_dict(m_ckpt.state_dict(), strict=True)

    f_raw_1 = torch.rand((2, 3, 32, 32), requires_grad=True)
    f_raw_2 = f_raw_1.detach().clone().requires_grad_(True)
    src_rgb = torch.rand((2, 3, 32, 32))
    vis = torch.ones((2, 1, 32, 32))
    pal = torch.rand((2, 64, 3))
    modes = torch.tensor([0.0, 1.0])

    def _measure_unique_non_param_bytes(model: SelectiveMultiScaleRefinerCNN, f_in: torch.Tensor):
        p_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()} | {
            b.untyped_storage().data_ptr() for b in model.buffers()
        }
        seen: dict[int, int] = {}

        def _pack(t: torch.Tensor) -> torch.Tensor:
            ptr = t.untyped_storage().data_ptr()
            if ptr not in p_ptrs and ptr not in seen:
                seen[ptr] = t.untyped_storage().nbytes()
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            outputs = model.forward_train_aux(
                f_in,
                source_rgb=src_rgb,
                visible_mask=vis,
                polish_strength=1.0,
                refine_mode=modes,
                palette=pal,
                hard_gate=False,
                return_coarse=True,
            )
        return outputs, sum(seen.values())

    m_ckpt.train()
    m_eager.train()
    (c1, l1, p1, cr1), bytes_ckpt = _measure_unique_non_param_bytes(m_ckpt, f_raw_1)
    (c2, l2, p2, cr2), bytes_eager = _measure_unique_non_param_bytes(m_eager, f_raw_2)

    assert bytes_ckpt * 5 < bytes_eager, (
        f"Expected >5x autograd memory reduction, got ckpt={bytes_ckpt} vs eager={bytes_eager}"
    )
    assert torch.equal(c1, c2) and torch.equal(l1, l2)
    assert torch.equal(p1, p2) and torch.equal(cr1, cr2)

    (c1.sum() + l1.sum() + p1.sum() + cr1.sum()).backward()
    (c2.sum() + l2.sum() + p2.sum() + cr2.sum()).backward()
    assert f_raw_1.grad is not None and f_raw_2.grad is not None
    assert torch.equal(f_raw_1.grad, f_raw_2.grad)
    for (n1, par1), (n2, par2) in zip(
        m_ckpt.named_parameters(), m_eager.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert (par1.grad is None) == (par2.grad is None)
        if par1.grad is not None and par2.grad is not None:
            assert torch.equal(par1.grad, par2.grad), f"Gradient mismatch on {n1}"
