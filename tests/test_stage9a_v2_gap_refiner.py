"""Tests for Stage 9A-v2 gap-capable selective refiner, loss, and anchored crop sampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from pixelarter.config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    DegradationConfig,
    ModelConfig,
    TrainingConfig,
    load_config,
)
from pixelarter.data.strokes import protected_openings
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.models.selective_refiner import (
    SelectiveMultiScaleRefinerCNN,
    SelectiveRefinerLoss,
)
from pixelarter.models.unified_palette import UnifiedPaletteCNN
from pixelarter.training.loop import train_loop


def _make_strokes_and_openings_work(height: int = 96, width: int = 96) -> PixelArtImage:
    """Create a 3-color .pixelart work containing continuous 1px borders and dashed rhythms."""
    grid = np.zeros((height, width), dtype=np.int32)
    # Interior fill boxes with crisp 1px ink borders (slot 2 = black ink, slot 1 = light fill).
    grid[12:44, 12:84] = 1
    grid[12, 12:84] = 2
    grid[43, 12:84] = 2
    grid[12:44, 12] = 2
    grid[12:44, 83] = 2

    # Second box for vertical/horizontal long-stroke candidates.
    grid[52:72, 16:80] = 2
    grid[53:71, 17:79] = 0

    # Natural protected openings: 4px dashed line and 3px dotted rhythm on clean white background.
    for x in range(10, 86, 8):
        grid[80, x : x + 4] = 2
    for x in range(12, 84, 4):
        grid[88, x] = 2

    return PixelArtImage(
        width=width,
        height=height,
        palette_mode="embedded",
        palette_id=None,
        palette=["#ffffff", "#d8d8d8", "#000000"],
        transparent_index=None,
        indices=grid,
    )


def test_stage9a_v2_yaml_config_loads_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(repo_root / "configs" / "selective_refiner_stage9a_v2_train.yaml"))
    assert cfg.model.name == "selective_multiscale_refiner_cnn"
    assert cfg.training.loss == "selective_refiner_v2"
    assert cfg.dataset.art_v4_pool_prob == 0.50
    assert cfg.dataset.fonts_ui_pool_prob == 0.10


def test_legacy_stage9a_v1_checkpoint_loads_strict_and_bit_exact() -> None:
    """Existing Stage 9A v1 checkpoints without `coarse_proj.*` must load strict=True bit-for-bit."""
    torch.manual_seed(41)
    ref_model = SelectiveMultiScaleRefinerCNN(base_channels=24, num_blocks=4).eval()
    # Emulate trained Stage 9A v1 pointer parameters (before coarse_proj existed).
    with torch.no_grad():
        ref_model.coarse_proj[0].weight.zero_()
        ref_model.coarse_proj[0].bias.zero_()
        ref_model.coarse_proj[2].weight.zero_()
        ref_model.coarse_proj[2].bias.zero_()
        ref_model.pointer_head.log_beta.fill_(3.0)
        ref_model.pointer_head.temp_proj.bias.fill_(-2.2)
        ref_model.decision_head[-1].bias.fill_(1.5)

    canvas = np.zeros((80, 80, 3), dtype=np.uint8)
    canvas[:, :] = np.array([240, 240, 240], dtype=np.uint8)
    canvas[20:60, 20:60] = np.array([30, 80, 160], dtype=np.uint8)
    source = np.clip(canvas.astype(np.int16) - 17, 0, 255).astype(np.uint8)

    expected_out, expected_prob, expected_prop = ref_model.infer_full_canvas_aux(
        canvas, source_rgb=source, window=64, target=32, device="cpu", batch_size=4
    )

    # Strip all `coarse_proj.*` keys to produce an authentic Stage 9A v1 state_dict.
    v1_state = {
        k: v.clone() for k, v in ref_model.state_dict().items() if not k.startswith("coarse_proj.")
    }
    assert not any(k.startswith("coarse_proj.") for k in v1_state)

    loaded_model = SelectiveMultiScaleRefinerCNN(base_channels=24, num_blocks=4).eval()
    loaded_model.load_state_dict(v1_state, strict=True)

    actual_out, actual_prob, actual_prop = loaded_model.infer_full_canvas_aux(
        canvas, source_rgb=source, window=64, target=32, device="cpu", batch_size=4
    )
    assert np.array_equal(actual_out, expected_out)
    assert np.array_equal(actual_prop, expected_prop)
    assert np.allclose(actual_prob, expected_prob, atol=0.0, rtol=0.0)


def test_cross_palette_gap_receives_strong_step_one_gradients() -> None:
    """High-contrast white-background -> black-ink gap must not suffer exp(-45) zero gradient."""
    torch.manual_seed(3)
    model = SelectiveMultiScaleRefinerCNN(base_channels=24, num_blocks=4).train()
    criterion = SelectiveRefinerLoss.v2()

    target = torch.ones(1, 3, 32, 32)
    target[:, :, 16, 4:28] = 0.0
    f_raw = target.clone()
    f_raw[:, :, 16, 14:18] = 1.0  # 4px broken gap
    gap_mask = torch.zeros(1, 1, 32, 32)
    gap_mask[:, :, 16, 14:18] = 1.0
    pal = torch.tensor([[[1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.5, 0.5]]])

    out, logits, prop, coarse = model.forward_train_aux(
        f_raw, source_rgb=f_raw, palette=pal, return_coarse=True
    )
    loss, metrics = criterion(
        out,
        logits,
        prop,
        f_raw,
        target,
        coarse_rgb=coarse,
        gap_mask=gap_mask,
    )
    loss.backward()

    c_grad0 = model.coarse_proj[0].weight.grad.norm().item()
    c_grad2 = model.coarse_proj[-1].weight.grad.norm().item()
    assert c_grad2 > 1e-3, f"Expected strong step-1 coarse jump gradient, got {c_grad2}"
    assert c_grad0 == 0.0  # step 1 has zero downstream weight, unlocks on step 2
    assert metrics["gap_f_error_pixels"] == 4.0


def test_v2_restores_long_gap_while_preserving_protected_openings() -> None:
    """SelectiveRefinerLoss.v2() must restore a 4px gap at hard 0.5 gate with 0 false joins."""
    torch.manual_seed(0)
    model = SelectiveMultiScaleRefinerCNN(base_channels=32, num_blocks=4).train()
    criterion = SelectiveRefinerLoss.v2()

    target = torch.ones(1, 3, 64, 64)
    target[:, :, 12, 12:52] = 0.0
    target[:, :, 28, 12:52] = 0.0
    target[:, :, 12:29, 12] = 0.0
    target[:, :, 12:29, 51] = 0.0
    for x in range(8, 56, 8):
        target[:, :, 48, x : x + 4] = 0.0

    f_raw = target.clone()
    f_raw[:, :, 12, 28:32] = 1.0  # 4px broken stroke gap
    source = f_raw.clone()
    source[:, :, 12, 28:32] = 0.78  # faint stroke trace

    gap_mask = torch.zeros(1, 1, 64, 64)
    gap_mask[:, :, 12, 28:32] = 1.0
    opening_mask = torch.zeros(1, 1, 64, 64)
    for x in range(12, 52, 8):
        opening_mask[:, :, 48, x : x + 4] = 1.0
    pal = torch.tensor([[[1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.5, 0.5]]])

    optimizer = torch.optim.Adam(model.parameters(), lr=4e-4)
    last_metrics: dict[str, float] = {}
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        out, logits, prop, coarse = model.forward_train_aux(
            f_raw, source_rgb=source, palette=pal, return_coarse=True
        )
        loss, last_metrics = criterion(
            out,
            logits,
            prop,
            f_raw,
            target,
            coarse_rgb=coarse,
            gap_mask=gap_mask,
            opening_mask=opening_mask,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    assert last_metrics["gap_proposed_hit_rate"] == 1.0
    assert last_metrics["gap_committed_hit_rate"] == 1.0
    assert last_metrics["opening_false_edit_rate"] == 0.0
    assert last_metrics["harmful_edit_rate"] == 0.0


def test_train_loop_v2_mines_openings_and_anchors_gap_crops(tmp_path: Path) -> None:
    """End-to-end Stage 9A-v2 train_loop must populate gap/opening masks and v2 telemetry."""
    work_file = _make_strokes_and_openings_work(96, 96)
    rgb = np.array([[255, 255, 255], [216, 216, 216], [0, 0, 0]], dtype=np.uint8)[work_file.indices]
    found_openings = list(protected_openings(rgb, np.ones((96, 96), dtype=bool)))
    assert len(found_openings) > 0

    data_dir = tmp_path / "works"
    data_dir.mkdir()
    p_art = data_dir / "art_box.pixelart"
    p_font = data_dir / "font_box.pixelart"
    p_base = data_dir / "base_box.pixelart"
    for p in (p_art, p_font, p_base):
        save_pixelart(work_file, str(p))

    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"path": str(p_art), "pool": "art_v4"},
        {"path": str(p_font), "pool": "fonts_ui"},
        {"path": str(p_base), "pool": "base"},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Save a small frozen UnifiedPaletteCNN Pass-1 teacher checkpoint.
    teacher_model = UnifiedPaletteCNN(base_channels=16, num_blocks=2)
    teacher_ckpt = tmp_path / "teacher.pth"
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": teacher_model.state_dict(),
            "config": {
                "model": {
                    "name": "unified_palette_cnn",
                    "in_channels": 3,
                    "out_channels": 3,
                    "head_type": "rgb",
                    "base_channels": 16,
                    "num_blocks": 2,
                },
                "dataset": {"input_size": 64, "target_size": 16},
            },
        },
        teacher_ckpt,
    )

    save_dir = tmp_path / "run_9a_v2"
    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(manifest),
            input_size=64,
            target_size=32,
            epoch_length=12,
            source_format="pixelart",
            art_v4_pool_prob=0.50,
            fonts_ui_pool_prob=0.10,
        ),
        dataloader=DataLoaderConfig(batch_size=4, num_workers=0, pin_memory=False),
        model=ModelConfig(
            name="selective_multiscale_refiner_cnn",
            base_channels=16,
            num_blocks=2,
        ),
        training=TrainingConfig(
            epochs=1,
            lr=2e-4,
            device="cpu",
            save_dir=str(save_dir),
            loss="selective_refiner_v2",
            seed=902,
            amp="off",
        ),
        degradation=DegradationConfig(enabled=True, profile="unified_art_v2"),
    )

    train_loop(cfg, init_from=teacher_ckpt)

    metrics_path = save_dir / "training_metrics.json"
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    teacher_strokes = metrics["teacher_strokes"]
    assert teacher_strokes.get("protected_openings_total", 0) > 0
    assert teacher_strokes.get("gap_events_total", 0) > 0
    sampled = metrics["epoch_history"][0]["sampled_strokes"]
    assert "patches_with_opening" in sampled
    comps = metrics["last_loss_components"]
    assert "gap_proposed_hit_rate" in comps
    assert "gap_committed_hit_rate" in comps
    assert "opening_false_edit_rate" in comps
