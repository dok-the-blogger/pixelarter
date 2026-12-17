"""Tests for Stage 9D arc-aware & free-tip-safe selective refiner."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from pixelarter.config import DegradationConfig, load_config
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.indexed import _build_selective_stroke_masks
from pixelarter.data.strokes import (
    ArcStroke,
    Stroke,
    arc_candidates,
    corrupt_arcs,
    protected_line_tips,
)
from pixelarter.lab.selector_probe import _score_arc_gaps, _score_clean_arcs, _score_line_tips
from pixelarter.models.selective_refiner import SelectiveRefinerLoss


def _blank_canvas(h: int = 24, w: int = 24, bg=(240, 240, 240)) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((h, w, 3), bg, dtype=np.uint8)
    vis = np.ones((h, w), dtype=bool)
    return rgb, vis


def test_protected_line_tips_detects_free_endpoint_and_ignores_gap():
    rgb, vis = _blank_canvas(20, 24)
    ink = (20, 20, 20)
    # Free horizontal stroke ending at (10, 8) pointing right into open background.
    for x in range(4, 9):
        rgb[10, x] = ink
    tips = list(protected_line_tips(rgb, vis, length=3))
    right_tips = [t for t in tips if t.y == 10 and t.x == 8 and t.dy == 0 and t.dx == 1]
    assert len(right_tips) == 1
    assert right_tips[0].kind == "line_tip"
    assert right_tips[0].path()[1:-1] == [(10, 9), (10, 10), (10, 11)]

    # Place an opposing anchor 2px ahead -> no longer a free line tip!
    rgb[10, 11] = ink
    tips_after = [
        t
        for t in protected_line_tips(rgb, vis, length=3)
        if t.y == 10 and t.x == 8 and t.dy == 0 and t.dx == 1
    ]
    assert tips_after == []


def test_arc_candidates_and_corrupt_arcs_preserve_chord_and_anchors():
    rgb, vis = _blank_canvas(24, 24)
    ink = (15, 25, 40)
    # Build a 1px arch of length 2: anchors at (10, 6) and (10, 9), apex at (9, 7) and (9, 8).
    rgb[11, 5] = ink
    rgb[10, 6] = ink
    rgb[9, 7] = ink
    rgb[9, 8] = ink
    rgb[10, 9] = ink
    rgb[11, 10] = ink

    arcs = list(arc_candidates(rgb, vis, lengths=(1, 2, 3)))
    matching = [a for a in arcs if a.anchor_a == (10, 6) and a.anchor_b == (10, 9)]
    assert len(matching) == 1
    arc = matching[0]
    assert arc.arc_path == ((9, 7), (9, 8))
    assert arc.chord_path == ((10, 7), (10, 8))
    assert arc.outer_path == ((8, 7), (8, 8))

    rng = np.random.default_rng(12345)
    corrupted, events = corrupt_arcs(rgb, vis, rng=rng, limit=4, lengths=(1, 2, 3))
    assert len(events) >= 1
    ev = events[0]
    assert np.array_equal(corrupted[ev.anchor_a], rgb[ev.anchor_a])
    assert np.array_equal(corrupted[ev.anchor_b], rgb[ev.anchor_b])
    for pt in ev.chord_path:
        assert np.array_equal(corrupted[pt], rgb[pt])
    assert any(not np.array_equal(corrupted[pt], rgb[pt]) for pt in ev.arc_path)


def test_unified_art_v3_profile_and_stage9d_yaml():
    cfg = load_config("configs/selective_refiner_stage9d_train.yaml")
    assert cfg.training.loss == "selective_refiner_v4"
    assert cfg.degradation.profile == "unified_art_v3"
    assert cfg.model.base_channels == 160
    assert cfg.model.num_blocks == 16
    assert cfg.training.epochs == 48

    pipe = DegradationPipeline(DegradationConfig(enabled=True, profile="unified_art_v3"))
    assert pipe.uses_detail_oversampling()
    assert pipe.uses_reflect_mcu_context()
    assert pipe.sparse_replacement_prob() == 0.03

    rgb, _ = _blank_canvas(32, 32, bg=(220, 220, 230))
    rgb[8:24, 15:17] = (30, 40, 80)
    img = Image.fromarray(rgb, mode="RGB")
    out = pipe._smooth_illustration_round_trip(img)
    assert out.size == img.size
    assert out.mode == "RGB"
    # Full apply should always return same size RGB.
    for _ in range(10):
        deg = pipe.apply(img)
        assert deg.size == img.size


def test_selective_refiner_v4_loss_penalizes_chord_and_tip_false_gates_and_keeps_v3_parity():
    torch.manual_seed(7)
    b, h, w = 1, 16, 16
    target = torch.full((b, 3, h, w), 0.9)
    f_raw = target.clone()
    proposed = torch.full((b, 3, h, w), 0.1)
    composed = f_raw.clone().requires_grad_(True)
    logits = torch.full((b, 1, h, w), -4.0, requires_grad=True)
    chord_mask = torch.zeros((b, 1, h, w))
    tip_mask = torch.zeros((b, 1, h, w))
    chord_mask[0, 0, 5, 5:7] = 1.0
    tip_mask[0, 0, 10, 10:13] = 1.0

    # v3 backward parity: chord_mask and tip_mask have zero effect when weights are 0.
    loss_v3 = SelectiveRefinerLoss.v3()
    val_v3_a, _ = loss_v3(composed, logits, proposed, f_raw, target)
    val_v3_b, _ = loss_v3(
        composed, logits, proposed, f_raw, target, chord_mask=chord_mask, tip_mask=tip_mask
    )
    assert torch.allclose(val_v3_a, val_v3_b)

    # v4 penalizes high logits on chord_mask and tip_mask.
    loss_v4 = SelectiveRefinerLoss.v4()
    logits_bad = logits.detach().clone()
    logits_bad[0, 0, 5, 5:7] = 2.0
    logits_bad[0, 0, 10, 10:13] = 2.0
    logits_bad.requires_grad_(True)

    val_good, m_good = loss_v4(
        composed, logits, proposed, f_raw, target, chord_mask=chord_mask, tip_mask=tip_mask
    )
    val_bad, m_bad = loss_v4(
        composed, logits_bad, proposed, f_raw, target, chord_mask=chord_mask, tip_mask=tip_mask
    )
    assert val_bad.item() > val_good.item()
    assert m_bad["chord_false_edit_rate"] == 1.0
    assert m_bad["tip_false_edit_rate"] == 1.0
    assert m_good["chord_false_edit_rate"] == 0.0
    assert m_good["tip_false_edit_rate"] == 0.0
    val_bad.backward()
    assert logits_bad.grad is not None
    assert float(logits_bad.grad[0, 0, 5, 5].item()) > 0.0
    assert float(logits_bad.grad[0, 0, 10, 10].item()) > 0.0


def test_build_selective_stroke_masks_and_selector_probe_scorers():
    arc = ArcStroke(
        anchor_a=(5, 4),
        anchor_b=(5, 7),
        arc_path=((4, 5), (4, 6)),
        chord_path=((5, 5), (5, 6)),
        outer_path=((3, 5), (3, 6)),
    )
    tip = Stroke(y=10, x=4, dy=0, dx=1, length=3, kind="line_tip")
    ys = np.arange(16)
    xs = np.arange(16)
    yv = np.ones(16, dtype=bool)
    xv = np.ones(16, dtype=bool)

    gap_m, open_m, chord_m, tip_m = _build_selective_stroke_masks(
        (), (), ys, xs, yv, xv, arc_gaps=(arc,), line_tips=(tip,)
    )
    assert gap_m[0, 4, 5] == 1.0 and gap_m[0, 4, 6] == 1.0
    assert chord_m[0, 5, 5] == 1.0 and chord_m[0, 5, 6] == 1.0
    assert tip_m[0, 10, 5] == 1.0 and tip_m[0, 10, 7] == 1.0
    assert open_m[0, 5, 4] == 1.0 and open_m[0, 5, 7] == 1.0

    # Scorer checks
    truth, _ = _blank_canvas(16, 16)
    ink = (10, 10, 10)
    for pt in arc.all_points():
        truth[pt] = ink
    truth[10, 3] = ink
    truth[10, 4] = ink

    # Chord shortcut prediction: replaces chord with ink, leaves apex as bg.
    pred_shortcut = truth.copy()
    for pt in arc.arc_path:
        pred_shortcut[pt] = (240, 240, 240)
    for pt in arc.chord_path:
        pred_shortcut[pt] = ink
    pred_shortcut[10, 5] = ink  # extends tip by 1px

    c_arc_gap = _score_arc_gaps(truth, pred_shortcut, [arc])
    assert c_arc_gap["chord_shortcut"] == 1 and c_arc_gap["arc_whole"] == 0
    c_clean_arc = _score_clean_arcs(truth, pred_shortcut, [arc])
    assert c_clean_arc["flattened"] == 1 and c_clean_arc["intact"] == 0
    c_tip = _score_line_tips(truth, pred_shortcut, [tip])
    assert c_tip["tip_extended_events"] == 1 and c_tip["changed_pixels"] == 1
