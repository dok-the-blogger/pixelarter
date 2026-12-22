"""Phase 2 tests: collinear openings, exterior background bleed, and unified_art_v4 wiring."""

from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image

from pixelarter.config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    DegradationConfig,
    ModelConfig,
    TrainingConfig,
)
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.pseudo_pixelart import (
    apply_background_bleed,
    apply_pseudo_pixelart_v4_defects,
)
from pixelarter.data.strokes import collinear_openings, protected_openings
from pixelarter.training.loop import _build_selective_teacher_cache
from pixelarter.training.teacher_cache import Pass1TeacherCache


def _make_eyebrow_scene() -> tuple[np.ndarray, np.ndarray]:
    """Build a 16x24 face patch with two dark eyebrows separated by a 3px shaded nose bridge."""
    arr = np.zeros((16, 24, 3), dtype=np.uint8)
    forehead = np.array([235, 195, 170], dtype=np.uint8)
    eyelid = np.array([185, 115, 95], dtype=np.uint8)
    brow = np.array([35, 22, 18], dtype=np.uint8)

    arr[:8, :] = forehead
    arr[8:, :] = eyelid
    # Nose bridge row y=7 has a gentle 3px skin shading ramp between the eyebrows.
    arr[7, 10] = np.array([220, 178, 154], dtype=np.uint8)
    arr[7, 11] = np.array([228, 186, 162], dtype=np.uint8)
    arr[7, 12] = np.array([220, 178, 154], dtype=np.uint8)
    # Left eyebrow x=5..9, right eyebrow x=13..17 at y=7.
    arr[7, 5:10] = brow
    arr[7, 13:18] = brow
    vis = np.ones((16, 24), dtype=bool)
    return arr, vis


def test_collinear_openings_allow_eyebrow_shaded_gap():
    arr, vis = _make_eyebrow_scene()

    # Classic protected_openings (include_collinear=False) misses shaded non-uniform side gaps.
    classic = list(protected_openings(arr, vis, include_collinear=False))
    assert classic == []

    # Collinear detector catches the exact 3px gap from (7, 9) to (7, 13).
    found = list(collinear_openings(arr, vis, lengths=(1, 2, 3, 4, 5)))
    assert len(found) == 1
    ev = found[0]
    assert (ev.y, ev.x, ev.dy, ev.dx, ev.length, ev.kind) == (7, 9, 0, 1, 3, "collinear")

    # protected_openings(..., include_collinear=True) surfaces it cleanly.
    extended = list(protected_openings(arr, vis, include_collinear=True))
    assert any(op.kind == "collinear" and op.length == 3 for op in extended)


def test_collinear_openings_deny_solid_blocks_low_contrast_and_duplicates():
    # 1. Solid ink block: no stroke tips -> 0 collinear openings.
    solid = np.full((16, 16, 3), 220, dtype=np.uint8)
    solid[4:12, 4:12] = np.array([30, 30, 30], dtype=np.uint8)
    vis = np.ones((16, 16), dtype=bool)
    assert list(collinear_openings(solid, vis)) == []

    # 2. Low-contrast subtle ramp (L1 < 28) -> 0 collinear openings.
    subtle = np.full((16, 20, 3), 120, dtype=np.uint8)
    subtle[7, 4:8] = np.array([124, 124, 124], dtype=np.uint8)
    subtle[7, 11:15] = np.array([124, 124, 124], dtype=np.uint8)
    assert list(collinear_openings(subtle, np.ones((16, 20), dtype=bool))) == []

    # 3. Classic flat dashed gap is not duplicated when include_collinear=True.
    flat = np.full((16, 24, 3), 240, dtype=np.uint8)
    flat[8, 4:8] = np.array([20, 20, 20], dtype=np.uint8)
    flat[8, 11:15] = np.array([20, 20, 20], dtype=np.uint8)
    combined = list(protected_openings(flat, np.ones((16, 24), dtype=bool), include_collinear=True))
    keys = [(op.y, op.x, op.dy, op.dx, op.length) for op in combined]
    assert len(keys) == len(set(keys))
    assert (8, 7, 0, 1, 3) in keys


def test_apply_background_bleed_allow_and_determinism():
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    sky = np.array([18, 28, 56], dtype=np.uint8)
    hair = np.array([236, 206, 174], dtype=np.uint8)
    arr[:, :] = sky
    arr[8:24, 8:24] = hair
    # Add an isolated 1px star dot in the sky that must remain locked.
    star = np.array([255, 250, 200], dtype=np.uint8)
    arr[3, 3] = star

    out1 = apply_background_bleed(arr, rng=np.random.default_rng(42))
    out2 = apply_background_bleed(arr, rng=np.random.default_rng(42))
    assert np.array_equal(out1, out2)

    # Foreground rim pixels inside [8:24, 8:24] must receive exterior sky bleed.
    fg_changed = np.any(out1[8:24, 8:24] != hair, axis=2)
    assert int(fg_changed.sum()) >= 3
    # Exterior sky far from foreground must remain unchanged, and 1px star must stay locked.
    assert np.array_equal(out1[0:6, 0:6], arr[0:6, 0:6])
    assert np.array_equal(out1[3, 3], star)


def test_apply_background_bleed_is_directional_bg_to_fg_only():
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    sky = np.array([18, 28, 56], dtype=np.uint8)
    hair = np.array([236, 206, 174], dtype=np.uint8)
    arr[:, :] = sky
    arr[8:24, 8:24] = hair

    fg_mask = np.zeros((32, 32), dtype=bool)
    fg_mask[8:24, 8:24] = True
    bg_mask = ~fg_mask

    for seed in range(20):
        out = apply_background_bleed(arr, rng=np.random.default_rng(seed))
        changed = np.any(out != arr, axis=2)
        # ALLOW: exterior sky bleeds into foreground rim pixels.
        assert int((changed & fg_mask).sum()) >= 3
        # DENY: foreground must never bleed in reverse into exterior sky.
        assert int((changed & bg_mask).sum()) == 0


def test_apply_background_bleed_deny_tiny_and_low_contrast():
    # Tiny canvas (<4x4) must never crash.
    tiny = np.full((3, 3, 3), 100, dtype=np.uint8)
    tiny[1, 1] = 240
    out_tiny = apply_background_bleed(tiny, rng=np.random.default_rng(7))
    assert np.array_equal(out_tiny, tiny)

    # Low-contrast boundary (L1 < 56) must remain unchanged.
    low = np.full((24, 24, 3), 120, dtype=np.uint8)
    low[6:18, 6:18] = np.array([132, 128, 125], dtype=np.uint8)
    out_low = apply_background_bleed(low, rng=np.random.default_rng(7))
    assert np.array_equal(out_low, low)


def test_unified_art_v4_pipeline_branches_and_tiny_canvas():
    cfg = DegradationConfig(enabled=True, profile="unified_art_v4")
    pipe = DegradationPipeline(cfg)
    assert pipe.uses_detail_oversampling() is True
    assert pipe.uses_reflect_mcu_context() is True

    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :] = np.array([20, 30, 60], dtype=np.uint8)
    arr[6:26, 6:26] = np.array([230, 195, 160], dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    random.seed(123)
    saw_clean = saw_degraded = saw_illust = False
    for _ in range(80):
        out, refine_mode, is_clean = pipe.apply_with_mode(img)
        assert out.size == img.size
        if is_clean:
            saw_clean = True
            assert refine_mode == 0.0
        elif refine_mode == 1.0:
            saw_illust = True
        else:
            saw_degraded = True
    assert saw_clean and saw_degraded and saw_illust

    # v4 craft defects and pipeline must safely handle 3x3 tiny canvases.
    tiny_img = Image.fromarray(np.full((3, 3, 3), 128, dtype=np.uint8), mode="RGB")
    assert apply_pseudo_pixelart_v4_defects(tiny_img).size == (3, 3)
    for _ in range(15):
        out_t, _, _ = pipe.apply_with_mode(tiny_img)
        assert out_t.size == (3, 3)


def test_teacher_cache_collinear_openings_wiring():
    teacher = torch.nn.Identity()

    def _cfg(profile: str) -> Config:
        return Config(
            dataset=DatasetConfig(data_dir=".", input_size=160, target_size=64),
            dataloader=DataLoaderConfig(batch_size=2, num_workers=0),
            model=ModelConfig(name="selective_multiscale_refiner_cnn"),
            training=TrainingConfig(epochs=1, loss="selective_refiner_v5", seed=7),
            degradation=DegradationConfig(enabled=True, profile=profile),
        )

    cache_v3 = _build_selective_teacher_cache(teacher, 64, 16, _cfg("unified_art_v3"), True)
    assert cache_v3.include_collinear_openings is False
    assert cache_v3.max_protected_openings == 24

    cache_v4 = _build_selective_teacher_cache(teacher, 64, 16, _cfg("unified_art_v4"), True)
    assert cache_v4.include_collinear_openings is True
    assert cache_v4.max_protected_openings == 36

    arr, vis = _make_eyebrow_scene()
    vis_u8 = vis.astype(np.uint8)
    assert cache_v3._sample_protected_openings(arr, vis_u8, None, visible_bool=vis) == ()
    sampled = cache_v4._sample_protected_openings(arr, vis_u8, None, visible_bool=vis)
    assert len(sampled) == 1
    assert sampled[0].kind == "collinear"
    assert cache_v4._stroke_stats["collinear_openings_total"] == 1
    assert isinstance(cache_v4, Pass1TeacherCache)
