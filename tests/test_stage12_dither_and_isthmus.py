from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pixelarter.config import Config, DegradationConfig, ModelConfig, load_config
from pixelarter.curator.ranking import (
    is_native_dither_candidate,
    is_strict_auto_candidate,
    plan,
)
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.pseudo_pixelart import (
    apply_false_bridge_split_defect,
    apply_pseudo_pixelart_v6_defects_with_masks,
    apply_ramp_to_dither_defect,
    compute_thin_silhouette_isthmus_mask,
)
from pixelarter.models.factory import build_model
from pixelarter.models.selective_refiner import SelectiveMultiScaleRefinerCNN, SelectiveRefinerLoss


def _make_curator_row(
    *,
    work_id: str,
    verdict: str = "review",
    reason: str = "mixed_pattern",
    native: bool = True,
    scale: int = 1,
    colors: int = 32,
    dither_ratio: float = 0.22,
    quality_score: float = 0.85,
) -> dict:
    return {
        "id": work_id,
        "work_id": work_id,
        "rating": None,
        "admission": "train",
        "author_id": f"author_{work_id}",
        "source": f"https://example.com/{work_id}",
        "source_url": f"https://example.com/{work_id}",
        "cluster": f"cl_{work_id}",
        "priority": quality_score * 100.0,
        "native": native,
        "scale": scale,
        "structure": {"verdict": verdict, "reason": reason},
        "metrics": {"colors": colors, "dither_ratio": dither_ratio},
        "source_family": "pixilart",
        "sha256": f"sha_{work_id}",
    }


def test_curator_native_dither_amnesty_allow_and_deny() -> None:
    for reason in ("mixed_pattern", "dense_dither", "hatching"):
        row = _make_curator_row(work_id=f"ok_{reason}", reason=reason)
        assert is_native_dither_candidate(row) is True
        assert is_strict_auto_candidate(row, allow_native_dither=False) is False
        assert is_strict_auto_candidate(row, allow_native_dither=True) is True

    # Reject non-dither review reasons, upscaled, non-native, high-color, or low-dither rows.
    denied_cases = [
        _make_curator_row(work_id="d_noise", reason="noise"),
        _make_curator_row(work_id="d_quant", reason="quantized"),
        _make_curator_row(work_id="d_scale2", scale=2),
        _make_curator_row(work_id="d_non_native", native=False),
        _make_curator_row(work_id="d_colors", colors=96),
        _make_curator_row(work_id="d_low_dither", dither_ratio=0.05),
        _make_curator_row(work_id="d_reject", verdict="reject"),
    ]
    for row in denied_cases:
        assert is_native_dither_candidate(row) is False, row["work_id"]
        assert is_strict_auto_candidate(row, allow_native_dither=True) is False, row["work_id"]

    # End-to-end plan() tags native dither rows as auto_native_dither only when enabled.
    rows_off = [
        _make_curator_row(work_id="ok_mix", reason="mixed_pattern"),
        _make_curator_row(work_id="d_quant", reason="quantized"),
    ]
    res_off = plan(
        [],
        rows_off,
        {"limit": 10, "auto_strict_pass": True, "allow_native_dither": False},
        {"reserved": []},
    )
    assert res_off.get("train", 0) == 0

    rows_on = [
        _make_curator_row(work_id="ok_mix", reason="mixed_pattern"),
        _make_curator_row(work_id="d_quant", reason="quantized"),
    ]
    res_on = plan(
        [],
        rows_on,
        {"limit": 10, "auto_strict_pass": True, "allow_native_dither": True},
        {"reserved": []},
    )
    assert res_on.get("train", 0) == 1
    selected = [r for r in rows_on if r.get("decision") == "train"]
    assert len(selected) == 1
    assert selected[0]["work_id"] == "ok_mix"
    assert selected[0]["selection_mode"] == "auto_native_dither"


def test_thin_silhouette_isthmus_mask_and_filter_blocks_wingtip_cutouts() -> None:
    # Build a synthetic canvas with uniform exterior sky and a thin 2px dark wing-tip spike
    # protruding from a thick body.
    sky = np.array([45, 65, 110], dtype=np.uint8)
    ink = np.array([15, 15, 20], dtype=np.uint8)
    arr = np.broadcast_to(sky, (48, 48, 3)).copy()
    # Thick body on left
    arr[12:36, 4:24] = ink
    # Thin 2px horizontal horn/wing-tip sticking out into sky (rows 22..23, cols 24..34)
    arr[22:24, 24:35] = ink

    isthmus = compute_thin_silhouette_isthmus_mask(arr)
    assert isthmus.shape == (48, 48)
    assert isthmus.dtype == np.bool_
    # The thin 2px spike is marked as isthmus; the deep interior of the thick body is not.
    assert isthmus[22:24, 26:33].sum() > 0
    assert isthmus[20:28, 10:18].sum() == 0

    # A 1px gap across the thin wingtip flanked by exterior sky must be blocked when
    # filter_thin_silhouette=True.
    arr_spike = np.broadcast_to(sky, (48, 48, 3)).copy()
    arr_spike[20:22, 10:36] = ink
    arr_spike[20:22, 22] = sky  # 1px exterior-sky notch in a thin 2px spike
    _, split_filtered = apply_false_bridge_split_defect(
        arr_spike, rng=np.random.default_rng(7), filter_thin_silhouette=True
    )
    assert int(split_filtered.sum()) == 0

    # Meanwhile, an interior skin gap between two thick dark regions (not exterior sky)
    # is still mined cleanly.
    skin = np.array([225, 195, 170], dtype=np.uint8)
    arr_interior = np.broadcast_to(sky, (48, 48, 3)).copy()
    arr_interior[6:42, 6:42] = skin
    arr_interior[18:24, 14:22] = ink
    arr_interior[18:24, 24:32] = ink  # 2px interior skin gap at cols 22..23
    _, split_interior = apply_false_bridge_split_defect(
        arr_interior, rng=np.random.default_rng(11), filter_thin_silhouette=True
    )
    assert int(split_interior.sum()) > 0


def test_ramp_to_dither_defect_and_unified_art_v6_masks() -> None:
    # Build a 48x48 patch containing a clean 2x2 checkerboard dither zone between two colors.
    c0 = np.array([40, 50, 90], dtype=np.uint8)
    c1 = np.array([140, 150, 210], dtype=np.uint8)
    arr = np.broadcast_to(c0, (48, 48, 3)).copy()
    yy, xx = np.indices((48, 48))
    dither_zone = (yy >= 10) & (yy < 38) & (xx >= 10) & (xx < 38)
    checker = ((yy + xx) % 2) == 1
    arr[dither_zone & checker] = c1

    corrupted, dither_mask = apply_ramp_to_dither_defect(arr, rng=np.random.default_rng(42))
    assert dither_mask.shape == (48, 48)
    assert int(dither_mask.sum()) > 0
    # Pixels outside dither_mask remain untouched.
    assert np.array_equal(corrupted[dither_mask == 0], arr[dither_mask == 0])
    # Inside dither_mask, pixels were flattened away from original checkerboard.
    assert not np.array_equal(corrupted[dither_mask > 0], arr[dither_mask > 0])

    # 5-tuple helper and DegradationPipeline unified_art_v6 return aligned masks.
    pil_img = Image.fromarray(arr, mode="RGB")
    out_img, bleed_m, split_m, dither_m, isthmus_m = apply_pseudo_pixelart_v6_defects_with_masks(
        pil_img
    )
    assert out_img.size == (48, 48)
    for m in (bleed_m, split_m, dither_m, isthmus_m):
        assert m.shape == (48, 48)

    pipe = DegradationPipeline(DegradationConfig(enabled=True, profile="unified_art_v6"))
    res = pipe.apply_with_stage12_masks(pil_img)
    assert len(res) == 7
    assert res[0].size == (48, 48)


def test_stage12_bit_exact_warmstart_from_stage11_and_grid_parity() -> None:
    torch.manual_seed(123)
    stage11 = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        region_aware_context=True,
        multiscale_region_context=True,
        exterior_bg_head=True,
    ).eval()
    stage12 = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        region_aware_context=True,
        multiscale_region_context=True,
        exterior_bg_head=True,
        grid_parity_input=True,
        dither_gate_head=True,
    ).eval()
    # Stage 11 state_dict must load with strict=True via backfill and be bit-exact at step 0.
    stage12.load_state_dict(stage11.state_dict(), strict=True)

    f_raw = torch.rand(2, 3, 32, 32)
    src = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        out11 = stage11(f_raw, source_rgb=src)
        out12 = stage12(f_raw, source_rgb=src)
    assert torch.equal(out11, out12)

    img = (np.random.default_rng(5).integers(0, 256, size=(40, 40, 3), dtype=np.uint8))
    c11 = stage11.infer_full_canvas(img, source_rgb=img, window=32, target=16, device="cpu")
    c12 = stage12.infer_full_canvas(img, source_rgb=img, window=32, target=16, device="cpu")
    assert np.array_equal(c11, c12)

    # Non-zero grid_parity_inject responds to (y_offset, x_offset) parity shift.
    assert stage12.grid_parity_inject is not None
    with torch.no_grad():
        stage12.grid_parity_inject.weight.fill_(0.25)
        _, logits_even, _ = stage12.forward_train_aux(
            f_raw[:1], source_rgb=src[:1], grid_origin=(0, 0)
        )
        _, logits_odd, _ = stage12.forward_train_aux(
            f_raw[:1], source_rgb=src[:1], grid_origin=(0, 1)
        )
    assert not torch.allclose(logits_even, logits_odd)


def test_stage12_loss_v7_gradients_and_dither_gate_inference() -> None:
    torch.manual_seed(77)
    model = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        region_aware_context=True,
        multiscale_region_context=True,
        exterior_bg_head=True,
        grid_parity_input=True,
        dither_gate_head=True,
    ).train()

    f_raw = torch.full((2, 3, 32, 32), 0.5)
    target = f_raw.clone()
    # Create a 2x2 checkerboard dither target in center
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    dither_zone = (yy >= 8) & (yy < 24) & (xx >= 8) & (xx < 24)
    checker = ((yy + xx) % 2) == 1
    target[:, :, dither_zone & checker] = 0.85
    target[:, :, dither_zone & (~checker)] = 0.15

    dither_mask = dither_zone.float().unsqueeze(0).unsqueeze(0).expand(2, 1, 32, 32)
    isthmus_mask = ((yy >= 2) & (yy < 6) & (xx >= 2) & (xx < 20)).float().unsqueeze(0).unsqueeze(
        0
    ).expand(2, 1, 32, 32)
    ext_bg_mask = (yy < 2).float().unsqueeze(0).unsqueeze(0).expand(2, 1, 32, 32)

    out, edit_logits, proposed_rgb, coarse_rgb, ext_bg_logits, dither_logits = (
        model.forward_train_aux(
            f_raw,
            source_rgb=f_raw,
            return_coarse=True,
            return_exterior_bg=True,
            return_dither_gate=True,
        )
    )
    assert dither_logits is not None
    criterion = SelectiveRefinerLoss.v7()
    loss, metrics = criterion(
        out,
        edit_logits,
        proposed_rgb,
        f_raw,
        target,
        coarse_rgb=coarse_rgb,
        exterior_bg_logits=ext_bg_logits,
        exterior_bg_mask=ext_bg_mask,
        dither_mask=dither_mask,
        isthmus_mask=isthmus_mask,
        dither_logits=dither_logits,
    )
    assert torch.isfinite(loss)
    assert "loss_gate_isthmus" in metrics
    assert "loss_dither_head" in metrics
    assert "loss_dither_checker" in metrics
    assert metrics["loss_dither_checker"] > 0.0

    loss.backward()
    assert model.grid_parity_inject is not None
    assert model.dither_gate_head is not None
    assert model.grid_parity_inject.weight.grad is not None
    assert float(model.grid_parity_inject.weight.grad.abs().sum().item()) > 0.0
    assert model.dither_gate_head[-1].weight.grad is not None
    assert float(model.dither_gate_head[-1].weight.grad.abs().sum().item()) > 0.0

    # Verify dither_gate_threshold inference path runs cleanly and respects exterior_bg_head.
    model.eval()
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    res = model.infer_full_canvas(
        img,
        source_rgb=img,
        window=32,
        target=16,
        device="cpu",
        gate_threshold=0.99,
        dither_gate_threshold=0.01,
    )
    assert res.shape == (32, 32, 3)


def test_stage12_train_yaml_loads_and_builds() -> None:
    cfg_path = Path("configs/selective_refiner_stage12_dither_v7_train.yaml")
    cfg = load_config(cfg_path)
    assert isinstance(cfg, Config)
    assert cfg.training.loss == "selective_refiner_v7"
    assert cfg.degradation.profile == "unified_art_v6"
    assert cfg.model.grid_parity_input is True
    assert cfg.model.dither_gate_head is True
    small = build_model(
        ModelConfig(
            name=cfg.model.name,
            base_channels=32,
            num_blocks=4,
            region_aware_context=cfg.model.region_aware_context,
            multiscale_region_context=cfg.model.multiscale_region_context,
            exterior_bg_head=cfg.model.exterior_bg_head,
            grid_parity_input=cfg.model.grid_parity_input,
            dither_gate_head=cfg.model.dither_gate_head,
        )
    )
    assert isinstance(small, SelectiveMultiScaleRefinerCNN)
    assert small.uses_grid_parity_input is True
    assert small.uses_dither_gate_head is True


def test_stage12_smoke_yaml_matches_train_architecture() -> None:
    train_cfg = load_config(Path("configs/selective_refiner_stage12_dither_v7_train.yaml"))
    smoke_cfg = load_config(Path("configs/selective_refiner_stage12_dither_v7_smoke.yaml"))
    assert smoke_cfg.model == train_cfg.model
    assert smoke_cfg.training.loss == train_cfg.training.loss == "selective_refiner_v7"
    assert smoke_cfg.degradation.profile == train_cfg.degradation.profile == "unified_art_v6"
    assert smoke_cfg.training.epochs == 1
    assert smoke_cfg.dataset.epoch_length == 320
    assert smoke_cfg.dataloader.batch_size == 16
    assert smoke_cfg.dataloader.num_workers == 0


def test_teacher_cache_render_source_v5_returns_9_tuple_with_stage12_masks() -> None:
    import numpy as np

    from pixelarter.training.teacher_cache import Pass1TeacherCache

    class _StubDegrader:
        def apply_with_stage12_masks(self, img: Image.Image):
            h, w = img.height, img.width
            bleed = np.zeros((h, w), dtype=bool)
            split = np.zeros((h, w), dtype=bool)
            dither = np.zeros((h, w), dtype=bool)
            isthmus = np.zeros((h, w), dtype=bool)
            dither[2:6, 2:6] = True
            isthmus[1, 1:5] = True
            return img, 1.0, False, bleed, split, dither, isthmus

    cache = Pass1TeacherCache.__new__(Pass1TeacherCache)
    cache.clean_teacher_prob = 0.0
    cache.degrader = _StubDegrader()
    cache._rng = np.random.default_rng(123)
    cache._stroke_stats = {
        "clean_works": 0,
        "pure_clean_works": 0,
        "degraded_works": 0,
        "smooth_mode_works": 0,
    }
    cache._maybe_inject_stroke_gaps = lambda clean, vis, src, **kw: (src, ())
    cache._maybe_inject_arc_gaps = lambda clean, vis, src, **kw: (src, ())
    cache._occupied_gap_mask = lambda shape, gaps, arcs: None

    clean_u8 = np.zeros((16, 16, 3), dtype=np.uint8)
    visible_u8 = np.full((16, 16), 255, dtype=np.uint8)
    res = cache._render_source_v5(clean_u8, visible_u8, None, None, None)
    assert len(res) == 9
    _, _, _, refine_mode, is_clean, bleed_u8, split_u8, dither_u8, isthmus_u8 = res
    assert refine_mode == 1.0
    assert is_clean is False
    assert bleed_u8 is not None and bleed_u8.dtype == np.uint8
    assert split_u8 is not None and split_u8.dtype == np.uint8
    assert dither_u8 is not None and dither_u8.dtype == np.uint8 and int(dither_u8.sum()) == 16
    assert isthmus_u8 is not None and isthmus_u8.dtype == np.uint8 and int(isthmus_u8.sum()) == 4
