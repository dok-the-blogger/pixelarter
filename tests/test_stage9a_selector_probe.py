"""Unit tests for Stage 9A selector & proposal diagnostic probe."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pixelarter.lab.cache import RawPredKey
from pixelarter.lab.registry import ModelEntry, ModelRegistry, sha256_file
from pixelarter.lab.runner import LabRunner
from pixelarter.models.selective_refiner import (
    SelectiveMultiScaleRefinerCNN,
    hysteresis_gate_mask,
)
from pixelarter.models.unified_palette import UnifiedPaletteCNN


def _save_model(path: Path, model: torch.nn.Module) -> str:
    torch.save({"model_state_dict": model.state_dict()}, path)
    return sha256_file(path)


def _make_synthetic_work(work_id: str) -> dict:
    # 32x32 image with a crisp horizontal 1px line of length 12 so strokes-v1 can punch 3..5 px gaps.
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[:, :, :3] = (220, 220, 220)
    rgba[:, :, 3] = 255
    rgba[16, 6:26, :3] = (20, 20, 20)
    rgba[8, 6:26, :3] = (20, 20, 20)
    # Also add a natural 3px opening on row 24.
    rgba[24, 6:12, :3] = (20, 20, 20)
    rgba[24, 15:21, :3] = (20, 20, 20)
    jpeg_input = rgba[:, :, :3].copy()
    jpeg_input[2:6, 2:6] = (180, 180, 180)
    palette = np.array([[220, 220, 220], [20, 20, 20]], dtype=np.uint8)
    return {
        "id": work_id,
        "title": work_id,
        "artist": "test",
        "target_rgba": rgba,
        "palette_rgb": palette,
        "inputs": {"clean": rgba[:, :, :3].copy(), "jpeg_q75": jpeg_input},
    }


def test_infer_full_canvas_aux_matches_infer_full_canvas() -> None:
    torch.manual_seed(0)
    model = SelectiveMultiScaleRefinerCNN(base_channels=16, num_blocks=2, init_gate_bias=0.0).eval()
    f_raw = np.full((32, 32, 3), 120, dtype=np.uint8)
    src = f_raw.copy()
    src[10:15, 10:15] = 200
    vis = np.ones((32, 32), dtype=bool)

    out_direct = model.infer_full_canvas(f_raw, source_rgb=src, visible_mask=vis, window=32, target=16)
    out_aux, prob, prop = model.infer_full_canvas_aux(
        f_raw, source_rgb=src, visible_mask=vis, window=32, target=16
    )
    assert np.array_equal(out_direct, out_aux)
    assert prob.shape == (32, 32) and prob.dtype == np.float32
    assert float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
    assert prop.shape == (32, 32, 3) and prop.dtype == np.uint8


def test_selector_probe_via_lab_runner_publish(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(1)
    base_model = UnifiedPaletteCNN(base_channels=16, num_blocks=2).eval()
    pass2_model = SelectiveMultiScaleRefinerCNN(
        base_channels=16, num_blocks=2, init_gate_bias=-2.0
    ).eval()

    base_path = tmp_path / "base.pth"
    pass2_path = tmp_path / "pass2.pth"
    base_sha = _save_model(base_path, base_model)
    pass2_sha = _save_model(pass2_path, pass2_model)

    suite_path = tmp_path / "paired_suite.json"
    suite_path.write_text("{}", encoding="utf-8")
    synthetic_works = [_make_synthetic_work("w1")]
    monkeypatch.setattr(
        "pixelarter.lab.selector_probe.load_paired_suite",
        lambda _path: ("calib_art", "0" * 64, synthetic_works),
    )

    lab_dir = tmp_path / "lab-probe"
    lab_dir.mkdir()
    reg = ModelRegistry(
        models=[
            ModelEntry(
                alias="base-f",
                job_id="base-job",
                role="champion",
                weights_path=str(base_path),
                weights_sha256=base_sha,
                architecture="unified_palette_cnn",
                base_channels=16,
                num_blocks=2,
                input_size=32,
                target_size=16,
                polish_strength=1.0,
            ),
            ModelEntry(
                alias="pass2-9a",
                job_id="pass2-job",
                role="challenger",
                weights_path=str(pass2_path),
                weights_sha256=pass2_sha,
                architecture="selective_multiscale_refiner_cnn",
                base_channels=16,
                num_blocks=2,
                input_size=32,
                target_size=16,
                polish_strength=1.0,
                base_model_alias="base-f",
            ),
        ],
        default_a="base-f",
        default_b="pass2-9a",
    )
    reg.save(lab_dir / "models.json")
    (lab_dir / "selector_probe.json").write_text(
        json.dumps(
            {
                "version": 1,
                "model_alias": "pass2-9a",
                "base_model_alias": "base-f",
                "thresholds": [0.0, 0.1, 0.5],
                "include_jpeg_cases": True,
                "probe_only": True,
                "suites": [{"name": "synthetic", "paired_suite": str(suite_path)}],
            }
        ),
        encoding="utf-8",
    )

    runner = LabRunner(lab_dir, device="cpu", batch_size=4)
    runner.publish(reg)

    result_path = lab_dir / "selector_probe_result.json"
    assert result_path.is_file()
    digest = json.loads((lab_dir / "ai_digest.json").read_text(encoding="utf-8"))
    probe = digest["selector_probe"]
    assert probe["metric_set"] == "stage9a-selector-probe-v1"
    assert len(probe["suites"]) == 1
    suite = probe["suites"][0]
    assert suite["name"] == "synthetic"
    assert suite["edit_prob"]["clean_f_correct"]["count"] > 0
    assert suite["edit_prob"]["jpeg_f_correct"]["count"] + suite["edit_prob"]["jpeg_f_error"]["count"] > 0
    assert set(suite["threshold_sweep"].keys()) == {"0", "0.1", "0.5"}
    assert (lab_dir / "index.html").is_file()
    assert (lab_dir / "lab-data.js").is_file()


def test_hysteresis_gate_mask_bridging_suppression_and_cap() -> None:
    prob = np.zeros((7, 7), dtype=np.float32)
    # 8-connected diagonal 3px bridge: one high seed + two medium pixels.
    prob[1, 1] = 0.96
    prob[2, 2] = 0.60
    prob[3, 3] = 0.55
    # Unseeded low-prob island (should be suppressed).
    prob[5, 1] = 0.85
    prob[5, 2] = 0.80

    vis = np.ones((7, 7), dtype=bool)
    mask8 = hysteresis_gate_mask(prob, vis, low_threshold=0.50, high_threshold=0.95, connectivity=8)
    expected8 = np.zeros((7, 7), dtype=bool)
    expected8[1, 1] = expected8[2, 2] = expected8[3, 3] = True
    assert np.array_equal(mask8, expected8)

    # 4-connected does not cross diagonal neighbors.
    mask4 = hysteresis_gate_mask(prob, vis, low_threshold=0.50, high_threshold=0.95, connectivity=4)
    expected4 = np.zeros((7, 7), dtype=bool)
    expected4[1, 1] = True
    assert np.array_equal(mask4, expected4)

    # Oversized component (> max_component_pixels=2) falls back to seed_mask pixels only.
    mask_capped = hysteresis_gate_mask(
        prob, vis, low_threshold=0.50, high_threshold=0.95, max_component_pixels=2
    )
    assert np.array_equal(mask_capped, expected4)

    # Monotonicity: seed <= hyst <= low.
    seed = (prob >= 0.95) & vis
    low = (prob >= 0.50) & vis
    assert np.all(seed <= mask8) and np.all(mask8 <= low)
    assert np.all(seed <= mask_capped) and np.all(mask_capped <= low)

    # Invisible pixel blocks growth.
    vis_cut = vis.copy()
    vis_cut[2, 2] = False
    mask_cut = hysteresis_gate_mask(prob, vis_cut, low_threshold=0.50, high_threshold=0.95)
    assert np.array_equal(mask_cut, expected4)

    # Backward compatibility: high=None or high<=low equals single-threshold mask.
    assert np.array_equal(hysteresis_gate_mask(prob, vis, 0.50, None), low)
    assert np.array_equal(hysteresis_gate_mask(prob, vis, 0.50, 0.50), low)


def test_registry_and_cache_key_hysteresis_isolation() -> None:
    base_entry = ModelEntry(
        alias="m1",
        job_id="j1",
        role="candidate",
        architecture="selective_multiscale_refiner_cnn",
        base_channels=16,
        num_blocks=2,
    )
    assert "gate_high_threshold" not in base_entry.to_dict()
    hyst_entry = ModelEntry.from_dict(
        {
            **base_entry.to_dict(),
            "gate_threshold": 0.5,
            "gate_high_threshold": 0.95,
            "gate_max_component_pixels": 24,
        }
    )
    assert hyst_entry.gate_threshold == 0.5
    assert hyst_entry.gate_high_threshold == 0.95
    assert hyst_entry.gate_max_component_pixels == 24

    k_plain = RawPredKey("w", "i", 32, 32, 32, 16)
    k_hyst = RawPredKey(
        "w", "i", 32, 32, 32, 16, gate_threshold=0.5, gate_high_threshold=0.95, gate_max_component_pixels=24
    )
    k_hyst2 = RawPredKey(
        "w", "i", 32, 32, 32, 16, gate_threshold=0.5, gate_high_threshold=0.95, gate_max_component_pixels=12
    )
    assert k_plain.digest != k_hyst.digest
    assert k_hyst.digest != k_hyst2.digest


def test_selector_probe_hysteresis_grid_end_to_end(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(2)
    base_model = UnifiedPaletteCNN(base_channels=16, num_blocks=2).eval()
    pass2_model = SelectiveMultiScaleRefinerCNN(
        base_channels=16, num_blocks=2, init_gate_bias=0.0
    ).eval()

    base_path = tmp_path / "base.pth"
    pass2_path = tmp_path / "pass2.pth"
    base_sha = _save_model(base_path, base_model)
    pass2_sha = _save_model(pass2_path, pass2_model)

    suite_path = tmp_path / "paired_suite.json"
    suite_path.write_text("{}", encoding="utf-8")
    synthetic_works = [_make_synthetic_work("w1")]
    monkeypatch.setattr(
        "pixelarter.lab.selector_probe.load_paired_suite",
        lambda _path: ("calib_art", "0" * 64, synthetic_works),
    )

    lab_dir = tmp_path / "lab-probe-hyst"
    lab_dir.mkdir()
    reg = ModelRegistry(
        models=[
            ModelEntry(
                alias="base-f",
                job_id="base-job",
                role="champion",
                weights_path=str(base_path),
                weights_sha256=base_sha,
                architecture="unified_palette_cnn",
                base_channels=16,
                num_blocks=2,
                input_size=32,
                target_size=16,
                polish_strength=1.0,
            ),
            ModelEntry(
                alias="pass2-9a",
                job_id="pass2-job",
                role="candidate",
                weights_path=str(pass2_path),
                weights_sha256=pass2_sha,
                architecture="selective_multiscale_refiner_cnn",
                base_channels=16,
                num_blocks=2,
                input_size=32,
                target_size=16,
                polish_strength=1.0,
                base_model_alias="base-f",
            ),
        ],
        default_a="base-f",
        default_b="pass2-9a",
    )
    reg.save(lab_dir / "models.json")
    (lab_dir / "selector_probe.json").write_text(
        json.dumps(
            {
                "version": 1,
                "model_alias": "pass2-9a",
                "base_model_alias": "base-f",
                "thresholds": [0.5, 0.9],
                "hysteresis_grid": [
                    {"name": "h0.9_l0.5_c24", "high": 0.9, "low": 0.5, "max_component_pixels": 24},
                    {"name": "h0.9_l0.5_uncapped", "high": 0.9, "low": 0.5},
                ],
                "include_jpeg_cases": True,
                "probe_only": True,
                "suites": [{"name": "synthetic", "paired_suite": str(suite_path)}],
            }
        ),
        encoding="utf-8",
    )

    runner = LabRunner(lab_dir, device="cpu", batch_size=4)
    runner.publish(reg)

    probe = json.loads((lab_dir / "selector_probe_result.json").read_text(encoding="utf-8"))
    assert len(probe["hysteresis_grid"]) == 2
    suite = probe["suites"][0]
    assert set(suite["hysteresis_sweep"].keys()) == {"h0.9_l0.5_c24", "h0.9_l0.5_uncapped"}
    for h_entry in suite["hysteresis_sweep"].values():
        assert set(h_entry.keys()) == {"long_gaps", "short_gaps", "openings", "clean", "jpeg"}
