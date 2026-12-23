"""Unit and integration CPU tests for Pixelarter's dok_model_runner/v1 adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from pixelarter.dok_runner import (
    CONTROL_DIR_ENV,
    JOB_SPEC_ENV,
    OUT_DIR_ENV,
    build_eval_scorecard,
    export_split_manifest,
    main,
    run_preflight,
    run_train_from_job_spec,
    sha256_file,
    validate_job_spec_files,
)
from pixelarter.training.loop import _resolve_ack_dir, _wait_for_epoch_ack

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_tiny_config(path: Path, save_dir: Path) -> Path:
    cfg = {
        "model": {
            "name": "residual_cnn",
            "in_channels": 3,
            "out_channels": 3,
            "base_channels": 8,
            "num_blocks": 1,
            "head_type": "rgb",
        },
        "dataset": {
            "data_dir": str(save_dir / "data"),
            "input_size": 16,
            "target_size": 16,
        },
        "dataloader": {
            "batch_size": 2,
            "num_workers": 0,
        },
        "training": {
            "epochs": 2,
            "lr": 1e-4,
            "save_dir": str(save_dir),
            "device": "cpu",
        },
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    return path


def test_dok_runner_manifest_contract() -> None:
    manifest_path = REPO_ROOT / "dok-runner.json"
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "dok_model_runner/v1"
    assert data["project"] == "pixelarter"
    assert data["entrypoint"] == ["python", "-m", "pixelarter.dok_runner"]
    assert set(data["actions"].keys()) == {"preflight", "train", "eval", "export_split_manifest"}
    assert {"train_dataset", "eval_dataset", "teacher", "init", "resume_state"}.issubset(
        data["input_slots"].keys()
    )
    assert {
        "preflight_receipt",
        "eval_scorecard",
        "generations",
        "milestones",
        "report_bundle",
    }.issubset(data["output_artifacts"].keys())


def test_preflight_writes_valid_receipt_and_verifies_resume(tmp_path: Path) -> None:
    cfg_path = _write_tiny_config(tmp_path / "tiny.yaml", tmp_path / "run")
    out_dir = tmp_path / "out"
    receipt = run_preflight(config_path=cfg_path, out_dir=out_dir, device="cpu", verify_resume=True)

    receipt_file = out_dir / "preflight_receipt.json"
    assert receipt_file.is_file()
    assert receipt["schema_version"] == "dok_preflight_receipt/v1"
    assert receipt["config_sha256"] == sha256_file(cfg_path)
    assert receipt["parameter_count"] > 0
    assert receipt["expected_artifact_bytes"] > 0
    assert receipt["resume_verified"] is True
    assert receipt["resume_max_abs_diff"] == 0.0
    assert receipt["gpu_profile"]["vram_peak_mib"] == 0.0
    assert receipt["gpu_profile"]["unit_seconds"] >= 0.0


def test_job_spec_allow_and_deny_sha256_verification(tmp_path: Path) -> None:
    cfg_path = _write_tiny_config(tmp_path / "stage10.yaml", tmp_path / "run")
    teacher_path = tmp_path / "teacher.pth"
    teacher_path.write_bytes(b"fake-teacher-weights")
    init_path = tmp_path / "init.pth"
    init_path.write_bytes(b"fake-init-weights")

    good_spec = {
        "schema_version": "dok_job_spec/v1",
        "preflight_id": "pf-001",
        "project": "pixelarter",
        "action": "train",
        "code_repo": "dok-the-blogger/pixelarter",
        "code_sha": "0c4bcdb3",
        "config_path": str(cfg_path),
        "config_sha256": sha256_file(cfg_path),
        "max_train_seconds": 120.0,
        "inputs": {
            "teacher": {
                "kind": "model",
                "ref_id": "m-teacher",
                "path": str(teacher_path),
                "sha256": sha256_file(teacher_path),
            },
            "init": {
                "kind": "model",
                "ref_id": "m-init",
                "path": str(init_path),
                "sha256": sha256_file(init_path),
            },
        },
    }

    # ALLOW: matching config_sha256 & input sha256
    assert validate_job_spec_files(good_spec) == cfg_path

    # DENY: mismatched config_sha256
    bad_cfg_spec = {**good_spec, "config_sha256": "0" * 64}
    with pytest.raises(ValueError, match="config_sha256 mismatch"):
        validate_job_spec_files(bad_cfg_spec)

    # DENY: mismatched input slot sha256
    bad_input_spec = {
        **good_spec,
        "inputs": {
            **good_spec["inputs"],
            "teacher": {**good_spec["inputs"]["teacher"], "sha256": "f" * 64},
        },
    }
    with pytest.raises(ValueError, match="sha256 mismatch"):
        validate_job_spec_files(bad_input_spec)


def test_train_from_job_spec_env_and_control_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = _write_tiny_config(tmp_path / "stage10.yaml", tmp_path / "orig_run")
    teacher_path = tmp_path / "teacher.pth"
    teacher_path.write_bytes(b"teacher-bytes")
    out_dir = tmp_path / "dok_out"
    control_dir = tmp_path / "dok_ctrl"

    spec = {
        "schema_version": "dok_job_spec/v1",
        "preflight_id": "pf-train-1",
        "project": "pixelarter",
        "action": "train",
        "code_repo": "dok-the-blogger/pixelarter",
        "code_sha": "0c4bcdb3",
        "config_path": str(cfg_path),
        "config_sha256": sha256_file(cfg_path),
        "max_train_seconds": 300.0,
        "inputs": {
            "teacher": {
                "kind": "model",
                "ref_id": "m-teacher",
                "path": str(teacher_path),
                "sha256": sha256_file(teacher_path),
            }
        },
    }
    spec_file = tmp_path / "job_spec.json"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")

    captured: dict = {}

    def fake_train(config, **kwargs):
        captured["save_dir"] = config.training.save_dir
        captured["teacher_from"] = kwargs.get("teacher_from")
        captured["max_train_seconds"] = kwargs.get("max_train_seconds")
        captured["resolved_ack_dir"] = _resolve_ack_dir()

    monkeypatch.delenv("PIXELARTER_EPOCH_ACK_DIR", raising=False)
    monkeypatch.setenv(JOB_SPEC_ENV, str(spec_file))
    monkeypatch.setenv(OUT_DIR_ENV, str(out_dir))
    monkeypatch.setenv(CONTROL_DIR_ENV, str(control_dir))

    res = run_train_from_job_spec(
        job_spec_path=spec_file,
        out_dir=out_dir,
        control_dir=control_dir,
        train_fn=fake_train,
    )
    assert res["status"] == "completed"
    assert Path(captured["save_dir"]) == out_dir
    assert captured["teacher_from"] == teacher_path
    assert captured["max_train_seconds"] == 300.0
    assert captured["resolved_ack_dir"] == control_dir

    # Verify universal ack_XXXX.json lockstep file works in _wait_for_epoch_ack
    (control_dir / "ack_0001.json").write_text(
        json.dumps({"epochs_completed": 1, "model_file_sha256": "abc123"}),
        encoding="utf-8",
    )
    _wait_for_epoch_ack(
        ack_dir=control_dir,
        save_dir=out_dir,
        epochs_completed=1,
        expected_model_sha256="abc123",
        sigterm_received=lambda: False,
    )

    # Verify stop.json also unblocks _wait_for_epoch_ack cleanly
    (control_dir / "stop.json").write_text(
        json.dumps({"stop": True, "reason": "budget_reached"}),
        encoding="utf-8",
    )
    _wait_for_epoch_ack(
        ack_dir=control_dir,
        save_dir=out_dir,
        epochs_completed=2,
        expected_model_sha256="never-acked",
        sigterm_received=lambda: False,
    )


def test_eval_scorecard_compact_excludes_lab_data_js(tmp_path: Path) -> None:
    lab_dir = tmp_path / "lab"
    lab_dir.mkdir()
    (lab_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    (lab_dir / "lab-data.js").write_text("window.LAB_DATA={};", encoding="utf-8")
    (lab_dir / "ai_digest.json").write_text(
        json.dumps(
            {
                "calib43": {"restoration": 0.91, "preservation": 0.98},
                "quasi": {"restoration": 0.87},
                "art": {"boundary_f1": 0.93},
                "strokes-v1": {"join_rate": 0.02},
                "wild": {"idempotency_l1": 0.004},
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval_out"
    scorecard = build_eval_scorecard(
        out_dir=out_dir,
        model_id="m-stage10",
        model_alias="stage10-e24",
        eval_dataset_id="ds-calib43",
        lab_dir=lab_dir,
        gates_spec=[
            {"metric": "calib43.restoration", "op": ">=", "threshold": 0.85},
            {"metric": "strokes-v1.join_rate", "op": "<=", "threshold": 0.05},
        ],
        device="cpu",
        batch_size=16,
        precision="fp32",
        code_sha="0c4bcdb3",
    )
    assert (out_dir / "eval_scorecard.json").is_file()
    assert scorecard["schema_version"] == "dok_eval_scorecard/v1"
    assert "lab-data.js" not in scorecard["report_bundle_files"]
    assert "index.html" in scorecard["report_bundle_files"]
    assert all(g["passed"] for g in scorecard["gates"])
    assert scorecard["reproducibility"]["code_sha"] == "0c4bcdb3"
    assert scorecard["metrics"]["calib43.restoration"] == pytest.approx(0.91)


def test_export_split_manifest_from_curator_jsonl_and_cli(tmp_path: Path) -> None:
    art_dir = tmp_path / "works"
    art_dir.mkdir()
    img_a = art_dir / "hero.pixelart"
    img_a.write_bytes(b"pixelart-binary-a")
    jsonl = art_dir / "manifest.jsonl"
    jsonl.write_text(
        json.dumps(
            {
                "path": "hero.pixelart",
                "artist": "crasher",
                "source_group": "game:turrican",
                "dhash": "ff00aa11",
                "pool": "train_v5",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_file = tmp_path / "split_manifest.json"
    manifest = export_split_manifest(
        source=jsonl,
        name="train-v5",
        split_role="train",
        out_path=out_file,
    )
    assert out_file.is_file()
    assert manifest["schema_version"] == "dok_split_manifest/v1"
    assert len(manifest["items"]) == 1
    item = manifest["items"][0]
    assert item["item_hash"] == sha256_file(img_a)
    assert item["author_id"] == "crasher"
    assert item["group_id"] == "game:turrican"
    assert item["perceptual_hash"] == "ff00aa11"
    assert item["source_dataset"] == "train_v5"

    # Also test CLI entrypoint
    cli_out = tmp_path / "cli_split.json"
    rc = main(
        [
            "export_split_manifest",
            "--source",
            str(jsonl),
            "--name",
            "blind-9b",
            "--split-role",
            "blind_reserve",
            "--out",
            str(cli_out),
        ]
    )
    assert rc == 0
    cli_data = json.loads(cli_out.read_text(encoding="utf-8"))
    assert cli_data["isolation_mode"] == "blind_locked"


def test_eval_scorecard_parses_real_lab_runner_ai_digest(tmp_path: Path) -> None:
    lab_dir = tmp_path / "lab_real"
    lab_dir.mkdir()
    (lab_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    (lab_dir / "lab-data.js").write_text("window.LAB_DATA={};", encoding="utf-8")
    real_digest = {
        "schema_version": "pixelarter_lab_digest/v2",
        "default_a": "stage9e",
        "default_b": "stage10",
        "models": [
            {"alias": "stage9e", "job_id": "job-9e", "role": "champion", "architecture": "unet_v3"},
            {"alias": "stage10", "job_id": "job-10", "role": "challenger", "architecture": "unet_v3"},
        ],
        "paired": {
            "leaderboard": [
                {
                    "alias": "stage9e",
                    "job_id": "job-9e",
                    "balanced": 0.953638,
                    "restoration": 0.921,
                    "preservation": 0.986,
                    "cases": {"hero": 0.94},
                },
                {
                    "alias": "stage10",
                    "job_id": "job-10",
                    "balanced": 0.953381,
                    "restoration": 0.919,
                    "preservation": 0.988,
                    "cases": {"hero": 0.93},
                },
            ]
        },
        "quasi_paired": {
            "leaderboard": [
                {"alias": "stage9e", "balanced": 0.9012, "boundary_f1": 0.934},
                {"alias": "stage10", "balanced": 0.9105, "boundary_f1": 0.941},
            ]
        },
        "strokes": {
            "leaderboard": [
                {"alias": "stage9e", "join_rate": 0.018},
                {"alias": "stage10", "join_rate": 0.015},
            ]
        },
        "wild": {
            "models": {
                "stage9e": {"idempotency_l1": 0.0041},
                "stage10": {"idempotency_l1": 0.0038},
            }
        },
    }
    (lab_dir / "ai_digest.json").write_text(json.dumps(real_digest), encoding="utf-8")

    # Explicit alias selection (stage9e)
    out_9e = tmp_path / "eval_9e"
    sc_9e = build_eval_scorecard(
        out_dir=out_9e,
        model_id="m-9e",
        model_alias="stage9e",
        eval_dataset_id="ds-calib",
        profile_id="prof-default",
        profile_name="default",
        lab_dir=lab_dir,
        gates_spec=[
            {"metric": "paired.balanced", "op": ">=", "threshold": 0.95},
            {"metric": "strokes-v1.join_rate", "op": "<=", "threshold": 0.02},
        ],
    )
    assert sc_9e["model_alias"] == "stage9e"
    assert sc_9e["profile_id"] == "prof-default"
    assert sc_9e["profile_name"] == "default"
    assert sc_9e["metrics"]["paired.balanced"] == pytest.approx(0.953638)
    assert sc_9e["metrics"]["quasi.balanced"] == pytest.approx(0.9012)
    assert sc_9e["metrics"]["strokes-v1.join_rate"] == pytest.approx(0.018)
    assert sc_9e["metrics"]["wild.idempotency_l1"] == pytest.approx(0.0041)
    assert all(g["passed"] for g in sc_9e["gates"])

    # Fallback to default_b (stage10) when no alias is specified
    out_10 = tmp_path / "eval_10"
    sc_10 = build_eval_scorecard(
        out_dir=out_10,
        model_id="m-10",
        eval_dataset_id="ds-calib",
        lab_dir=lab_dir,
    )
    assert sc_10["model_alias"] == "stage10"
    assert sc_10["metrics"]["paired.balanced"] == pytest.approx(0.953381)
    assert sc_10["metrics"]["quasi.balanced"] == pytest.approx(0.9105)
    assert sc_10["metrics"]["wild.idempotency_l1"] == pytest.approx(0.0038)


def test_export_import_bundle_and_cli(tmp_path: Path) -> None:
    lab_dir = tmp_path / "lab_export"
    lab_dir.mkdir()
    runs_root = tmp_path / "runs"
    (runs_root / "job-9e").mkdir(parents=True)
    ckpt_9e = runs_root / "job-9e" / "latest_model.pth"
    ckpt_9e.write_bytes(b"fake-9e-weights")

    digest = {
        "default_a": "stage9e",
        "default_b": "stage10",
        "models": [
            {"alias": "stage9e", "job_id": "job-9e", "role": "champion", "architecture": "unet_v3"},
            {"alias": "stage10", "job_id": "job-10", "role": "challenger", "architecture": "unet_v3"},
        ],
        "paired": {
            "leaderboard": [
                {"alias": "stage9e", "job_id": "job-9e", "balanced": 0.9536},
                {"alias": "stage10", "job_id": "job-10", "balanced": 0.9534},
            ]
        },
    }
    (lab_dir / "ai_digest.json").write_text(json.dumps(digest), encoding="utf-8")

    out_bundle = tmp_path / "bundle.json"
    rc = main(
        [
            "export_import_bundle",
            "--lab-dir",
            str(lab_dir),
            "--eval-dataset-id",
            "ds-calib-v5",
            "--runs-root",
            str(runs_root),
            "--profile-name",
            "illust",
            "--out",
            str(out_bundle),
        ]
    )
    assert rc == 0
    assert out_bundle.is_file()

    bundle = json.loads(out_bundle.read_text(encoding="utf-8"))
    assert len(bundle["profiles"]) == 1
    assert bundle["profiles"][0]["name"] == "illust"
    assert len(bundle["models"]) == 2
    assert all(m["role"] == "challenger" for m in bundle["models"])
    assert len(bundle["locations"]) == 1
    assert bundle["locations"][0]["verified_sha256"] == sha256_file(ckpt_9e)
    assert bundle["locations"][0]["status"] == "verified"
    assert len(bundle["evaluations"]) == 2
    by_model = {ev["model_id"]: ev for ev in bundle["evaluations"]}
    assert by_model["pixelarter-job-9e"]["metrics"]["paired.balanced"] == pytest.approx(0.9536)
    assert by_model["pixelarter-job-10"]["metrics"]["paired.balanced"] == pytest.approx(0.9534)
    assert by_model["pixelarter-job-9e"]["profile_id"] == bundle["profiles"][0]["profile_id"]


def test_export_split_manifest_format_independent_png_vs_pixelart(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    from pixelarter.formats.pixelart import save_pixelart
    from pixelarter.models.pixelart import PixelArtImage

    # 16x16 pixel art with index 0 transparent, 1 red, 2 blue, 3 cream
    indices = np.zeros((16, 16), dtype=np.uint8)
    indices[2:14, 3:13] = 1
    indices[4:10, 5:11] = 2
    indices[5:7, 6:8] = 3
    indices[5:7, 9:10] = 3
    palette = ["#000000", "#cc2233", "#2244aa", "#f5deb3"]

    pa_dir = tmp_path / "pa_dir"
    png_dir = tmp_path / "png_dir"
    pa_dir.mkdir()
    png_dir.mkdir()

    pa_path = pa_dir / "portrait.pixelart"
    save_pixelart(
        PixelArtImage(
            width=16,
            height=16,
            palette_mode="embedded",
            palette_id=None,
            palette=palette,
            transparent_index=0,
            indices=indices,
            metadata={},
        ),
        pa_path,
    )

    # Save the exact same logical pixels as PNG, with intentionally different hidden RGB under alpha=0
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[:, :, :3] = (17, 250, 99)  # hidden RGB where alpha == 0
    rgb_map = {1: (0xCC, 0x22, 0x33), 2: (0x22, 0x44, 0xAA), 3: (0xF5, 0xDE, 0xB3)}
    for idx, rgb in rgb_map.items():
        mask = indices == idx
        rgba[mask, :3] = rgb
        rgba[mask, 3] = 255
    png_path = png_dir / "portrait.png"
    Image.fromarray(rgba, mode="RGBA").save(png_path)

    # Raw container hashes MUST differ, while exported logical hashes and dhash64 MUST match
    assert sha256_file(pa_path) != sha256_file(png_path)

    pa_manifest = export_split_manifest(
        source=pa_dir,
        name="calib43_quasi",
        split_role="calib",
        out_path=tmp_path / "pa_manifest.json",
        pool="portraits_micro",
    )
    png_manifest = export_split_manifest(
        source=png_dir,
        name="curator_inbox",
        split_role="train",
        out_path=tmp_path / "png_manifest.json",
        pool="portraits_micro",
    )

    pa_item = pa_manifest["items"][0]
    png_item = png_manifest["items"][0]
    assert pa_item["item_hash"] == png_item["item_hash"]
    assert pa_item["item_hash"] != sha256_file(pa_path)
    assert pa_item["perceptual_hash"] is not None
    assert len(pa_item["perceptual_hash"]) == 16
    assert pa_item["perceptual_hash"] == png_item["perceptual_hash"]
    assert pa_item["pool"] == "portraits_micro"
    assert png_item["pool"] == "portraits_micro"

    # Curator JSONL row with raw PNG sha256 and missing dhash must still emit logical pixel hash + dhash64 + tags
    jsonl = pa_dir / "train_v6.jsonl"
    jsonl.write_text(
        json.dumps(
            {
                "path": "portrait.pixelart",
                "sha256": sha256_file(png_path),
                "author_id": "spritecollab:artist-42",
                "source_group": "spritecollab:pmd",
                "pool": "portraits_micro",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    jsonl_manifest = export_split_manifest(
        source=jsonl,
        name="train_v6",
        split_role="train",
        out_path=tmp_path / "jsonl_manifest.json",
    )
    row_item = jsonl_manifest["items"][0]
    assert row_item["item_hash"] == pa_item["item_hash"]
    assert row_item["perceptual_hash"] == pa_item["perceptual_hash"]
    assert row_item["pool"] == "portraits_micro"
    assert row_item["author_id"] == "spritecollab:artist-42"
    assert row_item["source_group"] == "spritecollab:pmd"
    assert row_item["group_id"] == "spritecollab:pmd"

    # CLI --pool forwarding on directory source
    cli_out = tmp_path / "cli_dir_manifest.json"
    rc = main(
        [
            "export_split_manifest",
            "--source",
            str(png_dir),
            "--name",
            "train_v6_silhouettes",
            "--split-role",
            "train",
            "--pool",
            "complex_silhouettes",
            "--out",
            str(cli_out),
        ]
    )
    assert rc == 0
    cli_data = json.loads(cli_out.read_text(encoding="utf-8"))
    assert cli_data["items"][0]["pool"] == "complex_silhouettes"
    assert cli_data["items"][0]["item_hash"] == pa_item["item_hash"]


def test_export_split_manifest_dir_with_manifest_jsonl_and_file_sha256(tmp_path: Path) -> None:
    import numpy as np

    from pixelarter.config import load_config
    from pixelarter.dok_runner import _apply_dataset_override
    from pixelarter.formats.pixelart import save_pixelart
    from pixelarter.models.pixelart import PixelArtImage

    ds_dir = tmp_path / "train_v6"
    (ds_dir / "sub").mkdir(parents=True)
    pa_path = ds_dir / "sub" / "sprite.pixelart"
    indices = np.zeros((16, 16), dtype=np.uint8)
    indices[3:12, 4:11] = 1
    save_pixelart(
        PixelArtImage(
            width=16,
            height=16,
            palette_mode="embedded",
            palette_id=None,
            palette=["#000000", "#44aa88"],
            transparent_index=0,
            indices=indices,
            metadata={},
        ),
        pa_path,
    )
    (ds_dir / "manifest.jsonl").write_text(
        json.dumps(
            {
                "path": "sub/sprite.pixelart",
                "pool": "complex_silhouettes",
                "source_group": "arknights",
                "author_id": "artist-ak",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    exported = export_split_manifest(
        source=ds_dir,
        name="train_v6",
        split_role="train",
        out_path=tmp_path / "out_manifest.json",
    )
    assert len(exported["items"]) == 1
    item = exported["items"][0]
    assert item["pool"] == "complex_silhouettes"
    assert item["path"] == "sub/sprite.pixelart"
    assert item["rel_path"] == "sub/sprite.pixelart"
    assert item["file_sha256"] == sha256_file(pa_path)
    assert item["item_hash"] != item["file_sha256"]

    smoke_cfg = load_config(str(REPO_ROOT / "configs" / "selective_refiner_stage11_multiscale_v6_smoke.yaml"))
    overridden = _apply_dataset_override(smoke_cfg, ds_dir / "manifest.jsonl")
    assert overridden.dataset.data_dir == str(ds_dir / "manifest.jsonl")
    assert overridden.dataset.manifest_path == str(ds_dir / "manifest.jsonl")


def test_preflight_cpu_reports_actual_capped_batch_spatial_and_fp32(tmp_path: Path) -> None:
    cfg_path = tmp_path / "stage11_like.yaml"
    cfg = {
        "model": {
            "name": "residual_cnn",
            "in_channels": 3,
            "out_channels": 3,
            "base_channels": 8,
            "num_blocks": 1,
            "head_type": "rgb",
        },
        "dataset": {
            "data_dir": str(tmp_path / "data"),
            "input_size": 160,
            "target_size": 64,
        },
        "dataloader": {
            "batch_size": 16,
            "num_workers": 0,
        },
        "training": {
            "epochs": 1,
            "lr": 1e-4,
            "save_dir": str(tmp_path / "run"),
            "device": "cuda",
            "amp": "bf16",
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    receipt = run_preflight(
        config_path=cfg_path,
        out_dir=tmp_path / "out",
        device="cpu",
        verify_resume=False,
    )
    assert receipt["device"] == "cpu"
    assert receipt["gpu_profile"]["batch_size"] == 4
    assert "spatial" not in receipt["gpu_profile"]
    assert receipt["notes"] == "spatial=64"
    assert receipt["gpu_profile"]["precision"] == "fp32"


def test_preflight_cuda_uses_autocast_and_full_batch_and_spatial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib

    import torch

    cfg_path = tmp_path / "stage11_cuda.yaml"
    cfg = {
        "model": {
            "name": "residual_cnn",
            "in_channels": 3,
            "out_channels": 3,
            "base_channels": 8,
            "num_blocks": 1,
            "head_type": "rgb",
        },
        "dataset": {
            "data_dir": str(tmp_path / "data"),
            "input_size": 96,
            "target_size": 32,
        },
        "dataloader": {
            "batch_size": 6,
            "num_workers": 0,
        },
        "training": {
            "epochs": 1,
            "lr": 1e-4,
            "save_dir": str(tmp_path / "run"),
            "device": "cuda",
            "amp": "bf16",
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")

    observed: dict[str, object] = {}
    real_device = torch.device

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            observed["input_shape"] = tuple(x.shape)
            return self.conv(x)

    @contextlib.contextmanager
    def _fake_autocast(device_type: str, dtype: torch.dtype | None = None, **kwargs: object):
        observed["autocast"] = (device_type, dtype)
        yield

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _dev=None: 512 * 1024 * 1024)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "Mock RTX 3090")
    monkeypatch.setattr(torch.amp, "autocast", _fake_autocast)
    monkeypatch.setattr("pixelarter.dok_runner.build_model", lambda _cfg: _DummyModel())
    monkeypatch.setattr(
        "pixelarter.dok_runner.torch.device",
        lambda spec: real_device("cpu") if str(spec) == "cuda" else real_device(spec),
    )

    receipt = run_preflight(
        config_path=cfg_path,
        out_dir=tmp_path / "out",
        device="cuda",
        verify_resume=False,
    )
    assert observed["input_shape"] == (6, 3, 96, 96)
    assert observed["autocast"] == ("cuda", torch.bfloat16)
    assert receipt["gpu_profile"]["batch_size"] == 6
    assert "spatial" not in receipt["gpu_profile"]
    assert receipt["notes"] == "spatial=96"
    assert receipt["gpu_profile"]["precision"] == "bf16"
    assert receipt["gpu_profile"]["vram_peak_mib"] == 512.0
