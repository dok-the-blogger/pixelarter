from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from pixelarter.config import TrainingConfig, load_config
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.models.factory import build_model
from pixelarter.models.pixelart import DEFAULT_PIXEL_SIZE, PixelArtImage
from pixelarter.models.selective_refiner import SelectiveMultiScaleRefinerCNN
from pixelarter.training.loop import (
    EPOCH_ACK_DIR_ENV,
    LATEST_CHECKPOINT,
    LATEST_RESUME_STATE,
    STOP_STATE_FILE,
    TRAINING_METRICS_FILE,
    _compute_weights_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
STAGE9E_CONFIG = REPO_ROOT / "configs" / "selective_refiner_stage9e_train.yaml"


def _subproc_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    src_path = str(REPO_ROOT / "src")
    existing = os.environ.get("PYTHONPATH", "")
    py_path = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    env = {
        **os.environ,
        "PYTHONPATH": py_path,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    env.pop(EPOCH_ACK_DIR_ENV, None)
    if extra:
        env.update(extra)
    return env


def _save_dummy_teacher(path: Path) -> Path:
    torch.manual_seed(87)
    from pixelarter.config import ModelConfig

    cfg = ModelConfig(name="unified_palette_cnn", base_channels=16, num_blocks=2, head_type="rgb")
    teacher = build_model(cfg).eval()
    torch.save(
        {
            "epoch": 0,
            "model_state_dict": teacher.state_dict(),
            "config": {
                "model": {
                    "name": "unified_palette_cnn",
                    "in_channels": 3,
                    "out_channels": 3,
                    "head_type": "rgb",
                    "base_channels": 16,
                    "num_blocks": 2,
                },
                "dataset": {"input_size": 32, "target_size": 16},
            },
        },
        path,
    )
    return path


def _save_synthetic_curved_work(
    path: Path, *, seed_offset: int, ink_hex: str, accent_hex: str, bg_hex: str
) -> Path:
    h, w = 40, 40
    idx = np.zeros((h, w), dtype=np.int32)
    y0 = 8 + (seed_offset % 4)
    idx[y0, 5:34] = 1
    idx[6:34, 12 + (seed_offset % 5)] = 2
    arch = ((24, 14), (23, 15), (22, 16), (22, 17), (22, 18), (23, 19), (24, 20))
    for py, px in arch:
        idx[py, px] = 1
    idx[30, 8:28] = 1
    idx[33, 8:28] = 1
    work = PixelArtImage(
        width=w,
        height=h,
        palette_mode="embedded",
        palette_id=None,
        palette=[bg_hex, ink_hex, accent_hex],
        transparent_index=None,
        indices=idx,
        metadata={},
        pixel_size=DEFAULT_PIXEL_SIZE,
    )
    save_pixelart(work, str(path))
    return path


def _build_corpus_and_manifest(corpus_dir: Path, manifest_path: Path) -> list[Path]:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("art_01.pixelart", "art_v4", "#e04030", "#f0b040", "#101420"),
        ("art_02.pixelart", "art_v4", "#50c878", "#e8e070", "#141824"),
        ("art_03.pixelart", "art_v4", "#4890f0", "#f070a0", "#12121c"),
        ("font_01.pixelart", "fonts_ui", "#f4f4f4", "#a0c0ff", "#08080c"),
        ("font_02.pixelart", "fonts_ui", "#ffe8a0", "#ffffff", "#101014"),
        ("base_01.pixelart", None, "#d06030", "#70c080", "#182018"),
        ("base_02.pixelart", None, "#9070e0", "#e0b060", "#1a1624"),
        ("base_03.pixelart", None, "#40b8c8", "#f08060", "#101c22"),
    ]
    paths: list[Path] = []
    lines: list[str] = []
    for i, (name, pool, ink, acc, bg) in enumerate(specs):
        p = _save_synthetic_curved_work(
            corpus_dir / name, seed_offset=i, ink_hex=ink, accent_hex=acc, bg_hex=bg
        )
        paths.append(p)
        row = {"path": str(p)}
        if pool is not None:
            row["pool"] = pool
        lines.append(json.dumps(row))
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return paths


def _write_stage9e_mini_yaml(
    yaml_path: Path,
    *,
    manifest_path: Path,
    save_dir: Path,
    epochs: int,
    num_blocks: int = 24,
    base_channels: int = 16,
    checkpoint_every_epochs: int | None = 6,
    epoch_length: int = 4,
    batch_size: int = 2,
    num_workers: int = 0,
) -> Path:
    cfg = {
        "dataset": {
            "data_dir": str(manifest_path),
            "input_size": 32,
            "target_size": 16,
            "epoch_length": epoch_length,
            "source_format": "pixelart",
            "pixelart_cache_mib": 64,
            "art_v4_pool_prob": 0.50,
            "fonts_ui_pool_prob": 0.10,
        },
        "dataloader": {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "shuffle": True,
            "persistent_workers": False,
            "pin_memory": False,
        },
        "model": {
            "name": "selective_multiscale_refiner_cnn",
            "in_channels": 3,
            "out_channels": 3,
            "head_type": "rgb",
            "base_channels": base_channels,
            "num_blocks": num_blocks,
            "curve_context_blocks": 4,
            "film_conditioning": True,
        },
        "training": {
            "epochs": epochs,
            "lr": 0.00018,
            "device": "cpu",
            "save_dir": str(save_dir),
            "log_every_n_steps": 2,
            "loss": "selective_refiner_v5",
            "seed": 8905,
            "lr_schedule": "cosine",
            "min_lr": 0.00001,
            "lr_decay_start_epoch": 2,
            "lr_decay_end_epoch": 8,
            "warmup_epochs": 1,
            "amp": "off",
            "max_grad_norm": 1.0,
            "checkpoint_optimizer": "final_weights_only",
            "checkpoint_every_epochs": checkpoint_every_epochs,
        },
        "degradation": {
            "enabled": True,
            "profile": "unified_art_v3",
        },
    }
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def _wait_for_receipt(proc: subprocess.Popen, save_dir: Path, epoch_1b: int) -> dict:
    receipt_file = save_dir / "generations" / f"epoch_{epoch_1b:04d}_receipt.json"
    metrics_file = save_dir / TRAINING_METRICS_FILE
    deadline = time.monotonic() + 120.0
    while not (receipt_file.is_file() and metrics_file.is_file()):
        if proc.poll() is not None:
            stderr_out = proc.stderr.read() if proc.stderr else ""
            pytest.fail(
                f"Trainer exited prematurely before epoch {epoch_1b}: "
                f"rc={proc.returncode}\nstderr={stderr_out}"
            )
        if time.monotonic() > deadline:
            pytest.fail(f"Timed out waiting for epoch {epoch_1b} receipt")
        time.sleep(0.03)
    return json.loads(receipt_file.read_text(encoding="utf-8"))


def _run_interrupted_pod1_to_vault(
    pod1_yaml: Path,
    pod1_save_dir: Path,
    pod1_ack_dir: Path,
    teacher_path: Path,
    vault_dir: Path,
) -> None:
    proc1 = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(TRAIN_SCRIPT),
            "--config",
            str(pod1_yaml),
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env({EPOCH_ACK_DIR_ENV: str(pod1_ack_dir)}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout_lines: list[str] = []

    def _drain_stdout() -> None:
        assert proc1.stdout is not None
        for line in proc1.stdout:
            stdout_lines.append(line)

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()
    try:
        for ep in range(1, 7):
            rec = _wait_for_receipt(proc1, pod1_save_dir, ep)
            assert rec["epochs_completed"] == ep
            assert rec["is_milestone"] is (ep == 6)
            gen_model = pod1_save_dir / rec["model_file"]
            gen_resume = pod1_save_dir / rec["resume_file"]
            assert gen_model.is_file() and gen_resume.is_file()
            if ep == 6:
                assert (pod1_save_dir / "milestones" / "epoch_0006_model.pth").is_file()
                shutil.copy2(gen_model, vault_dir / "epoch_0006_model.pth")
                shutil.copy2(gen_resume, vault_dir / "epoch_0006_resume.pt")
            _write_json_atomic(
                pod1_ack_dir / f"epoch_{ep:04d}.ack",
                {"epochs_completed": ep, "model_file_sha256": rec["model_file_sha256"]},
            )

        kill_deadline = time.monotonic() + 60.0
        while time.monotonic() < kill_deadline and proc1.poll() is None:
            if "Epoch [7/8]" in "".join(stdout_lines):
                break
            time.sleep(0.01)
        proc1.kill()
        proc1.wait(timeout=15)
    finally:
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=10)
        reader.join(timeout=5)


def test_stage9e_config_has_scheduled_milestone_every_6_epochs_and_validates() -> None:
    cfg = load_config(str(STAGE9E_CONFIG))
    assert cfg.training.epochs == 64
    assert cfg.training.loss == "selective_refiner_v5"
    assert cfg.training.checkpoint_optimizer == "final_weights_only"
    assert cfg.training.checkpoint_every_epochs == 6
    assert cfg.model.base_channels == 224
    assert cfg.model.num_blocks == 24

    assert TrainingConfig(checkpoint_every_epochs=None).checkpoint_every_epochs is None
    assert TrainingConfig(checkpoint_every_epochs=5).checkpoint_every_epochs == 5

    for bad in (0, -1, True, False, 2.5, "6"):
        with pytest.raises(ValueError, match="checkpoint_every_epochs"):
            TrainingConfig(checkpoint_every_epochs=bad)  # type: ignore[arg-type]


def test_stage9e_413_tensors_bitwise_identical_8_continuous_vs_6_kill_delete_2_subprocess(
    tmp_path: Path,
) -> None:
    """Prove 8 continuous epochs == 6 + mid-epoch-7 SIGKILL + delete workdir + 2 resumed (413/413 tensors)."""
    teacher_path = _save_dummy_teacher(tmp_path / "teacher_87f.pth")

    pod1_root = tmp_path / "pod1"
    pod1_manifest = pod1_root / "train_manifest.jsonl"
    _build_corpus_and_manifest(pod1_root / "corpus", pod1_manifest)

    cont_save_dir = tmp_path / "continuous_8ep"
    cont_yaml = _write_stage9e_mini_yaml(
        tmp_path / "continuous.yaml",
        manifest_path=pod1_manifest,
        save_dir=cont_save_dir,
        epochs=8,
        num_blocks=24,
        base_channels=16,
        checkpoint_every_epochs=6,
    )
    cont_proc = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(cont_yaml),
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )
    assert "Refreshed Pass-1 teacher shard (2 work(s)) before epoch 7." in cont_proc.stdout
    assert (cont_save_dir / LATEST_CHECKPOINT).is_file()
    assert not (cont_save_dir / LATEST_RESUME_STATE).exists()
    assert (cont_save_dir / "milestones" / "epoch_0006_model.pth").is_file()
    assert (cont_save_dir / "milestones" / "epoch_0008_model.pth").is_file()
    assert not (cont_save_dir / "milestones" / "epoch_0005_model.pth").exists()
    for pruned_e in range(1, 7):
        assert not (cont_save_dir / "generations" / f"epoch_{pruned_e:04d}_model.pth").exists()
        assert not (cont_save_dir / "generations" / f"epoch_{pruned_e:04d}_resume.pt").exists()
    assert (cont_save_dir / "generations" / "epoch_0007_model.pth").is_file()
    assert (cont_save_dir / "generations" / "epoch_0008_model.pth").is_file()

    final_receipt = json.loads(
        (cont_save_dir / "generations" / "epoch_0008_receipt.json").read_text(encoding="utf-8")
    )
    assert final_receipt["is_final_epoch"] is True
    assert final_receipt["is_milestone"] is True
    assert final_receipt["resume_file"] is None
    assert final_receipt["resume_bytes"] == 0
    assert final_receipt["resume_file_sha256"] is None

    pod1_save_dir = pod1_root / "save_dir"
    pod1_ack_dir = pod1_root / "ack_dir"
    pod1_ack_dir.mkdir(parents=True, exist_ok=True)
    pod1_yaml = _write_stage9e_mini_yaml(
        pod1_root / "pod1.yaml",
        manifest_path=pod1_manifest,
        save_dir=pod1_save_dir,
        epochs=8,
        num_blocks=24,
        base_channels=16,
        checkpoint_every_epochs=6,
    )
    vault_dir = tmp_path / "runpod_global_volume_vault"
    vault_dir.mkdir(parents=True, exist_ok=True)

    _run_interrupted_pod1_to_vault(pod1_yaml, pod1_save_dir, pod1_ack_dir, teacher_path, vault_dir)

    shutil.rmtree(pod1_root)
    assert not pod1_root.exists()

    vault_model_ckpt = torch.load(
        vault_dir / "epoch_0006_model.pth", map_location="cpu", weights_only=True
    )
    assert "optimizer_state_dict" not in vault_model_ckpt
    assert vault_model_ckpt["epoch"] == 5
    probe_model = SelectiveMultiScaleRefinerCNN(
        base_channels=16, num_blocks=24, curve_context_blocks=4, film_conditioning=True
    )
    probe_model.load_state_dict(vault_model_ckpt["model_state_dict"], strict=True)

    pod2_root = tmp_path / "pod2_fresh_container"
    pod2_manifest = pod2_root / "train_manifest.jsonl"
    _build_corpus_and_manifest(pod2_root / "mounted_corpus", pod2_manifest)
    pod2_save_dir = pod2_root / "resumed_out"
    pod2_yaml = _write_stage9e_mini_yaml(
        pod2_root / "pod2.yaml",
        manifest_path=pod2_manifest,
        save_dir=pod2_save_dir,
        epochs=8,
        num_blocks=24,
        base_channels=16,
        checkpoint_every_epochs=6,
    )

    resumed_proc = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(pod2_yaml),
            "--resume",
            str(vault_dir / "epoch_0006_model.pth"),
            "--resume-state",
            str(vault_dir / "epoch_0006_resume.pt"),
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )
    assert "at epoch 7/8" in resumed_proc.stdout
    assert "Refreshed Pass-1 teacher shard (2 work(s)) before epoch 7." in resumed_proc.stdout

    cont_ckpt = torch.load(cont_save_dir / LATEST_CHECKPOINT, map_location="cpu", weights_only=True)
    res_ckpt = torch.load(pod2_save_dir / LATEST_CHECKPOINT, map_location="cpu", weights_only=True)
    cont_sd = cont_ckpt["model_state_dict"]
    res_sd = res_ckpt["model_state_dict"]
    assert len(cont_sd) == 413
    matched_tensors = sum(1 for k in cont_sd if torch.equal(cont_sd[k], res_sd[k]))
    assert matched_tensors == 413
    assert _compute_weights_sha256(cont_sd) == _compute_weights_sha256(res_sd)
    assert res_ckpt["epoch"] == cont_ckpt["epoch"] == 7
    assert res_ckpt["last_lr"] == cont_ckpt["last_lr"]
    assert res_ckpt["loss"] == cont_ckpt["loss"]

    cont_metrics = json.loads((cont_save_dir / TRAINING_METRICS_FILE).read_text(encoding="utf-8"))
    res_metrics = json.loads((pod2_save_dir / TRAINING_METRICS_FILE).read_text(encoding="utf-8"))
    assert res_metrics["resumed_from_epoch"] == 6
    assert res_metrics["epochs_ran_this_session"] == 2
    assert res_metrics["teacher_strokes"] == cont_metrics["teacher_strokes"]
    for ep_idx in range(8):
        assert (
            res_metrics["epoch_history"][ep_idx]["loss"]
            == cont_metrics["epoch_history"][ep_idx]["loss"]
        )
        assert (
            res_metrics["epoch_history"][ep_idx]["grad_norms"]
            == cont_metrics["epoch_history"][ep_idx]["grad_norms"]
        )


def test_lockstep_stop_json_and_max_train_seconds_clean_boundary_stop_allow_deny(
    tmp_path: Path,
) -> None:
    teacher_path = _save_dummy_teacher(tmp_path / "teacher.pth")
    manifest = tmp_path / "manifest.jsonl"
    _build_corpus_and_manifest(tmp_path / "corpus", manifest)

    save_dir = tmp_path / "run_lockstep"
    ack_dir = tmp_path / "ack_lockstep"
    ack_dir.mkdir()
    cfg_yaml = _write_stage9e_mini_yaml(
        tmp_path / "lockstep.yaml",
        manifest_path=manifest,
        save_dir=save_dir,
        epochs=4,
        num_blocks=4,
        base_channels=16,
        checkpoint_every_epochs=2,
    )

    proc = subprocess.Popen(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(cfg_yaml),
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env({EPOCH_ACK_DIR_ENV: str(ack_dir)}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        rec1 = _wait_for_receipt(proc, save_dir, 1)
        _write_json_atomic(
            ack_dir / "epoch_0001.ack",
            {"epochs_completed": 1, "model_file_sha256": rec1["model_file_sha256"]},
        )
        _wait_for_receipt(proc, save_dir, 2)
        _write_json_atomic(
            ack_dir / "stop.json",
            {"stop": True, "reason": "deadline_guard"},
        )
        stdout, stderr = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert proc.returncode == 0, f"stderr={stderr}\nstdout={stdout}"
    stop_state = json.loads((save_dir / STOP_STATE_FILE).read_text(encoding="utf-8"))
    assert stop_state == {
        "schema_version": 1,
        "stopped_early": True,
        "reason": "deadline_guard",
        "epochs_completed": 2,
        "epochs_target": 4,
    }
    metrics = json.loads((save_dir / TRAINING_METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["epochs_completed"] == 2
    assert (save_dir / LATEST_CHECKPOINT).is_file()
    assert (save_dir / LATEST_RESUME_STATE).is_file()
    assert (save_dir / "milestones" / "epoch_0002_model.pth").is_file()

    finish_res = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(cfg_yaml),
            "--resume",
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert "Epoch [3/4]" in finish_res.stdout
    assert "Epoch [4/4]" in finish_res.stdout
    assert not (save_dir / STOP_STATE_FILE).exists()
    assert not (save_dir / LATEST_RESUME_STATE).exists()
    noop_res = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(cfg_yaml),
            "--resume",
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert "Nothing to train" in noop_res.stdout

    budget_dir = tmp_path / "run_budget"
    budget_yaml = _write_stage9e_mini_yaml(
        tmp_path / "budget.yaml",
        manifest_path=manifest,
        save_dir=budget_dir,
        epochs=6,
        num_blocks=4,
        base_channels=16,
    )
    budget_res = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(budget_yaml),
            "--teacher-weights",
            str(teacher_path),
            "--max-train-seconds",
            "0.01",
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert "reason=max_train_seconds" in budget_res.stdout
    b_stop = json.loads((budget_dir / STOP_STATE_FILE).read_text(encoding="utf-8"))
    assert b_stop["stopped_early"] is True
    assert b_stop["reason"] == "max_train_seconds"
    assert b_stop["epochs_target"] == 6

    bad_save = tmp_path / "run_bad_ack"
    bad_ack = tmp_path / "ack_bad"
    bad_ack.mkdir()
    bad_yaml = _write_stage9e_mini_yaml(
        tmp_path / "bad_ack.yaml",
        manifest_path=manifest,
        save_dir=bad_save,
        epochs=2,
        num_blocks=4,
        base_channels=16,
    )
    _write_json_atomic(
        bad_ack / "epoch_0001.ack",
        {"epochs_completed": 1, "model_file_sha256": "0" * 64},
    )
    bad_res = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(bad_yaml),
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env({EPOCH_ACK_DIR_ENV: str(bad_ack)}),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert bad_res.returncode != 0
    assert "Epoch ack mismatch" in bad_res.stderr


def test_split_resume_security_and_integrity_allow_deny(tmp_path: Path) -> None:
    teacher_path = _save_dummy_teacher(tmp_path / "teacher.pth")
    manifest = tmp_path / "manifest.jsonl"
    corpus_paths = _build_corpus_and_manifest(tmp_path / "corpus", manifest)

    base_dir = tmp_path / "base_run"
    ack_dir = tmp_path / "base_ack"
    ack_dir.mkdir()
    base_yaml = _write_stage9e_mini_yaml(
        tmp_path / "base.yaml",
        manifest_path=manifest,
        save_dir=base_dir,
        epochs=3,
        num_blocks=4,
        base_channels=16,
    )

    proc = subprocess.Popen(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(base_yaml),
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env({EPOCH_ACK_DIR_ENV: str(ack_dir)}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        rec1 = _wait_for_receipt(proc, base_dir, 1)
        m1_copy = tmp_path / "saved_e1_model.pth"
        s1_copy = tmp_path / "saved_e1_resume.pt"
        shutil.copy2(base_dir / rec1["model_file"], m1_copy)
        shutil.copy2(base_dir / rec1["resume_file"], s1_copy)
        _write_json_atomic(
            ack_dir / "epoch_0001.ack",
            {"epochs_completed": 1, "model_file_sha256": rec1["model_file_sha256"]},
        )
        rec2 = _wait_for_receipt(proc, base_dir, 2)
        m2_copy = tmp_path / "saved_e2_model.pth"
        s2_copy = tmp_path / "saved_e2_resume.pt"
        shutil.copy2(base_dir / rec2["model_file"], m2_copy)
        shutil.copy2(base_dir / rec2["resume_file"], s2_copy)
        _write_json_atomic(ack_dir / "stop.json", {"stop": True, "reason": "test_hold"})
        proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    assert proc.returncode == 0

    def _run_resume(
        run_name: str, *cli_args: str, mf: Path = manifest
    ) -> subprocess.CompletedProcess:
        out_dir = tmp_path / run_name
        yml = _write_stage9e_mini_yaml(
            tmp_path / f"{run_name}.yaml",
            manifest_path=mf,
            save_dir=out_dir,
            epochs=3,
            num_blocks=4,
            base_channels=16,
        )
        return subprocess.run(
            [sys.executable, str(TRAIN_SCRIPT), "--config", str(yml), *cli_args],
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    tampered_model = tmp_path / "tampered_e1_model.pth"
    payload = torch.load(m1_copy, map_location="cpu", weights_only=True)
    first_key = next(iter(payload["model_state_dict"]))
    payload["model_state_dict"][first_key] = payload["model_state_dict"][first_key] + 1e-4
    torch.save(payload, tampered_model)
    d1 = _run_resume(
        "deny_tampered",
        "--resume",
        str(tampered_model),
        "--resume-state",
        str(s1_copy),
        "--teacher-weights",
        str(teacher_path),
    )
    assert d1.returncode != 0
    assert "weights_sha256 mismatch" in d1.stderr

    d2 = _run_resume(
        "deny_epoch_mismatch",
        "--resume",
        str(m1_copy),
        "--resume-state",
        str(s2_copy),
        "--teacher-weights",
        str(teacher_path),
    )
    assert d2.returncode != 0
    assert "epoch mismatch" in d2.stderr

    d3 = _run_resume(
        "deny_missing_explicit_state",
        "--resume",
        str(base_dir / LATEST_CHECKPOINT),
        "--resume-state",
        str(tmp_path / "does_not_exist_resume.pt"),
        "--teacher-weights",
        str(teacher_path),
    )
    assert d3.returncode != 0
    assert "does_not_exist_resume.pt" in d3.stderr

    orphan_model = tmp_path / "orphan_only.pth"
    shutil.copy2(m1_copy, orphan_model)
    d4 = _run_resume(
        "deny_orphan_lean",
        "--resume",
        str(orphan_model),
        "--teacher-weights",
        str(teacher_path),
    )
    assert d4.returncode != 0
    assert "missing optimizer_state_dict" in d4.stderr

    d5 = _run_resume(
        "deny_no_teacher",
        "--resume",
        str(m2_copy),
        "--resume-state",
        str(s2_copy),
    )
    assert d5.returncode != 0
    assert "without --teacher-weights" in d5.stderr

    d6a = _run_resume("deny_cli_state_only", "--resume-state", str(s2_copy))
    assert d6a.returncode != 0
    assert "--resume-state requires --resume" in d6a.stderr

    d6b = _run_resume(
        "deny_cli_bad_seconds",
        "--teacher-weights",
        str(teacher_path),
        "--max-train-seconds",
        "-5",
    )
    assert d6b.returncode != 0
    assert "--max-train-seconds" in d6b.stderr

    allow_res = _run_resume(
        "allow_explicit_pair",
        "--resume",
        str(m2_copy),
        "--resume-state",
        str(s2_copy),
        "--teacher-weights",
        str(teacher_path),
    )
    assert allow_res.returncode == 0, f"stderr={allow_res.stderr}"
    allow_ckpt = torch.load(
        tmp_path / "allow_explicit_pair" / LATEST_CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )
    assert allow_ckpt["epoch"] == 2
    assert "optimizer_state_dict" not in allow_ckpt

    corpus_paths[0].write_bytes(corpus_paths[0].read_bytes() + b"\x00")
    d7 = _run_resume(
        "deny_altered_corpus",
        "--resume",
        str(m2_copy),
        "--resume-state",
        str(s2_copy),
        "--teacher-weights",
        str(teacher_path),
    )
    assert d7.returncode != 0
    assert "works_fingerprint mismatch" in d7.stderr


def test_multi_worker_dataloader_resume_bitwise_identical(tmp_path: Path) -> None:
    """Verify multi-worker DataLoader (num_workers=2) + refresh_shard boundary 6->7 matches 100%."""
    teacher_path = _save_dummy_teacher(tmp_path / "teacher_mw.pth")
    manifest = tmp_path / "manifest_mw.jsonl"
    _build_corpus_and_manifest(tmp_path / "corpus_mw", manifest)

    cont_dir = tmp_path / "mw_cont_8"
    cont_yaml = _write_stage9e_mini_yaml(
        tmp_path / "mw_cont.yaml",
        manifest_path=manifest,
        save_dir=cont_dir,
        epochs=8,
        num_blocks=4,
        base_channels=16,
        checkpoint_every_epochs=6,
        num_workers=2,
    )
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(cont_yaml),
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )

    part1_dir = tmp_path / "mw_part1_6"
    part1_yaml = _write_stage9e_mini_yaml(
        tmp_path / "mw_part1.yaml",
        manifest_path=manifest,
        save_dir=part1_dir,
        epochs=8,
        num_blocks=4,
        base_channels=16,
        checkpoint_every_epochs=6,
        num_workers=2,
    )
    ack_dir = tmp_path / "mw_ack"
    ack_dir.mkdir()
    proc = subprocess.Popen(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(part1_yaml),
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env({EPOCH_ACK_DIR_ENV: str(ack_dir)}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for ep in range(1, 7):
            rec = _wait_for_receipt(proc, part1_dir, ep)
            if ep < 6:
                _write_json_atomic(
                    ack_dir / f"epoch_{ep:04d}.ack",
                    {"epochs_completed": ep, "model_file_sha256": rec["model_file_sha256"]},
                )
            else:
                _write_json_atomic(ack_dir / "stop.json", {"stop": True, "reason": "mw_boundary"})
        proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    assert proc.returncode == 0

    vault_m = tmp_path / "mw_e6_model.pth"
    vault_r = tmp_path / "mw_e6_resume.pt"
    shutil.copy2(part1_dir / "generations" / "epoch_0006_model.pth", vault_m)
    shutil.copy2(part1_dir / "generations" / "epoch_0006_resume.pt", vault_r)
    shutil.rmtree(part1_dir)

    part2_dir = tmp_path / "mw_part2_8"
    part2_yaml = _write_stage9e_mini_yaml(
        tmp_path / "mw_part2.yaml",
        manifest_path=manifest,
        save_dir=part2_dir,
        epochs=8,
        num_blocks=4,
        base_channels=16,
        checkpoint_every_epochs=6,
        num_workers=2,
    )
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(part2_yaml),
            "--resume",
            str(vault_m),
            "--resume-state",
            str(vault_r),
            "--teacher-weights",
            str(teacher_path),
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )

    c_sd = torch.load(cont_dir / LATEST_CHECKPOINT, map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    r_sd = torch.load(part2_dir / LATEST_CHECKPOINT, map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    assert all(torch.equal(c_sd[k], r_sd[k]) for k in c_sd)
