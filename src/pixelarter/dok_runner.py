"""Universal `dok_model_runner/v1` adapter for Pixelarter.

Provides four non-breaking subcommands on top of existing Stage 9E/10 training,
Lab/Selective evaluation, and Curator dataset manifests:
- `preflight`: deterministic CPU/CUDA dry-run -> `preflight_receipt.json`
- `train`: reads `$DOK_JOB_SPEC_FILE`, verifies config/input SHA-256 fail-closed,
  invokes `train_loop` with `$DOK_JOB_CONTROL_DIR` / `PIXELARTER_EPOCH_ACK_DIR`
- `eval`: wraps Lab/Selective metrics -> compact `eval_scorecard.json`
- `export_split_manifest`: exports Curator/dataset items -> `split_manifest.json`
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from pixelarter.config import Config, load_config
from pixelarter.curator.provenance import source_group
from pixelarter.lab.selective import selective_report
from pixelarter.models.factory import build_model
from pixelarter.training.loop import LATEST_CHECKPOINT, train_loop

JOB_SPEC_ENV = "DOK_JOB_SPEC_FILE"
CONTROL_DIR_ENV = "DOK_JOB_CONTROL_DIR"
OUT_DIR_ENV = "DOK_JOB_OUT_DIR"

EVAL_SLICE_KEYS = ("calib43", "quasi", "art", "strokes-v1", "wild")
_IMAGE_EXTS = frozenset({".pixelart", ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"})
_GATE_OPS = {
    ">=": lambda a, t: a >= t,
    ">": lambda a, t: a > t,
    "<=": lambda a, t: a <= t,
    "<": lambda a, t: a < t,
    "==": lambda a, t: a == t,
    "!=": lambda a, t: a != t,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _git_head_sha(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd or Path.cwd()),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _resolve_path(raw: str, repo_root: Path | None) -> Path:
    p = Path(raw)
    return (repo_root / p) if (not p.is_absolute() and repo_root is not None) else p


def collect_reproducibility(
    *,
    device: str = "cpu",
    batch_size: int = 16,
    precision: str = "fp32",
    code_sha: str | None = None,
) -> dict[str, Any]:
    use_cuda = device == "cuda" and torch.cuda.is_available()
    cuda_ver = torch.version.cuda if use_cuda else None
    cudnn_ver = (
        str(torch.backends.cudnn.version())
        if use_cuda and torch.backends.cudnn.is_available()
        else None
    )
    gpu_model = torch.cuda.get_device_name(0) if use_cuda else "cpu"
    return {
        "torch": str(torch.__version__),
        "cuda": cuda_ver,
        "cudnn": cudnn_ver,
        "gpu_model": gpu_model,
        "batch_size": int(batch_size),
        "precision": str(precision),
        "code_sha": code_sha or _git_head_sha(),
    }


# ----------------------------------------------------------------------
# Action 1: preflight
# ----------------------------------------------------------------------
def _verify_resume_roundtrip(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    cfg: Config,
    torch_device: torch.device,
    batch_size: int,
    in_ch: int,
    spatial: int,
) -> tuple[bool, float]:
    snap_buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, snap_buf)
    snap_buf.seek(0)
    restored = torch.load(snap_buf, map_location=torch_device, weights_only=False)

    model_b = build_model(cfg.model).to(torch_device)
    model_b.load_state_dict(restored["model"])
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-4)
    opt_b.load_state_dict(restored["optimizer"])

    x_next = torch.randn(batch_size, in_ch, spatial, spatial, device=torch_device)
    for m, o in ((model, opt), (model_b, opt_b)):
        m.train()
        o.zero_grad(set_to_none=True)
        y = m(x_next)
        yt = y[0] if isinstance(y, tuple) else y
        yt.float().pow(2).mean().backward()
        o.step()

    max_diff = max(
        float((p1.detach() - p2.detach()).abs().max().item())
        for p1, p2 in zip(model.parameters(), model_b.parameters(), strict=True)
    )
    return max_diff == 0.0, max_diff


def run_preflight(
    *,
    config_path: Path,
    out_dir: Path,
    device: str = "cpu",
    verify_resume: bool = True,
    code_sha: str | None = None,
) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    cfg = load_config(str(config_path))
    cfg_sha = sha256_file(config_path)

    use_cuda = device == "cuda" and torch.cuda.is_available()
    torch_device = torch.device("cuda" if use_cuda else "cpu")

    torch.manual_seed(42)
    model = build_model(cfg.model).to(torch_device)
    param_count = sum(p.numel() for p in model.parameters())

    buf = io.BytesIO()
    fp32_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    torch.save(fp32_state, buf)
    expected_artifact_bytes = int(buf.tell())

    in_ch = int(getattr(cfg.model, "in_channels", 3))
    patch_size = int(getattr(cfg.dataset, "input_size", 64))
    spatial = min(max(patch_size, 16), 64)
    batch_size = min(int(getattr(cfg.dataloader, "batch_size", 4)), 4)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(torch_device)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(batch_size, in_ch, spatial, spatial, device=torch_device)

    t0 = time.perf_counter()
    out = model(x)
    out_tensor = out[0] if isinstance(out, tuple) else out
    loss = out_tensor.float().pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if use_cuda:
        torch.cuda.synchronize(torch_device)
    unit_seconds = round(time.perf_counter() - t0, 6)
    vram_peak_mib = (
        round(torch.cuda.max_memory_allocated(torch_device) / (1024 * 1024), 3) if use_cuda else 0.0
    )

    resume_verified, resume_max_abs_diff = (
        _verify_resume_roundtrip(model, opt, cfg, torch_device, batch_size, in_ch, spatial)
        if verify_resume
        else (False, None)
    )

    ckpt_mode = str(getattr(cfg.training, "activation_checkpointing", "none") or "none")
    precision = "bf16" if bool(getattr(cfg.training, "use_amp", False)) and use_cuda else "fp32"
    receipt: dict[str, Any] = {
        "schema_version": "dok_preflight_receipt/v1",
        "project": "pixelarter",
        "code_sha": code_sha or _git_head_sha(),
        "config_path": str(config_path),
        "config_sha256": cfg_sha,
        "device": str(torch_device),
        "parameter_count": int(param_count),
        "expected_artifact_bytes": expected_artifact_bytes,
        "resume_verified": resume_verified,
        "resume_max_abs_diff": resume_max_abs_diff,
        "gpu_profile": {
            "gpu_model": torch.cuda.get_device_name(0) if use_cuda else "cpu",
            "vram_peak_mib": vram_peak_mib,
            "unit_seconds": unit_seconds,
            "ckpt_mode": ckpt_mode,
            "batch_size": int(getattr(cfg.dataloader, "batch_size", batch_size)),
            "precision": precision,
        },
        "notes": None,
    }
    _atomic_write_json(out_dir / "preflight_receipt.json", receipt)
    return receipt


# ----------------------------------------------------------------------
# Action 2: train
# ----------------------------------------------------------------------
def _verify_input_slot(slot_name: str, slot: Any, repo_root: Path | None) -> None:
    if not isinstance(slot, dict):
        raise ValueError(f"Invalid input slot {slot_name!r}")
    raw_path = slot.get("path")
    if not raw_path:
        return
    p = _resolve_path(str(raw_path), repo_root)
    if not p.exists():
        raise FileNotFoundError(f"Input slot {slot_name!r} path not found: {p}")
    expected_sha = slot.get("sha256")
    if p.is_file() and expected_sha:
        actual_sha = sha256_file(p)
        if actual_sha.lower() != str(expected_sha).lower():
            raise ValueError(
                f"Input slot {slot_name!r} sha256 mismatch for {p}: "
                f"expected {expected_sha}, got {actual_sha}"
            )


def validate_job_spec_files(spec: dict[str, Any], *, repo_root: Path | None = None) -> Path:
    """Fail-closed verification of config_sha256 and every input file sha256."""
    if spec.get("schema_version") != "dok_job_spec/v1":
        raise ValueError(f"Unsupported job_spec schema_version: {spec.get('schema_version')!r}")

    cfg_raw = spec.get("config_path")
    expected_cfg_sha = spec.get("config_sha256")
    if not cfg_raw or not expected_cfg_sha:
        raise ValueError("job_spec missing required config_path or config_sha256")

    cfg_path = _resolve_path(str(cfg_raw), repo_root)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    actual_cfg_sha = sha256_file(cfg_path)
    if actual_cfg_sha.lower() != str(expected_cfg_sha).lower():
        raise ValueError(
            f"config_sha256 mismatch for {cfg_path}: expected {expected_cfg_sha}, got {actual_cfg_sha}"
        )

    for slot_name, slot in (spec.get("inputs") or {}).items():
        _verify_input_slot(slot_name, slot, repo_root)
    return cfg_path


def _apply_dataset_override(config: Config, train_ds_path: Path | None) -> Config:
    if train_ds_path is None:
        return config
    if train_ds_path.is_dir():
        return dataclasses.replace(
            config, dataset=dataclasses.replace(config.dataset, data_dir=str(train_ds_path))
        )
    if hasattr(config.dataset, "manifest_path"):
        return dataclasses.replace(
            config, dataset=dataclasses.replace(config.dataset, manifest_path=str(train_ds_path))
        )
    return config


def _slot_path(inputs: dict[str, Any], name: str, repo_root: Path | None) -> Path | None:
    slot = inputs.get(name)
    if not isinstance(slot, dict) or not slot.get("path"):
        return None
    return _resolve_path(str(slot["path"]), repo_root)


def run_train_from_job_spec(
    *,
    job_spec_path: Path,
    out_dir: Path | None = None,
    control_dir: Path | None = None,
    repo_root: Path | None = None,
    train_fn: Any = train_loop,
) -> dict[str, Any]:
    if not job_spec_path.is_file():
        raise FileNotFoundError(f"DOK_JOB_SPEC_FILE not found: {job_spec_path}")

    spec = json.loads(job_spec_path.read_text(encoding="utf-8"))
    cfg_path = validate_job_spec_files(spec, repo_root=repo_root)
    config = load_config(str(cfg_path))
    inputs = spec.get("inputs") or {}

    if out_dir is not None:
        config = config.with_save_dir(str(out_dir))
    config = _apply_dataset_override(config, _slot_path(inputs, "train_dataset", repo_root))

    teacher_from = _slot_path(inputs, "teacher", repo_root)
    init_from = _slot_path(inputs, "init", repo_root)
    resume_state_from = _slot_path(inputs, "resume_state", repo_root)
    resume_from = (
        _slot_path(inputs, "resume_model", repo_root)
        or (Path(config.training.save_dir) / LATEST_CHECKPOINT)
        if resume_state_from is not None
        else None
    )

    prev_control = os.environ.get(CONTROL_DIR_ENV)
    try:
        if control_dir is not None:
            control_dir.mkdir(parents=True, exist_ok=True)
            os.environ[CONTROL_DIR_ENV] = str(control_dir)
        train_fn(
            config,
            resume_from=resume_from,
            resume_state_from=resume_state_from,
            init_from=init_from,
            teacher_from=teacher_from,
            max_train_seconds=spec.get("max_train_seconds"),
        )
    finally:
        if control_dir is not None:
            if prev_control is None:
                os.environ.pop(CONTROL_DIR_ENV, None)
            else:
                os.environ[CONTROL_DIR_ENV] = prev_control

    return {
        "status": "completed",
        "preflight_id": spec.get("preflight_id"),
        "save_dir": str(config.training.save_dir),
        "config_path": str(cfg_path),
    }


# ----------------------------------------------------------------------
# Action 3: eval -> compact eval_scorecard.json
# ----------------------------------------------------------------------
def _flatten_numeric(prefix: str, obj: Any, out: dict[str, float]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_numeric(key, v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)


def _ingest_lab_dir(
    lab_dir: Path,
    slices: dict[str, dict[str, Any]],
    metrics: dict[str, float],
    model_a: str | None,
    model_b: str | None,
) -> tuple[str, list[str]]:
    report_files = sorted(
        p.relative_to(lab_dir).as_posix()
        for p in lab_dir.rglob("*")
        if p.is_file() and p.name != "lab-data.js"
    )
    digest_path = lab_dir / "ai_digest.json"
    if digest_path.is_file():
        digest = json.loads(digest_path.read_text(encoding="utf-8"))
        for slice_key in EVAL_SLICE_KEYS:
            if isinstance(digest.get(slice_key), dict):
                slices[slice_key].update(digest[slice_key])
        if isinstance(digest.get("metrics"), dict):
            _flatten_numeric("", digest["metrics"], metrics)
    if model_a and model_b and (lab_dir / "lab-data.js").is_file():
        sel = selective_report(lab_dir, model_a, model_b)
        if isinstance(sel, dict):
            _flatten_numeric("selective", sel.get("summary", sel), metrics)
    return str(lab_dir), report_files


def _evaluate_gates(
    gates_spec: list[dict[str, Any]] | None, metrics: dict[str, float]
) -> list[dict[str, Any]]:
    evaluated: list[dict[str, Any]] = []
    for g in gates_spec or []:
        m_name = str(g["metric"])
        op = str(g["op"])
        threshold = float(g["threshold"])
        actual = metrics.get(m_name)
        passed = bool(actual is not None and _GATE_OPS[op](float(actual), threshold))
        evaluated.append(
            {
                "metric": m_name,
                "op": op,
                "threshold": threshold,
                "actual": float(actual) if actual is not None else None,
                "passed": passed,
                "required": bool(g.get("required", True)),
            }
        )
    return evaluated


def build_eval_scorecard(
    *,
    out_dir: Path,
    model_id: str | None = None,
    model_alias: str | None = None,
    eval_dataset_id: str | None = None,
    lab_dir: Path | None = None,
    model_a: str | None = None,
    model_b: str | None = None,
    slice_metrics: dict[str, dict[str, Any]] | None = None,
    gates_spec: list[dict[str, Any]] | None = None,
    device: str = "cpu",
    batch_size: int = 16,
    precision: str = "fp32",
    code_sha: str | None = None,
    owner_verdict: str = "pending",
    owner_notes: str | None = None,
) -> dict[str, Any]:
    slices: dict[str, dict[str, Any]] = {k: {} for k in EVAL_SLICE_KEYS}
    metrics: dict[str, float] = {}
    report_bundle_uri: str | None = None
    report_bundle_files: list[str] = []

    if lab_dir is not None and lab_dir.is_dir():
        report_bundle_uri, report_bundle_files = _ingest_lab_dir(
            lab_dir, slices, metrics, model_a, model_b
        )

    for s_name, s_vals in (slice_metrics or {}).items():
        slices.setdefault(s_name, {}).update(s_vals)
    for s_name, s_vals in slices.items():
        if s_vals:
            _flatten_numeric(s_name, s_vals, metrics)

    if not metrics:
        raise ValueError(
            "No numeric evaluation metrics found; provide --lab-dir with ai_digest.json or --metrics-json"
        )

    scorecard: dict[str, Any] = {
        "schema_version": "dok_eval_scorecard/v1",
        "project": "pixelarter",
        "model_id": model_id,
        "model_alias": model_alias or model_b or model_a,
        "eval_dataset_id": eval_dataset_id,
        "metrics": metrics,
        "slices": {k: v for k, v in slices.items() if v},
        "gates": _evaluate_gates(gates_spec, metrics),
        "reproducibility": collect_reproducibility(
            device=device,
            batch_size=batch_size,
            precision=precision,
            code_sha=code_sha,
        ),
        "report_bundle_uri": report_bundle_uri,
        "report_bundle_files": report_bundle_files,
        "owner_verdict": owner_verdict,
        "owner_notes": owner_notes,
    }
    _atomic_write_json(out_dir / "eval_scorecard.json", scorecard)
    return scorecard


# ----------------------------------------------------------------------
# Action 4: export_split_manifest
# ----------------------------------------------------------------------
def _row_to_manifest_item(
    row: dict[str, Any], *, base: Path, default_dataset: str
) -> dict[str, Any]:
    rel_path = row.get("path") or row.get("rel_path")
    item_hash = row.get("item_hash") or row.get("sha256")
    if not item_hash and rel_path:
        candidate = base / str(rel_path)
        if candidate.is_file():
            item_hash = sha256_file(candidate)
    if not item_hash:
        canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        item_hash = hashlib.sha256(canonical).hexdigest()

    group_id = row.get("group_id") or row.get("family_id") or source_group(row) or None
    author_id = row.get("author_id") or row.get("artist") or row.get("author") or None
    phash = row.get("perceptual_hash") or row.get("dhash") or None
    src_ds = row.get("source_dataset") or row.get("pool") or default_dataset
    return {
        "item_hash": str(item_hash).strip().lower(),
        "group_id": str(group_id).strip() if group_id else None,
        "author_id": str(author_id).strip() if author_id else None,
        "perceptual_hash": str(phash).strip() if phash else None,
        "source_dataset": str(src_ds).strip() if src_ds else None,
        "rel_path": str(rel_path) if rel_path else None,
    }


def _load_split_items(source: Path, default_dataset: str) -> list[dict[str, Any]]:
    if source.is_file() and source.suffix.lower() == ".jsonl":
        lines = [ln for ln in source.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        return [
            _row_to_manifest_item(json.loads(ln), base=source.parent, default_dataset=default_dataset)
            for ln in lines
        ]
    if source.is_file() and source.suffix.lower() == ".json":
        raw = json.loads(source.read_text(encoding="utf-8-sig"))
        rows = raw.get("samples") or raw.get("works") or raw.get("items") or []
        return [
            _row_to_manifest_item(row, base=source.parent, default_dataset=default_dataset)
            for row in rows
        ]
    if source.is_dir():
        return [
            {
                "item_hash": sha256_file(p),
                "group_id": None,
                "author_id": None,
                "perceptual_hash": None,
                "source_dataset": default_dataset,
                "rel_path": p.relative_to(source).as_posix(),
            }
            for p in sorted(source.rglob("*"))
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        ]
    raise ValueError(f"Unsupported split source: {source}")


def export_split_manifest(
    *,
    source: Path,
    name: str,
    split_role: str,
    out_path: Path,
    source_dataset: str | None = None,
    isolation_mode: str | None = None,
) -> dict[str, Any]:
    if not source.exists():
        raise FileNotFoundError(f"Split source not found: {source}")

    items = _load_split_items(source, source_dataset or name)
    if not items:
        raise ValueError(f"No items extracted from {source}")

    effective_isolation = isolation_mode or (
        "blind_locked"
        if split_role == "blind_reserve"
        else ("open" if split_role == "train" else "quarantined")
    )
    manifest: dict[str, Any] = {
        "schema_version": "dok_split_manifest/v1",
        "project": "pixelarter",
        "name": name,
        "split_role": split_role,
        "isolation_mode": effective_isolation,
        "source_uri": str(source),
        "notes": None,
        "items": items,
    }
    _atomic_write_json(out_path, manifest)
    return manifest


# ----------------------------------------------------------------------
# CLI entrypoint (`python -m pixelarter.dok_runner`)
# ----------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pixelarter.dok_runner",
        description="Universal dok_model_runner/v1 CLI adapter for Pixelarter.",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    p_pre = sub.add_parser("preflight", help="Run deterministic dry-run and write preflight_receipt.json")
    p_pre.add_argument("--config", type=Path, required=True)
    p_pre.add_argument("--out-dir", type=Path, default=None)
    p_pre.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_pre.add_argument("--skip-resume-check", action="store_true")

    p_train = sub.add_parser("train", help="Run training from DOK_JOB_SPEC_FILE")
    p_train.add_argument("--job-spec", type=Path, default=None)
    p_train.add_argument("--out-dir", type=Path, default=None)
    p_train.add_argument("--control-dir", type=Path, default=None)

    p_eval = sub.add_parser("eval", help="Build compact eval_scorecard.json")
    p_eval.add_argument("--out-dir", type=Path, default=None)
    p_eval.add_argument("--lab-dir", type=Path, default=None)
    p_eval.add_argument("--metrics-json", type=Path, default=None)
    p_eval.add_argument("--gates-json", type=Path, default=None)
    p_eval.add_argument("--model-id", type=str, default=None)
    p_eval.add_argument("--model-alias", type=str, default=None)
    p_eval.add_argument("--model-a", type=str, default=None)
    p_eval.add_argument("--model-b", type=str, default=None)
    p_eval.add_argument("--eval-dataset-id", type=str, default=None)
    p_eval.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_eval.add_argument("--batch-size", type=int, default=16)
    p_eval.add_argument("--precision", type=str, default="fp32")

    p_exp = sub.add_parser("export_split_manifest", help="Export split_manifest.json from Curator/dataset")
    p_exp.add_argument("--source", type=Path, required=True)
    p_exp.add_argument("--name", type=str, required=True)
    p_exp.add_argument(
        "--split-role",
        choices=("train", "val", "calib", "wild", "blind_reserve"),
        required=True,
    )
    p_exp.add_argument("--out", type=Path, default=None)
    p_exp.add_argument("--source-dataset", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    env_out = Path(os.environ[OUT_DIR_ENV]) if os.environ.get(OUT_DIR_ENV) else Path.cwd()

    if args.action == "preflight":
        receipt = run_preflight(
            config_path=args.config,
            out_dir=args.out_dir or env_out,
            device=args.device,
            verify_resume=not args.skip_resume_check,
        )
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        return 0

    if args.action == "train":
        spec_path = args.job_spec or (
            Path(os.environ[JOB_SPEC_ENV]) if os.environ.get(JOB_SPEC_ENV) else None
        )
        if spec_path is None:
            parser.error(f"Provide --job-spec or set {JOB_SPEC_ENV}")
        res = run_train_from_job_spec(
            job_spec_path=spec_path,
            out_dir=args.out_dir or (Path(os.environ[OUT_DIR_ENV]) if os.environ.get(OUT_DIR_ENV) else None),
            control_dir=args.control_dir
            or (Path(os.environ[CONTROL_DIR_ENV]) if os.environ.get(CONTROL_DIR_ENV) else None),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.action == "eval":
        slice_metrics = (
            json.loads(args.metrics_json.read_text(encoding="utf-8"))
            if args.metrics_json is not None
            else None
        )
        gates_spec = (
            json.loads(args.gates_json.read_text(encoding="utf-8"))
            if args.gates_json is not None
            else None
        )
        scorecard = build_eval_scorecard(
            out_dir=args.out_dir or env_out,
            model_id=args.model_id,
            model_alias=args.model_alias,
            eval_dataset_id=args.eval_dataset_id,
            lab_dir=args.lab_dir,
            model_a=args.model_a,
            model_b=args.model_b,
            slice_metrics=slice_metrics,
            gates_spec=gates_spec,
            device=args.device,
            batch_size=args.batch_size,
            precision=args.precision,
        )
        print(json.dumps(scorecard, indent=2, ensure_ascii=False))
        return 0

    out_path = args.out or (env_out / "split_manifest.json")
    manifest = export_split_manifest(
        source=args.source,
        name=args.name,
        split_role=args.split_role,
        out_path=out_path,
        source_dataset=args.source_dataset,
    )
    print(json.dumps({"status": "exported", "out": str(out_path), "items": len(manifest["items"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
