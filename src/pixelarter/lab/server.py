"""Local loopback HTTP server for interactive Python/CUDA Wild uploads in Pixelarter Lab."""

from __future__ import annotations

import base64
import hmac
import io
import json
import math
import os
import re
import secrets
import shutil
import threading
import time
import webbrowser
from datetime import UTC, datetime
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

import numpy as np
import torch
from PIL import Image, ImageOps

from pixelarter.inference.restoration import _source_palette
from pixelarter.ingest.analyzer import detect_integer_scale
from pixelarter.lab.cache import hash_palette_ordered, hash_rgb_bytes
from pixelarter.lab.metrics import wild_ab_diff, wild_model_metrics
from pixelarter.lab.registry import (
    ModelEntry,
    ModelRegistry,
    atomic_write_json,
    sha256_file,
)
from pixelarter.lab.runner import LabRunner, _jpeg_data_uri, _load_rgb, _png_data_uri
from pixelarter.lab.wild import WILD_SUITE_SCHEMA_VERSION, sample_grid_from_source

DEFAULT_LAB_HOST = "127.0.0.1"
DEFAULT_LAB_PORT = 8790
DEFAULT_PALETTE_LIMIT = 48
MAX_UPLOAD_BYTES = 26_214_400  # 25 MiB
MAX_GRID_DIM = 1024
MAX_GRID_CELLS = 262_144  # 512 x 512 logical cells
CHALLENGE_DETAIL = "Invalid or missing local lab token"
COOKIE_NAME = "pixelarter_lab_token"
SERVER_INFO_FILENAME = ".lab-server.json"
UPLOADS_INDEX_FILENAME = "uploads.json"
UPLOAD_ID_RE = re.compile(r"^u_[0-9a-f]{8,16}$")
CROP_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.png$")


class LabRequestError(ValueError):
    """Client-safe validation error mapped to HTTP 400/404."""

    def __init__(self, detail: str, status: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status = status


def detect_wild_cell_size(rgb: np.ndarray, max_scale: int = 16) -> int:
    """Estimate the pixel-art grid cell size (1..max_scale) for a clean or lossy Wild raster."""
    h, w = rgb.shape[:2]
    rgba = np.concatenate([rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
    exact_scale, _ = detect_integer_scale(rgba, max_scale=min(max_scale, 16))
    if exact_scale is not None and (w // exact_scale) * (h // exact_scale) <= MAX_GRID_CELLS:
        return int(exact_scale)

    dx = np.abs(np.diff(rgb.astype(np.int16), axis=1)).mean(axis=(0, 2))
    dy = np.abs(np.diff(rgb.astype(np.int16), axis=0)).mean(axis=(1, 2))

    best_scale = 1
    best_score = 1.42
    upper = min(max_scale, min(h, w) // 8)
    for scale in range(2, upper + 1):
        gw, gh = w // scale, h // scale
        if gw > MAX_GRID_DIM or gh > MAX_GRID_DIM or gw * gh > MAX_GRID_CELLS:
            continue
        score_x = _periodic_jump_ratio(dx, scale)
        score_y = _periodic_jump_ratio(dy, scale)
        score = 0.5 * (score_x + score_y)
        if score > best_score:
            best_score = score
            best_scale = scale

    if best_scale > 1:
        return best_scale
    if max(w, h) > 512 or w * h > MAX_GRID_CELLS:
        min_for_dim = math.ceil(max(w, h) / 384)
        min_for_area = math.ceil(math.sqrt((w * h) / MAX_GRID_CELLS))
        return min(32, max(2, min_for_dim, min_for_area))
    return 1


def _periodic_jump_ratio(profile: np.ndarray, scale: int) -> float:
    if profile.size < scale * 4:
        return 0.0
    mask = np.zeros(profile.size, dtype=bool)
    mask[scale - 1 :: scale] = True
    if not mask.any() or mask.all():
        return 0.0
    boundary = float(profile[mask].mean())
    interior = float(profile[~mask].mean())
    return boundary / max(interior, 0.35)


def default_sample_side(cell_size: int) -> int:
    """Default inner sample window side to avoid blurry/ringing cell borders on upscales."""
    return max(2, cell_size // 2) if cell_size >= 4 else max(1, cell_size)


def fit_wild_palette(
    source_rgb: np.ndarray,
    sampled_rgb: np.ndarray,
    limit: int = DEFAULT_PALETTE_LIMIT,
) -> list[list[int]]:
    """Fit an auto-palette up to `limit` colors with rare high-contrast accent rescue."""
    clamped = max(2, min(256, int(limit)))
    cells = sampled_rgb.reshape(-1, 3)
    pil_src = Image.fromarray(source_rgb, mode="RGB")
    base = _source_palette(pil_src, cells, clamped)
    rescued = _rescue_rare_accents(cells, base, clamped)
    order = np.argsort(rescued @ np.array([0.2126, 0.7152, 0.0722]), kind="stable")
    return [[int(c[0]), int(c[1]), int(c[2])] for c in rescued[order]]


def _rescue_rare_accents(cells: np.ndarray, palette: np.ndarray, limit: int) -> np.ndarray:
    if len(palette) == 0:
        return np.array([[0, 0, 0]], dtype=np.uint8)
    uniq = np.unique(cells, axis=0)
    if len(uniq) <= len(palette):
        return palette
    out = palette.copy()
    max_rescues = max(1, min(4, limit // 8))
    for _ in range(max_rescues):
        diffs = uniq[:, None, :].astype(np.float32) - out[None, :, :].astype(np.float32)
        dists = np.sqrt(np.sum(diffs * diffs, axis=-1))
        min_dists = dists.min(axis=1)
        worst_idx = int(np.argmax(min_dists))
        if float(min_dists[worst_idx]) <= 38.0:
            break
        accent = uniq[worst_idx]
        if len(out) < limit:
            out = np.vstack([out, accent[None, :]])
        else:
            p_diffs = out[:, None, :].astype(np.float32) - out[None, :, :].astype(np.float32)
            p_dists = np.sqrt(np.sum(p_diffs * p_diffs, axis=-1))
            np.fill_diagonal(p_dists, np.inf)
            replace_slot = int(np.argmin(p_dists.min(axis=1)))
            out[replace_slot] = accent
    return np.unique(out, axis=0)


def _decode_uploaded_rgb(raw_bytes: bytes) -> tuple[np.ndarray, str]:
    if not raw_bytes:
        raise LabRequestError("Пустой файл изображения.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise LabRequestError("Файл превышает лимит 25 МиБ.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "PNG").upper()
            transposed = ImageOps.exif_transpose(img)
            if transposed.mode in ("RGBA", "LA") or "transparency" in transposed.info:
                rgba = np.asarray(transposed.convert("RGBA"), dtype=np.float32)
                alpha = rgba[:, :, 3:4] / 255.0
                bg = np.array([15.0, 18.0, 22.0], dtype=np.float32)
                comp = np.rint(rgba[:, :, :3] * alpha + bg * (1.0 - alpha)).clip(0, 255)
                rgb = np.ascontiguousarray(comp, dtype=np.uint8)
            else:
                rgb = np.ascontiguousarray(transposed.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise LabRequestError(
            "Не удалось декодировать изображение (ожидается PNG/JPEG/WebP)."
        ) from exc
    h, w = rgb.shape[:2]
    if h < 4 or w < 4:
        raise LabRequestError(f"Изображение слишком маленькое ({w}×{h}, минимум 4×4).")
    ext = ".jpg" if fmt == "JPEG" else ".png"
    return rgb, ext


def _validate_grid_params(
    src_w: int, src_h: int, cell_size: int, sample_side: int, palette_limit: int
) -> tuple[int, int]:
    if not 1 <= cell_size <= 32:
        raise LabRequestError("Шаг сетки (cell_size) должен быть от 1 до 32.")
    if not 1 <= sample_side <= cell_size:
        raise LabRequestError("Окно выборки (sample_side) должно быть от 1 до cell_size.")
    if not 2 <= palette_limit <= 256:
        raise LabRequestError("Лимит автопалитры должен быть от 2 до 256 цветов.")
    grid_w = src_w // cell_size
    grid_h = src_h // cell_size
    if grid_w < 2 or grid_h < 2:
        raise LabRequestError(f"Слишком крупный шаг {cell_size} для картинки {src_w}×{src_h}.")
    if grid_w > MAX_GRID_DIM or grid_h > MAX_GRID_DIM or grid_w * grid_h > MAX_GRID_CELLS:
        raise LabRequestError(
            f"Логическая сетка {grid_w}×{grid_h} превышает лимит стенда ({MAX_GRID_CELLS} ячеек). "
            "Увеличьте шаг сетки (cell_size)."
        )
    return grid_w, grid_h


def _clean_title(title: str | None, filename: str) -> str:
    raw = (title or "").strip()
    if not raw:
        stem = Path(filename or "upload").stem.strip()
        raw = stem or "Загруженный арт"
    return raw[:120]


class LabLiveWorkspace:
    """Thread-safe CUDA/PyTorch inference manager for interactive Wild uploads."""

    def __init__(
        self,
        lab_dir: Path,
        *,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.lab_dir = Path(lab_dir).resolve()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.runner = LabRunner(self.lab_dir, device=self.device, batch_size=self.batch_size)
        self.uploads_dir = self.lab_dir / "uploads"
        self.uploads_index_path = self.uploads_dir / UPLOADS_INDEX_FILENAME
        self._lock = threading.RLock()
        self._registry_mtime: float | None = None
        self._cached_registry: ModelRegistry | None = None

    def _registry(self) -> ModelRegistry:
        reg_path = self.lab_dir / "models.json"
        mtime = reg_path.stat().st_mtime if reg_path.is_file() else None
        if self._cached_registry is None or mtime != self._registry_mtime:
            self._cached_registry = self.runner.load_registry()
            self._registry_mtime = mtime
            self.runner._loaded_models.clear()
        return self._cached_registry

    def _load_uploads_index(self) -> list[dict[str, Any]]:
        if not self.uploads_index_path.is_file():
            return []
        try:
            raw = json.loads(self.uploads_index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        items = raw.get("uploads", []) if isinstance(raw, dict) else []
        return [
            item
            for item in items
            if isinstance(item, dict) and UPLOAD_ID_RE.fullmatch(str(item.get("id", "")))
        ]

    def _save_uploads_index(self, items: list[dict[str, Any]]) -> None:
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.uploads_index_path, {"schema_version": 1, "uploads": items})

    def curator_dir(self) -> Path | None:
        folder = self.lab_dir if (self.lab_dir / "curator.json").is_file() else self.lab_dir.parent / "curator"
        if folder.is_symlink() or (folder != self.lab_dir and self.lab_dir.name != "lab"):
            return None
        if (folder / "curator.json").is_file() and (folder / "curator-report.json").is_file():
            return folder
        return None

    def status_payload(self) -> dict[str, Any]:
        with self._lock:
            reg = self._registry()
            cuda_name = None
            if self.device == "cuda" and torch.cuda.is_available():
                cuda_name = torch.cuda.get_device_name(0)
            return {
                "ok": True,
                "app": "pixelarter_lab",
                "device": self.device,
                "cuda_name": cuda_name,
                "models_count": len(reg.models),
                "curator": self.curator_dir() is not None,
            }

    def state_payload(self, model_a: str | None = None, model_b: str | None = None) -> dict[str, Any]:
        with self._lock:
            reg = self._registry()
            def_a, def_b = reg.resolve_ab()
            sel_a = model_a or def_a
            sel_b = model_b or def_b
            uploads_ui = [
                self._evaluate_record(rec, reg, sel_a, sel_b)
                for rec in self._load_uploads_index()
                if (self.lab_dir / str(rec.get("source_rel", ""))).is_file()
            ]
            return {
                "status": self.status_payload(),
                "models": [m.to_dict() for m in reg.models],
                "default_a": def_a,
                "default_b": def_b,
                "uploads": uploads_ui,
            }

    def upload_image(
        self,
        *,
        raw_bytes: bytes,
        filename: str,
        title: str | None = None,
        model_a: str | None = None,
        model_b: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        src_rgb, ext = _decode_uploaded_rgb(raw_bytes)
        src_h, src_w = src_rgb.shape[:2]
        cell_size = detect_wild_cell_size(src_rgb)
        sample_side = default_sample_side(cell_size)
        palette_limit = DEFAULT_PALETTE_LIMIT
        grid_w, grid_h = _validate_grid_params(src_w, src_h, cell_size, sample_side, palette_limit)

        with self._lock:
            upload_id = f"u_{secrets.token_hex(5)}"
            item_dir = self.uploads_dir / upload_id
            item_dir.mkdir(parents=True, exist_ok=True)
            src_path = item_dir / f"source{ext}"
            if ext == ".jpg":
                src_path.write_bytes(raw_bytes)
                src_rgb = _load_rgb(src_path)
            else:
                Image.fromarray(src_rgb, mode="RGB").save(src_path, format="PNG")

            rec = self._build_upload_record(
                upload_id=upload_id,
                title=_clean_title(title, filename),
                filename=Path(filename or f"upload{ext}").name[:120],
                src_path=src_path,
                src_rgb=src_rgb,
                grid_w=grid_w,
                grid_h=grid_h,
                cell_size=cell_size,
                sample_side=sample_side,
                palette_limit=palette_limit,
            )
            reg = self._registry()
            def_a, def_b = reg.resolve_ab()
            ui_work = self._evaluate_record(
                rec, reg, model_a or def_a, model_b or def_b, auto_bookmark=True
            )

            records = self._load_uploads_index()
            records.insert(0, rec)
            self._save_uploads_index(records)

        return {
            "work": ui_work,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": self.device,
        }

    def recompute_upload(
        self,
        *,
        upload_id: str,
        cell_size: int | None = None,
        sample_side: int | None = None,
        palette_limit: int | None = None,
        model_a: str | None = None,
        model_b: str | None = None,
    ) -> dict[str, Any]:
        if not UPLOAD_ID_RE.fullmatch(upload_id or ""):
            raise LabRequestError("Некорректный идентификатор загрузки.")
        t0 = time.perf_counter()
        with self._lock:
            records = self._load_uploads_index()
            idx = next((i for i, r in enumerate(records) if r["id"] == upload_id), -1)
            if idx < 0:
                raise LabRequestError("Загрузка не найдена.", status=404)
            rec = records[idx]
            src_path = self.lab_dir / rec["source_rel"]
            if not src_path.is_file():
                raise LabRequestError("Исходный файл загрузки отсутствует на диске.", status=404)

            new_cell = int(rec["cell_size"] if cell_size is None else cell_size)
            new_sample = int(rec["sample_side"] if sample_side is None else sample_side)
            if cell_size is not None and sample_side is None and new_sample > new_cell:
                new_sample = default_sample_side(new_cell)
            new_limit = int(
                rec.get("palette_limit", DEFAULT_PALETTE_LIMIT)
                if palette_limit is None
                else palette_limit
            )

            src_rgb = _load_rgb(src_path)
            src_h, src_w = src_rgb.shape[:2]
            grid_w, grid_h = _validate_grid_params(src_w, src_h, new_cell, new_sample, new_limit)

            geom_changed = (new_cell != rec["cell_size"]) or (new_sample != rec["sample_side"])
            pal_changed = geom_changed or (new_limit != rec.get("palette_limit"))
            if geom_changed or pal_changed:
                rec = self._build_upload_record(
                    upload_id=upload_id,
                    title=rec["title"],
                    filename=rec.get("filename", src_path.name),
                    src_path=src_path,
                    src_rgb=src_rgb,
                    grid_w=grid_w,
                    grid_h=grid_h,
                    cell_size=new_cell,
                    sample_side=new_sample,
                    palette_limit=new_limit,
                    created_at=rec.get("created_at"),
                )
                records[idx] = rec
                self._save_uploads_index(records)

            reg = self._registry()
            def_a, def_b = reg.resolve_ab()
            ui_work = self._evaluate_record(
                rec,
                reg,
                model_a or def_a,
                model_b or def_b,
                auto_bookmark=geom_changed,
            )
            if geom_changed:
                records[idx] = rec
                self._save_uploads_index(records)

        return {
            "work": ui_work,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": self.device,
        }

    def delete_upload(self, upload_id: str) -> dict[str, Any]:
        if not UPLOAD_ID_RE.fullmatch(upload_id or ""):
            raise LabRequestError("Некорректный идентификатор загрузки.")
        with self._lock:
            records = self._load_uploads_index()
            remaining = [r for r in records if r["id"] != upload_id]
            if len(remaining) == len(records):
                raise LabRequestError("Загрузка не найдена.", status=404)
            self._save_uploads_index(remaining)
            target_dir = (self.uploads_dir / upload_id).resolve()
            if target_dir.is_relative_to(self.uploads_dir.resolve()) and target_dir.is_dir():
                shutil.rmtree(target_dir, ignore_errors=True)
        return {"deleted": upload_id}

    def promote_upload(
        self,
        *,
        upload_id: str,
        title: str | None = None,
        bookmark: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not UPLOAD_ID_RE.fullmatch(upload_id or ""):
            raise LabRequestError("Некорректный идентификатор загрузки.")
        with self._lock:
            records = self._load_uploads_index()
            rec = next((r for r in records if r["id"] == upload_id), None)
            if rec is None:
                raise LabRequestError("Загрузка не найдена.", status=404)
            src_path = self.lab_dir / rec["source_rel"]
            if not src_path.is_file():
                raise LabRequestError("Исходный файл загрузки отсутствует.", status=404)

            suite_path = self.lab_dir / "wild_suite.json"
            suite = self._load_or_init_wild_suite(suite_path)
            perm_id = self._next_wild_id(suite.get("works", []))
            dest_dir = self.lab_dir / "wild_promoted" / perm_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_src = dest_dir / f"source{src_path.suffix.lower() or '.png'}"
            shutil.copy2(src_path, dest_src)

            modes_dict: dict[str, Any] = {}
            for mode_name, mode_info in rec["modes"].items():
                src_grid = self.lab_dir / mode_info["rel_path"]
                dst_grid = dest_dir / mode_name / "input-grid.png"
                dst_grid.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_grid, dst_grid)
                modes_dict[mode_name] = {
                    "mode": mode_name,
                    "input_grid_path": str(dst_grid),
                    "raw_input_rgb_sha256": mode_info["raw_input_rgb_sha256"],
                    "png_file_sha256": mode_info["png_file_sha256"],
                    "width": rec["grid_width"],
                    "height": rec["grid_height"],
                }

            final_title = _clean_title(title, rec["title"])
            bookmarks = self._build_promoted_bookmarks(rec, final_title, bookmark)
            wild_entry = {
                "id": perm_id,
                "title": final_title,
                "source_path": str(dest_src),
                "source_sha256": sha256_file(dest_src),
                "grid_width": rec["grid_width"],
                "grid_height": rec["grid_height"],
                "cell_size": rec["cell_size"],
                "sample_side": rec["sample_side"],
                "palette_rgb": rec["palette_rgb"],
                "palette_sha256": rec["palette_sha256"],
                "modes": modes_dict,
                "bookmarks": bookmarks,
            }
            suite.setdefault("works", []).append(wild_entry)
            atomic_write_json(suite_path, suite)

            reg = self._registry()
            wild_ui, wild_digest = self.runner.evaluate_wild_suite(reg, suite, run_idempotency=True)
            self.runner.publish(reg, wild_ui=wild_ui, wild_digest=wild_digest, auto_paired=True)

            remaining = [r for r in records if r["id"] != upload_id]
            self._save_uploads_index(remaining)
            old_dir = (self.uploads_dir / upload_id).resolve()
            if old_dir.is_relative_to(self.uploads_dir.resolve()) and old_dir.is_dir():
                shutil.rmtree(old_dir, ignore_errors=True)

            promoted_card = next((w for w in wild_ui if str(w["id"]) == perm_id), wild_ui[-1])
            return {
                "promoted_work": promoted_card,
                "deleted_upload_id": upload_id,
            }

    def _load_or_init_wild_suite(self, suite_path: Path) -> dict[str, Any]:
        if suite_path.is_file():
            return json.loads(suite_path.read_text(encoding="utf-8"))
        return {
            "schema_version": WILD_SUITE_SCHEMA_VERSION,
            "suite_id": "wild",
            "default_mode": "medoid",
            "source_manifest": str(suite_path),
            "works": [],
        }

    def _next_wild_id(self, works: list[dict[str, Any]]) -> str:
        used = {str(w.get("id", "")) for w in works}
        nums = [int(x) for x in used if x.isdigit()]
        candidate = (max(nums) + 1) if nums else (len(works) + 1)
        while str(candidate) in used:
            candidate += 1
        return str(candidate)

    def _build_promoted_bookmarks(
        self,
        rec: dict[str, Any],
        title: str,
        bookmark: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        if isinstance(bookmark, dict) and "x" in bookmark and "y" in bookmark:
            size = max(8, min(64, int(bookmark.get("size", 32))))
            bx = max(0, min(max(0, rec["grid_width"] - size), int(bookmark["x"])))
            by = max(0, min(max(0, rec["grid_height"] - size), int(bookmark["y"])))
            lbl = str(bookmark.get("label") or f"Фрагмент · {title}")[:80]
            return [{"label": lbl, "x": bx, "y": by, "size": size}]
        return list(rec.get("bookmarks", []))

    def _build_upload_record(
        self,
        *,
        upload_id: str,
        title: str,
        filename: str,
        src_path: Path,
        src_rgb: np.ndarray,
        grid_w: int,
        grid_h: int,
        cell_size: int,
        sample_side: int,
        palette_limit: int,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        item_dir = self.uploads_dir / upload_id
        modes: dict[str, Any] = {}
        sampled_for_pal: np.ndarray | None = None
        for mode_name in ("medoid", "mean"):
            rgb = sample_grid_from_source(
                src_rgb,
                grid_w,
                grid_h,
                cell_size,
                sample_side,
                mode=mode_name,
            )
            if mode_name == "medoid":
                sampled_for_pal = rgb
            grid_png = item_dir / mode_name / "input-grid.png"
            grid_png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb, mode="RGB").save(grid_png, format="PNG")
            modes[mode_name] = {
                "rel_path": grid_png.relative_to(self.lab_dir).as_posix(),
                "raw_input_rgb_sha256": hash_rgb_bytes(rgb),
                "png_file_sha256": sha256_file(grid_png),
            }
        assert sampled_for_pal is not None
        palette_rgb = fit_wild_palette(src_rgb, sampled_for_pal, limit=palette_limit)
        pal_sha = hash_palette_ordered(np.asarray(palette_rgb, dtype=np.uint8))
        src_h, src_w = src_rgb.shape[:2]
        return {
            "id": upload_id,
            "title": title,
            "filename": filename,
            "created_at": created_at or datetime.now(UTC).isoformat(),
            "source_rel": src_path.relative_to(self.lab_dir).as_posix(),
            "source_sha256": sha256_file(src_path),
            "source_width": int(src_w),
            "source_height": int(src_h),
            "grid_width": int(grid_w),
            "grid_height": int(grid_h),
            "cell_size": int(cell_size),
            "sample_side": int(sample_side),
            "palette_limit": int(palette_limit),
            "palette_rgb": palette_rgb,
            "palette_sha256": pal_sha,
            "modes": modes,
            "bookmarks": [],
        }

    def _select_entries_for_live_eval(
        self,
        reg: ModelRegistry,
        alias_a: str | None,
        alias_b: str | None,
    ) -> list[ModelEntry]:
        wanted = {a for a in (alias_a, alias_b) if a}
        if not wanted:
            return list(reg.models[:2])
        selected = [m for m in reg.models if m.alias in wanted]
        return selected or list(reg.models[:2])

    def _evaluate_record(
        self,
        rec: dict[str, Any],
        reg: ModelRegistry,
        alias_a: str | None,
        alias_b: str | None,
        *,
        auto_bookmark: bool = False,
    ) -> dict[str, Any]:
        palette = np.asarray(rec["palette_rgb"], dtype=np.uint8)
        entries = self._select_entries_for_live_eval(reg, alias_a, alias_b)
        ui_modes: dict[str, Any] = {}
        hotspot_bm: dict[str, Any] | None = None

        for mode_name, mode_info in rec["modes"].items():
            grid_path = self.lab_dir / mode_info["rel_path"]
            input_rgb = _load_rgb(grid_path)
            preds: dict[str, np.ndarray] = {}
            ui_models: dict[str, Any] = {}
            for entry in entries:
                if not self.runner.entry_is_runnable(entry, reg):
                    continue
                _, proj = self.runner.infer_cached(entry, input_rgb, palette, None, registry=reg)
                _, second = self.runner.infer_cached(entry, proj, palette, None, registry=reg)
                metrics = wild_model_metrics(input_rgb, proj, second_pass_rgb=second)
                preds[entry.alias] = proj
                ui_models[entry.alias] = {"image": _png_data_uri(proj), "metrics": metrics}

            ab_info = None
            if alias_a in preds and alias_b in preds:
                ab_info = wild_ab_diff(preds[alias_a], preds[alias_b])
                if mode_name == "medoid" and ab_info.get("hotspot"):
                    hs = ab_info["hotspot"]
                    hotspot_bm = {
                        "label": "Макс. расхождение A≠B",
                        "x": int(hs["x"]),
                        "y": int(hs["y"]),
                        "size": min(32, rec["grid_width"], rec["grid_height"]),
                    }
            ui_modes[mode_name] = {
                "input_grid": _png_data_uri(input_rgb),
                "models": ui_models,
                "ab_diff": ab_info,
            }

        if (auto_bookmark or not rec.get("bookmarks")) and hotspot_bm is not None:
            rec["bookmarks"] = [hotspot_bm]

        return {
            "id": rec["id"],
            "title": rec["title"],
            "is_upload": True,
            "filename": rec.get("filename", ""),
            "source_image": _jpeg_data_uri(self.lab_dir / rec["source_rel"]),
            "source_width": rec["source_width"],
            "source_height": rec["source_height"],
            "grid_width": rec["grid_width"],
            "grid_height": rec["grid_height"],
            "cell_size": rec["cell_size"],
            "sample_side": rec["sample_side"],
            "palette_limit": rec.get("palette_limit", DEFAULT_PALETTE_LIMIT),
            "palette_size": len(rec["palette_rgb"]),
            "bookmarks": rec.get("bookmarks", []),
            "modes": ui_modes,
        }


def ensure_server_token_file(
    lab_dir: Path,
    *,
    host: str = DEFAULT_LAB_HOST,
    port: int = DEFAULT_LAB_PORT,
    token_file: Path | None = None,
    token: str | None = None,
) -> tuple[Path, str]:
    """Load or create the loopback server credentials file `<lab_dir>/.lab-server.json`."""
    lab_dir = Path(lab_dir).resolve()
    lab_dir.mkdir(parents=True, exist_ok=True)
    path = Path(token_file).resolve() if token_file else (lab_dir / SERVER_INFO_FILENAME)
    resolved_token = token
    if not resolved_token and path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            cand = saved.get("token") if isinstance(saved, dict) else None
            if (
                isinstance(cand, str)
                and 16 <= len(cand) <= 128
                and cand.isascii()
                and cand.isprintable()
            ):
                resolved_token = cand
        except (OSError, json.JSONDecodeError):
            resolved_token = None
    if not resolved_token:
        resolved_token = secrets.token_urlsafe(24)
    atomic_write_json(
        path,
        {
            "host": host,
            "port": int(port),
            "token": resolved_token,
            "pid": os.getpid(),
        },
    )
    return path, resolved_token


def _is_loopback_host(host_header: str | None) -> bool:
    if not host_header:
        return False
    host = host_header.strip().lower()
    if ":" in host and not host.startswith("["):
        host = host.split(":", 1)[0]
    return host in {"127.0.0.1", "localhost"}


def _is_allowed_origin(headers: Any, server_port: int) -> bool:
    sec_site = (headers.get("Sec-Fetch-Site") or "").strip().lower()
    if sec_site and sec_site not in {"same-origin", "none"}:
        return False
    origin = headers.get("Origin")
    if not origin:
        return True
    parsed = urlsplit(origin.strip())
    return (
        parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "localhost"}
        and (parsed.port or 80) == server_port
    )


def _extract_token(
    handler: BaseHTTPRequestHandler, *, allow_query: bool
) -> tuple[str | None, bool]:
    header_tok = handler.headers.get("X-Local-Lab-Token")
    if header_tok:
        return header_tok.strip(), False
    if allow_query:
        query_tok = parse_qs(urlsplit(handler.path).query).get("token", [None])[0]
        if query_tok:
            return query_tok, True
    raw_cookie = handler.headers.get("Cookie")
    if raw_cookie:
        jar = cookies.SimpleCookie()
        try:
            jar.load(raw_cookie)
        except cookies.CookieError:
            return None, False
        morsel = jar.get(COOKIE_NAME)
        if morsel and morsel.value:
            if not allow_query and handler.headers.get("X-Requested-With") != "PixelarterLab":
                return None, False
            return morsel.value, False
    return None, False


class _LabHTTPServer(ThreadingHTTPServer):
    """Loopback ThreadingHTTPServer holding workspace and token context."""

    def __init__(
        self,
        server_address: tuple[str, int],
        workspace: LabLiveWorkspace,
        token: str,
    ) -> None:
        self.workspace = workspace
        self.token = token
        self._next_check = 0.0
        self._collector: threading.Thread | None = None
        super().__init__(server_address, _LabRequestHandler)

    def service_actions(self) -> None:
        """Hourly catch-up while Lab is serving, even without a browser tab."""
        now = time.monotonic()
        if now < self._next_check:
            return
        self._next_check = now + 3600
        if self._collector and self._collector.is_alive():
            return
        folder = self.workspace.curator_dir()
        if folder is None or not (folder / "harvest.json").is_file():
            return
        from pixelarter.curator.harvest import refresh

        self._collector = threading.Thread(
            target=refresh, args=(folder,), kwargs={"automatic": True}, daemon=True
        )
        self._collector.start()


class _LabRequestHandler(BaseHTTPRequestHandler):
    server_version = "PixelarterLab/1.0"
    server: _LabHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send_json(self, status: int, payload: dict[str, Any], *, set_cookie: bool = False) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if set_cookie:
            self._write_auth_cookie()
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        *,
        set_cookie: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if set_cookie:
            self._write_auth_cookie()
        self.end_headers()
        self.wfile.write(data)

    def _write_auth_cookie(self) -> None:
        self.send_header(
            "Set-Cookie",
            f"{COOKIE_NAME}={self.server.token}; Path=/; HttpOnly; SameSite=Strict",
        )

    def _authorize(self, *, allow_query: bool) -> tuple[bool, bool]:
        if not _is_loopback_host(self.headers.get("Host")):
            self._send_json(403, {"detail": "Forbidden host header"})
            return False, False
        if not _is_allowed_origin(self.headers, self.server.server_port):
            self._send_json(403, {"detail": "Cross-origin request blocked"})
            return False, False
        provided, from_query = _extract_token(self, allow_query=allow_query)
        if not provided or not hmac.compare_digest(provided, self.server.token):
            self._send_json(401, {"detail": CHALLENGE_DETAIL})
            return False, False
        return True, from_query

    def _read_body_bytes(self, max_bytes: int) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise LabRequestError("Некорректный Content-Length.") from exc
        if length < 0 or length > max_bytes:
            raise LabRequestError("Размер запроса превышает допустимый лимит.", status=413)
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self) -> dict[str, Any]:
        raw = self._read_body_bytes(MAX_UPLOAD_BYTES + (MAX_UPLOAD_BYTES // 2))
        try:
            data = json.loads(raw.decode("utf-8") if raw else "{}")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LabRequestError("Ожидался корректный JSON.") from exc
        if not isinstance(data, dict):
            raise LabRequestError("Ожидался JSON-объект.")
        return data

    def do_GET(self) -> None:
        ok, set_cookie = self._authorize(allow_query=True)
        if not ok:
            return
        parsed = urlsplit(self.path)
        self._dispatch_get(parsed.path, parse_qs(parsed.query), set_cookie=set_cookie)

    def _dispatch_get(self, route: str, query: dict[str, list[str]], *, set_cookie: bool) -> None:
        ws = self.server.workspace
        if route.startswith("/curator/"):
            self._serve_curator(route, set_cookie)
        elif route == "/api/lab/status":
            self._send_json(200, ws.status_payload(), set_cookie=set_cookie)
        elif route == "/api/lab/state":
            ma = query.get("model_a", [None])[0]
            mb = query.get("model_b", [None])[0]
            self._send_json(200, ws.state_payload(ma, mb), set_cookie=set_cookie)
        elif route in ("/", "/index.html"):
            html = (
                files("pixelarter.lab.templates")
                .joinpath("lab-index.html")
                .read_text(encoding="utf-8")
            )
            self._send_bytes(
                200, html.encode("utf-8"), "text/html; charset=utf-8", set_cookie=set_cookie
            )
        elif route == "/lab-data.js":
            js_path = ws.lab_dir / "lab-data.js"
            data = (
                js_path.read_bytes()
                if js_path.is_file()
                else b"window.__PIXELARTER_LAB_DATA__ = null;\n"
            )
            self._send_bytes(200, data, "application/javascript; charset=utf-8", set_cookie=set_cookie)
        elif route.startswith("/crops/") and self._serve_crop(
            route.removeprefix("/crops/"), set_cookie
        ):
            return
        else:
            self._send_json(404, {"detail": "Not found"})

    def _serve_curator(self, route: str, set_cookie: bool) -> None:
        folder = self.server.workspace.curator_dir()
        if folder is None:
            self._send_json(404, {"detail": "Curator is not configured"})
            return
        from pixelarter.curator.build import template, votes

        match = re.fullmatch(r"/curator/images/([0-9a-f]{64}\.png)", route)
        if route == "/curator/":
            body, mime = template().encode(), "text/html; charset=utf-8"
        elif route == "/curator/curator-data.js":
            # Serve JSON as data, never execute a writable JS file from the workspace.
            report = json.loads((folder / "curator-report.json").read_text("utf-8"))
            report["votes"] = votes(folder)
            body = ("window.CURATOR=" + json.dumps(report).replace("<", "\\u003c") + ";").encode()
            mime = "application/javascript; charset=utf-8"
        elif match and (image := folder / "images" / match[1]).is_file() and image.resolve().parent == folder / "images":
            body, mime = image.read_bytes(), "image/png"
        else:
            self._send_json(404, {"detail": "Not found"})
            return
        self._send_bytes(200, body, mime, set_cookie=set_cookie)

    def _post_curator(self, route: str) -> None:
        folder = self.server.workspace.curator_dir()
        if folder is None:
            raise LabRequestError("Curator is not configured", status=404)
        from pixelarter.curator.build import add_png, annotate, build, review
        from pixelarter.curator.harvest import handle

        try:
            if route == "/api/curator/review":
                self._send_json(200, {"votes": review(folder, self._read_json())})
            elif route == "/api/curator/metadata":
                self._send_json(200, annotate(folder, self._read_json()))
            elif route in ("/api/curator/settings", "/api/curator/collect"):
                self._send_json(200, handle(folder, route.rsplit("/", 1)[1], self._read_json()))
            elif route == "/api/curator/build":
                self._send_json(200, build(folder))
            elif route == "/api/curator/upload":
                self._send_json(200, {"id": add_png(folder, self._read_body_bytes(MAX_UPLOAD_BYTES))})
            else:
                self._send_json(404, {"detail": "Not found"})
        except (ValueError, OSError) as exc:
            raise LabRequestError(str(exc)) from exc

    def _serve_crop(self, name: str, set_cookie: bool) -> bool:
        crop_file = (self.server.workspace.lab_dir / "crops" / name).resolve()
        if CROP_NAME_RE.fullmatch(name) and crop_file.is_file():
            self._send_bytes(200, crop_file.read_bytes(), "image/png", set_cookie=set_cookie)
            return True
        return False

    def do_POST(self) -> None:
        ok, _ = self._authorize(allow_query=False)
        if not ok:
            return
        parsed = urlsplit(self.path)
        try:
            self._dispatch_post(parsed.path, parse_qs(parsed.query))
        except LabRequestError as exc:
            self._send_json(exc.status, {"detail": exc.detail})
        except Exception as exc:
            self._send_json(500, {"detail": f"Ошибка Python-инференса: {exc}"})

    def _dispatch_post(self, route: str, query: dict[str, list[str]]) -> None:
        ws = self.server.workspace
        if route.startswith("/api/curator/"):
            self._post_curator(route)
        elif route == "/api/lab/upload":
            self._handle_upload(query)
        elif route == "/api/lab/recompute":
            body = self._read_json()
            res = ws.recompute_upload(
                upload_id=str(body.get("upload_id", "")),
                cell_size=body.get("cell_size"),
                sample_side=body.get("sample_side"),
                palette_limit=body.get("palette_limit"),
                model_a=body.get("model_a"),
                model_b=body.get("model_b"),
            )
            self._send_json(200, res)
        elif route == "/api/lab/delete":
            body = self._read_json()
            self._send_json(200, ws.delete_upload(str(body.get("upload_id", ""))))
        elif route == "/api/lab/promote":
            body = self._read_json()
            res = ws.promote_upload(
                upload_id=str(body.get("upload_id", "")),
                title=body.get("title"),
                bookmark=body.get("bookmark"),
            )
            self._send_json(200, res)
        else:
            self._send_json(404, {"detail": "Not found"})

    def _handle_upload(self, query: dict[str, list[str]]) -> None:
        ctype = (self.headers.get("Content-Type") or "").lower()
        if "application/json" in ctype:
            raw, filename, title, ma, mb = self._parse_json_upload()
        else:
            raw = self._read_body_bytes(MAX_UPLOAD_BYTES)
            raw_name = (
                self.headers.get("X-Upload-Filename") or query.get("filename", ["upload.png"])[0]
            )
            filename = unquote(raw_name)
            title = query.get("title", [None])[0]
            ma = query.get("model_a", [None])[0]
            mb = query.get("model_b", [None])[0]
        res = self.server.workspace.upload_image(
            raw_bytes=raw,
            filename=filename,
            title=title,
            model_a=ma,
            model_b=mb,
        )
        self._send_json(200, res)

    def _parse_json_upload(self) -> tuple[bytes, str, str | None, str | None, str | None]:
        body = self._read_json()
        b64 = str(body.get("data_base64", ""))
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            raw = base64.b64decode(b64, validate=False)
        except Exception as exc:
            raise LabRequestError("Некорректные base64-данные файла.") from exc
        return (
            raw,
            str(body.get("filename", "upload.png")),
            body.get("title"),
            body.get("model_a"),
            body.get("model_b"),
        )


def create_lab_http_server(
    workspace: LabLiveWorkspace,
    *,
    host: str = DEFAULT_LAB_HOST,
    port: int = DEFAULT_LAB_PORT,
    token: str,
) -> ThreadingHTTPServer:
    """Create a loopback-only HTTP server for Pixelarter Lab without starting its loop."""
    if host != "127.0.0.1":
        raise ValueError("Pixelarter Lab live server only binds to 127.0.0.1.")
    if not token or len(token) < 16:
        raise ValueError("A non-empty local lab token (>=16 chars) is required.")
    return _LabHTTPServer((host, int(port)), workspace, token)


def serve_lab(
    lab_dir: Path,
    *,
    host: str = DEFAULT_LAB_HOST,
    port: int = DEFAULT_LAB_PORT,
    device: str | None = None,
    batch_size: int = 16,
    token_file: Path | None = None,
    open_browser: bool = False,
) -> None:
    """Run the local interactive Pixelarter Lab HTTP server until interrupted."""
    workspace = LabLiveWorkspace(lab_dir, device=device, batch_size=batch_size)
    info_path, token = ensure_server_token_file(
        workspace.lab_dir,
        host=host,
        port=port,
        token_file=token_file,
    )
    with create_lab_http_server(workspace, host=host, port=port, token=token) as httpd:
        actual_port = httpd.server_port
        if actual_port != port:
            ensure_server_token_file(
                workspace.lab_dir,
                host=host,
                port=actual_port,
                token_file=info_path,
                token=token,
            )
        url = f"http://{host}:{actual_port}/?" + urlencode({"token": token})
        print(
            f"Pixelarter Lab live server listening on http://{host}:{actual_port}/ "
            f"(device={workspace.device}, credentials={info_path})",
            flush=True,
        )
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
