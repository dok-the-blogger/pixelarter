"""Two-level content-addressed cache: raw model predictions vs palette projections."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

RAW_INFER_VERSION = "lab-raw-v1"
PROJECTION_VERSION = "lab-proj-v1"


def hash_rgb_bytes(rgb: np.ndarray) -> str:
    """Hash raw row-major uint8 RGB bytes (never compressed PNG bytes)."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB array, got {arr.shape}")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def hash_palette_ordered(palette: np.ndarray) -> str:
    """Hash an ordered (N, 3) uint8 palette so slot ordering is preserved."""
    arr = np.ascontiguousarray(palette, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) palette array, got {arr.shape}")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def hash_mask(visible_mask: np.ndarray) -> str:
    """Hash a boolean (H, W) visibility mask."""
    arr = np.ascontiguousarray(visible_mask, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected (H, W) visibility mask, got {arr.shape}")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _key_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class RawPredKey:
    """Cache key for level-1 network RGB prediction before palette projection."""

    weights_sha256: str
    input_rgb_sha256: str
    height: int
    width: int
    window: int
    target: int
    infer_version: str = RAW_INFER_VERSION
    polish_strength: float | None = None
    refine_mode: float | None = None
    batch_size: int = 16
    gate_threshold: float | None = None
    gate_high_threshold: float | None = None
    gate_max_component_pixels: int | None = None
    gate_bridge_guard_delta: float | None = None

    @property
    def digest(self) -> str:
        payload: dict[str, Any] = {
            "weights_sha256": self.weights_sha256,
            "input_rgb_sha256": self.input_rgb_sha256,
            "height": self.height,
            "width": self.width,
            "window": self.window,
            "target": self.target,
            "infer_version": self.infer_version,
        }
        # Preserve existing default entries. Different convolution batch shapes
        # can round marginal pixels differently, so isolate any new experiments.
        if self.batch_size != 16:
            payload["batch_size"] = self.batch_size
        if self.polish_strength is not None:
            payload["polish_strength"] = round(float(self.polish_strength), 6)
        if self.refine_mode is not None:
            payload["refine_mode"] = round(float(self.refine_mode), 6)
        if self.gate_threshold is not None:
            payload["gate_threshold"] = round(float(self.gate_threshold), 6)
        if self.gate_high_threshold is not None:
            payload["gate_high_threshold"] = round(float(self.gate_high_threshold), 6)
        if self.gate_max_component_pixels is not None:
            payload["gate_max_component_pixels"] = int(self.gate_max_component_pixels)
        if self.gate_bridge_guard_delta is not None:
            payload["gate_bridge_guard_delta"] = round(float(self.gate_bridge_guard_delta), 6)
        return _key_digest(payload)


@dataclass(frozen=True, slots=True)
class ProjectedKey:
    """Cache key for level-2 palette-projected RGB output."""

    raw_pred_digest: str
    palette_sha256: str
    mask_sha256: str
    proj_version: str = PROJECTION_VERSION

    @property
    def digest(self) -> str:
        return _key_digest(
            {
                "raw_pred_digest": self.raw_pred_digest,
                "palette_sha256": self.palette_sha256,
                "mask_sha256": self.mask_sha256,
                "proj_version": self.proj_version,
            }
        )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def project_to_palette(
    rgb: np.ndarray,
    palette: np.ndarray,
    visible_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Project an (H, W, 3) uint8 RGB image to nearest squared Euclidean palette RGB."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    pal = np.ascontiguousarray(palette, dtype=np.int32)
    h, w, _ = arr.shape
    vis = (
        np.ones((h, w), dtype=bool)
        if visible_mask is None
        else np.asarray(visible_mask, dtype=bool)
    )
    pixels = arr[vis].astype(np.int32)
    norms = (pal**2).sum(axis=1, dtype=np.int32)
    restored = np.empty(pixels.shape, dtype=np.uint8)
    chunk = max(1, 1_048_576 // max(1, len(pal)))
    for start in range(0, len(pixels), chunk):
        part = pixels[start : start + chunk]
        nearest = np.argmin(norms - 2 * (part @ pal.T), axis=1)
        restored[start : start + len(part)] = pal[nearest]
    out = np.zeros_like(arr)
    out[vis] = restored
    return out


class TwoLevelCache:
    """Content-addressed disk cache splitting raw model output from palette projection."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.raw_dir = self.root / "raw_pred"
        self.proj_dir = self.root / "projected"
        self.raw_hits = 0
        self.raw_misses = 0
        self.proj_hits = 0
        self.proj_misses = 0

    def _raw_path(self, key: RawPredKey) -> Path:
        d = key.digest
        return self.raw_dir / d[:2] / f"{d}.rgb"

    def _proj_path(self, key: ProjectedKey) -> Path:
        d = key.digest
        return self.proj_dir / d[:2] / f"{d}.rgb"

    def get_raw(self, key: RawPredKey) -> np.ndarray | None:
        path = self._raw_path(key)
        expected = key.height * key.width * 3
        if not path.is_file():
            return None
        raw = path.read_bytes()
        if len(raw) != expected:
            return None
        self.raw_hits += 1
        return np.frombuffer(raw, dtype=np.uint8).reshape(key.height, key.width, 3).copy()

    def put_raw(self, key: RawPredKey, rgb: np.ndarray) -> None:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.shape != (key.height, key.width, 3):
            raise ValueError(f"Expected {(key.height, key.width, 3)}, got {arr.shape}")
        _atomic_write_bytes(self._raw_path(key), arr.tobytes())

    def get_projected(self, key: ProjectedKey, height: int, width: int) -> np.ndarray | None:
        path = self._proj_path(key)
        expected = height * width * 3
        if not path.is_file():
            return None
        raw = path.read_bytes()
        if len(raw) != expected:
            return None
        self.proj_hits += 1
        return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()

    def put_projected(self, key: ProjectedKey, rgb: np.ndarray) -> None:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        _atomic_write_bytes(self._proj_path(key), arr.tobytes())

    def get_or_compute(
        self,
        raw_key: RawPredKey,
        palette: np.ndarray,
        visible_mask: np.ndarray | None,
        compute_raw_fn,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw_rgb, projected_rgb), computing only missing levels."""
        h, w = raw_key.height, raw_key.width
        vis = (
            np.ones((h, w), dtype=bool)
            if visible_mask is None
            else np.asarray(visible_mask, dtype=bool)
        )
        proj_key = ProjectedKey(
            raw_pred_digest=raw_key.digest,
            palette_sha256=hash_palette_ordered(palette),
            mask_sha256=hash_mask(vis),
        )
        raw_rgb = self.get_raw(raw_key)
        if raw_rgb is None:
            self.raw_misses += 1
            raw_rgb = np.ascontiguousarray(compute_raw_fn(), dtype=np.uint8)
            self.put_raw(raw_key, raw_rgb)
        proj_rgb = self.get_projected(proj_key, h, w)
        if proj_rgb is None:
            self.proj_misses += 1
            proj_rgb = project_to_palette(raw_rgb, palette, vis)
            self.put_projected(proj_key, proj_rgb)
        return raw_rgb, proj_rgb

    def stats(self) -> dict[str, int]:
        return {
            "raw_hits": self.raw_hits,
            "raw_misses": self.raw_misses,
            "proj_hits": self.proj_hits,
            "proj_misses": self.proj_misses,
        }
