"""
In-memory full-canvas Pass-1 teacher cache for Stage 8.2 Pass-2 distillation.

When `train_loop` trains `PaletteRefinerCNN` (`palette_refiner_cnn`) and `--init-weights` points
to a Pass-1 restoration checkpoint (e.g. `stage7-attractor-gated128x16`, `PolishedGatedCNN 128x16`),
`Pass1TeacherCache` runs tiled Pass-1 inference on full training works (85% `pseudo_pixelart_v2`
degraded + 15% clean 1x) and precomputes each restored canvas's `GlobalCanvasPalette`. Periodic
shard refreshes across epochs expose the Pass-2 student to diverse real Stage-7 residuals without
keeping the teacher resident in GPU VRAM during backward steps.
"""

from __future__ import annotations

import random
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from ..config import DegradationConfig, ModelConfig
from ..data.degradations import DegradationPipeline
from ..data.indexed import _decode_work
from ..inference.checkpoint import load_checkpoint
from ..models.factory import build_model, canonical_model_name
from ..models.palette_refiner import GlobalCanvasPalette, extract_global_canvas_palette

PASS1_TEACHER_ARCHS = frozenset(
    {
        "residual_cnn",
        "context_residual_cnn",
        "gated_residual_cnn",
        "polished_gated_cnn",
    }
)


def _extract_saved_model_dict(checkpoint: dict) -> tuple[dict | None, dict | None]:
    saved = checkpoint.get("config")
    if is_dataclass(saved):
        saved = asdict(saved)
    if not isinstance(saved, dict):
        return None, None
    model_dict = saved.get("model")
    dataset_dict = saved.get("dataset")
    return (
        model_dict if isinstance(model_dict, dict) else None,
        dataset_dict if isinstance(dataset_dict, dict) else None,
    )


def is_pass1_teacher_checkpoint(checkpoint: dict, student_model_name: str) -> bool:
    """Return True when `checkpoint` is a Pass-1 teacher for a `palette_refiner_cnn` student."""
    if canonical_model_name(student_model_name) != "palette_refiner_cnn":
        return False
    model_dict, _ = _extract_saved_model_dict(checkpoint)
    if not model_dict or "name" not in model_dict:
        return False
    try:
        teacher_arch = canonical_model_name(str(model_dict["name"]))
    except ValueError:
        return False
    return teacher_arch in PASS1_TEACHER_ARCHS


def load_pass1_teacher(
    checkpoint_path: str | Path,
    *,
    default_input_size: int = 64,
    default_target_size: int = 16,
) -> tuple[nn.Module, int, int]:
    """Instantiate and load a frozen Pass-1 teacher model from `checkpoint_path`."""
    checkpoint = load_checkpoint(checkpoint_path)
    model_dict, dataset_dict = _extract_saved_model_dict(checkpoint)
    if not model_dict:
        raise ValueError(f"Pass-1 teacher checkpoint {checkpoint_path} lacks saved model config")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Pass-1 teacher checkpoint {checkpoint_path} lacks model_state_dict")

    teacher = build_model(ModelConfig(**model_dict))
    teacher.load_state_dict(state, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    in_size = int(dataset_dict.get("input_size", default_input_size)) if dataset_dict else default_input_size
    tgt_size = int(dataset_dict.get("target_size", default_target_size)) if dataset_dict else default_target_size
    return teacher, in_size, tgt_size


@torch.inference_mode()
def infer_pass1_canvas_u8(
    teacher: nn.Module,
    image_u8: np.ndarray,
    *,
    window: int = 64,
    target: int = 16,
    device: torch.device,
    batch_size: int = 64,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Run tiled Pass-1 inference matching LabRunner/Space reflect padding and 8-bit output."""
    height, width = image_u8.shape[:2]
    before = (window - target) // 2
    after = window - target - before
    padded = np.pad(
        image_u8,
        ((before, after + (-height) % target), (before, after + (-width) % target), (0, 0)),
        mode="reflect",
    )
    tensor = torch.from_numpy(padded).permute(2, 0, 1).contiguous().float().div_(255.0)
    coords = [(y, x) for y in range(0, height, target) for x in range(0, width, target)]
    canvas = torch.empty((3, height, width), dtype=torch.float32)
    use_amp = amp_dtype is not None and device.type == "cuda"
    uses_polish = bool(getattr(teacher, "supports_polish_strength", False))

    for start in range(0, len(coords), batch_size):
        batch = coords[start : start + batch_size]
        tiles = torch.stack([tensor[:, y : y + window, x : x + window] for y, x in batch]).to(
            device
        )
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            preds = teacher(tiles, polish_strength=1.0) if uses_polish else teacher(tiles)
        preds_f = preds.float().cpu()
        top = (preds_f.shape[-2] - target) // 2
        left = (preds_f.shape[-1] - target) // 2
        for pred, (y, x) in zip(preds_f, batch, strict=True):
            h_tile, w_tile = min(target, height - y), min(target, width - x)
            canvas[:, y : y + h_tile, x : x + w_tile] = pred[
                :, top : top + h_tile, left : left + w_tile
            ]

    scaled = canvas.clamp_(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def _load_clean_work_rgb(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".pixelart":
        work = _decode_work(path)
        return work.rgb(work.indices)
    with Image.open(path) as img:
        return np.ascontiguousarray(img.convert("RGB"), dtype=np.uint8)


class Pass1TeacherCache:
    """Cached full-canvas Pass-1 teacher outputs + GlobalCanvasPalette across training works."""

    def __init__(
        self,
        teacher: nn.Module,
        image_paths: list[Path],
        *,
        window: int = 64,
        target: int = 16,
        clean_teacher_prob: float = 0.16,
        tile_batch_size: int = 64,
    ) -> None:
        self.teacher = teacher.cpu().eval()
        self.image_paths = list(image_paths)
        self.window = int(window)
        self.target = int(target)
        self.clean_teacher_prob = float(clean_teacher_prob)
        self.tile_batch_size = int(tile_batch_size)
        self.degrader = DegradationPipeline(DegradationConfig(profile="pseudo_pixelart_v2"))
        self._entries: dict[Path, tuple[np.ndarray, GlobalCanvasPalette]] = {}
        self._shard_cursor = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, path: Path) -> tuple[np.ndarray, GlobalCanvasPalette] | None:
        return self._entries.get(path)

    def _render_one(
        self,
        path: Path,
        device: torch.device,
        amp_dtype: torch.dtype | None,
    ) -> tuple[np.ndarray, GlobalCanvasPalette]:
        clean_u8 = _load_clean_work_rgb(path)
        if random.random() < self.clean_teacher_prob:
            source_u8 = clean_u8
        else:
            degraded_img = self.degrader.apply(Image.fromarray(clean_u8, mode="RGB"))
            source_u8 = np.ascontiguousarray(degraded_img.convert("RGB"), dtype=np.uint8)
        pass1_u8 = infer_pass1_canvas_u8(
            self.teacher,
            source_u8,
            window=self.window,
            target=self.target,
            device=device,
            batch_size=self.tile_batch_size,
            amp_dtype=amp_dtype,
        )
        global_pal = extract_global_canvas_palette(pass1_u8)
        return pass1_u8, global_pal

    def populate_all(
        self,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        """Populate full-canvas Pass-1 outputs for all training works, then offload teacher."""
        if not self.image_paths:
            return
        self.teacher.to(device).eval()
        try:
            for path in self.image_paths:
                self._entries[path] = self._render_one(path, device, amp_dtype)
        finally:
            self.teacher.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def refresh_shard(
        self,
        device: torch.device,
        *,
        fraction: float = 0.25,
        amp_dtype: torch.dtype | None = None,
    ) -> int:
        """Refresh a rotating subset of works with fresh Pass-1 degradations."""
        n_total = len(self.image_paths)
        if n_total == 0 or fraction <= 0.0:
            return 0
        count = max(1, min(n_total, int(round(n_total * fraction))))
        indices = [(self._shard_cursor + offset) % n_total for offset in range(count)]
        self._shard_cursor = (self._shard_cursor + count) % n_total

        self.teacher.to(device).eval()
        try:
            for idx in indices:
                path = self.image_paths[idx]
                self._entries[path] = self._render_one(path, device, amp_dtype)
        finally:
            self.teacher.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return count
