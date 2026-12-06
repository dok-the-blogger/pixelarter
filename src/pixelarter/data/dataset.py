import random
from pathlib import Path

import numpy as np
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .degradations import DegradationPipeline, bilinear_round_trip
from .indexed import (
    SPARSE_REPLACEMENT_ANCHOR_PROB,
    SPARSE_REPLACEMENT_PROB,
    IndexedPixelartDataset,
    collate_indexed_patches,
    pixelart_files,
)
from .single_pixel import choose_replacement_color, sample_replacement_count

__all__ = ["IndexedPixelartDataset", "PixelartDataset", "collate_indexed_patches"]


def _sample_raster_replacements(
    arr: np.ndarray,
) -> list[tuple[int, int, tuple[int, int, int]]]:
    h, w, _ = arr.shape
    area = h * w
    target_count = sample_replacement_count(area)
    if target_count <= 0:
        return []
    target_count = min(target_count, area)
    unique = np.unique(arr.reshape(-1, 3), axis=0)
    palette_colors = [(int(c[0]), int(c[1]), int(c[2])) for c in unique]
    selected = random.sample(range(area), k=target_count)
    replacements: list[tuple[int, int, tuple[int, int, int]]] = []
    for flat_idx in selected:
        ry, rx = divmod(flat_idx, w)
        orig = (int(arr[ry, rx, 0]), int(arr[ry, rx, 1]), int(arr[ry, rx, 2]))
        new_rgb, _ = choose_replacement_color(orig, palette_colors, "mixed")
        replacements.append((ry, rx, new_rgb))
    return replacements


class PixelartDataset(Dataset):
    """RGB training pairs. Prefer canonical works when the directory also contains previews."""

    def __init__(self, config, degradation_config):
        self.cfg = config
        self.data_dir = Path(self.cfg.data_dir)
        self.input_size = self.cfg.input_size
        self.target_size = self.cfg.target_size
        self.epoch_length = self.cfg.epoch_length
        source_format = getattr(config, "source_format", "auto")
        if source_format not in {"auto", "pixelart", "raster"}:
            raise ValueError(f"Unknown dataset source_format: {source_format!r}")
        self.indexed_dataset = None
        has_manifest = bool(getattr(config, "manifest_path", None)) or (
            self.data_dir.is_file() and self.data_dir.suffix.lower() == ".jsonl"
        )
        if source_format == "pixelart" or (
            source_format == "auto"
            and (
                has_manifest
                or (self.data_dir.is_dir() and next(pixelart_files(self.data_dir), None) is not None)
            )
        ):
            self.indexed_dataset = IndexedPixelartDataset(config, degradation_config)
            self.image_paths = self.indexed_dataset.image_paths
            self.pipeline = self.indexed_dataset.pipeline
            return

        self.pipeline = DegradationPipeline(degradation_config)

        self.image_paths = sorted(
            path
            for path in self.data_dir.rglob("*")
            if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and path.is_file()
        )
        if not self.image_paths:
            raise ValueError(
                f"No training images found in {self.data_dir} (source_format={source_format})"
            )

    def __len__(self):
        return self.epoch_length

    def _sample_sparse_crop(
        self, img: Image.Image, w: int, h: int
    ) -> tuple[list[tuple[int, int, tuple[int, int, int]]] | None, int, int]:
        top = random.randint(0, h - self.input_size)
        left = random.randint(0, w - self.input_size)
        if not (self.pipeline.uses_sparse_replacements() and random.random() < SPARSE_REPLACEMENT_PROB):
            return None, top, left

        base = img if img.size == (w, h) else img.resize((w, h), Image.Resampling.NEAREST)
        replacements = _sample_raster_replacements(np.asarray(base))
        if not replacements:
            return None, top, left

        if random.random() < SPARSE_REPLACEMENT_ANCHOR_PROB:
            ry, rx, _ = random.choice(replacements)
            margin = (self.input_size - self.target_size) // 2
            t_lo = max(0, ry - (margin + self.target_size - 1))
            t_hi = min(h - self.input_size, ry - margin)
            l_lo = max(0, rx - (margin + self.target_size - 1))
            l_hi = min(w - self.input_size, rx - margin)
            if t_lo <= t_hi:
                top = random.randint(t_lo, t_hi)
            if l_lo <= l_hi:
                left = random.randint(l_lo, l_hi)
        return replacements, top, left

    def __getitem__(self, idx):
        if self.indexed_dataset is not None:
            sample = self.indexed_dataset[idx]
            return sample["input_rgb"], sample["target_rgb"]

        path = random.choice(self.image_paths)
        with Image.open(path) as source:
            img = source.convert("RGB")

        w, h = max(img.width, self.input_size), max(img.height, self.input_size)
        replacements, top, left = self._sample_sparse_crop(img, w, h)

        def crop(work):
            if work.size != (w, h):
                work = work.resize((w, h), Image.Resampling.NEAREST)
            return F.crop(work, top, left, self.input_size, self.input_size)

        clean_patch = crop(img)
        if replacements is not None:
            patch_arr = np.asarray(clean_patch).copy()
            for ry, rx, new_rgb in replacements:
                if top <= ry < top + self.input_size and left <= rx < left + self.input_size:
                    patch_arr[ry - top, rx - left] = new_rgb
            degraded_patch = Image.fromarray(patch_arr)
        else:
            reduced_size = self.pipeline.sample_rescale_size(img.size)
            if reduced_size is None:
                degraded_patch = self.pipeline.apply_local(clean_patch.copy())
            else:
                degraded_patch = crop(bilinear_round_trip(img, reduced_size))

        input_tensor = F.to_tensor(degraded_patch)
        target_tensor = F.to_tensor(clean_patch)
        center_crop = F.center_crop(target_tensor, [self.target_size, self.target_size])
        return input_tensor, center_crop
