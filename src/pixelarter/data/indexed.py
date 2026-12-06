import os
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from random import choice, randint, random
from threading import Lock

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, default_collate

from pixelarter.config import DatasetConfig, DegradationConfig
from pixelarter.formats.pixelart import load_pixelart
from pixelarter.formats.png import hex_to_rgb
from pixelarter.palette.registry import get_builtin_palette

from .corpus import resolve_pixelart_sources
from .degradations import DegradationPipeline, bilinear_round_trip
from .single_pixel import apply_sparse_pixel_replacements, isolated_single_pixel_mask

SPARSE_REPLACEMENT_PROB = 0.15
SPARSE_REPLACEMENT_ANCHOR_PROB = 0.75
DETAIL_OVERSAMPLE_PROB = 0.35


def pixelart_files(directory: Path) -> Iterator[Path]:
    return (p for p in directory.rglob("*") if p.suffix.lower() == ".pixelart" and p.is_file())


def _context_axis(
    length: int,
    input_size: int,
    target_size: int,
    *,
    anchor: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    # Sample all possible target origins, including the edges. Center a smaller work in the target.
    if length < target_size:
        origin = -((target_size - length) // 2)
    elif anchor is not None:
        lo = max(0, anchor - target_size + 1)
        hi = min(length - target_size, anchor)
        origin = randint(lo, hi) if lo <= hi else randint(0, length - target_size)
    else:
        origin = randint(0, length - target_size)
    coords = np.arange(input_size) + origin - (input_size - target_size) // 2
    return coords.clip(0, length - 1), (coords >= 0) & (coords < length)


@dataclass(slots=True)
class _DecodedWork:
    indices: np.ndarray
    palette: np.ndarray
    transparent_index: int | None
    isolated_coords: np.ndarray

    def rgb(self, indices: np.ndarray) -> np.ndarray:
        rgb = self.palette[indices]
        if self.transparent_index is not None:
            rgb[indices == self.transparent_index] = 0  # Canonical render on black.
        return rgb

    def visible_mask(self) -> np.ndarray:
        if self.transparent_index is None:
            return np.ones(self.indices.shape, dtype=bool)
        return self.indices != self.transparent_index

    def visible_palette(self) -> np.ndarray:
        if self.transparent_index is None:
            return self.palette
        keep = np.arange(len(self.palette)) != self.transparent_index
        return self.palette[keep]

    @property
    def cache_bytes(self) -> int:
        # Allow 1 KiB per entry for array headers, the file signature and LRU bookkeeping.
        return self.indices.nbytes + self.palette.nbytes + self.isolated_coords.nbytes + 1024


def _decode_work(path: Path) -> _DecodedWork:
    try:
        work = load_pixelart(str(path))
        colors = (
            get_builtin_palette(work.palette_id) if work.palette_mode == "builtin" else work.palette
        )
        palette = np.array([hex_to_rgb(color) for color in colors], dtype=np.uint8)
        if not work.indices.size or work.indices.min() < 0 or work.indices.max() >= len(palette):
            raise ValueError("Grid is empty or contains an index outside the work palette")
        transparent = work.transparent_index
        if transparent is not None and not (
            type(transparent) is int and 0 <= transparent < len(palette)
        ):
            raise ValueError("transparent_index is outside the work palette or is not an integer")
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    work_rgb = palette[work.indices]
    if transparent is not None:
        vis = work.indices != transparent
        work_rgb[work.indices == transparent] = 0
    else:
        vis = np.ones(work.indices.shape, dtype=bool)
    isolated_coords = np.argwhere(isolated_single_pixel_mask(work_rgb, vis)).astype(np.int32)
    return _DecodedWork(work.indices, palette, transparent, isolated_coords)


def _file_signature(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class _WorkCache:
    def __init__(self, limit_bytes: int):
        self.limit_bytes = limit_bytes
        self._reset()

    def _reset(self) -> None:
        self._pid = os.getpid()
        self._lock = Lock()
        self._used_bytes = 0
        self._entries: OrderedDict[Path, tuple[tuple[int, ...], _DecodedWork]] = OrderedDict()

    def __reduce__(self):
        # Spawned DataLoader workers start empty, even if the parent sampled a work.
        return type(self), (self.limit_bytes,)

    def load(self, path: Path) -> _DecodedWork:
        if not self.limit_bytes:
            return _decode_work(path)
        if self._pid != os.getpid():
            # A forked worker may inherit a populated cache or a lock held by the parent.
            self._reset()
        with self._lock:
            return self._load_cached(path)

    def _load_cached(self, path: Path) -> _DecodedWork:
        signature = _file_signature(path)
        entry = self._entries.get(path)
        if entry is not None:
            cached_signature, cached_work = entry
            if cached_signature == signature:
                self._entries.move_to_end(path)
                return cached_work
            del self._entries[path]
            self._used_bytes -= cached_work.cache_bytes

        work = _decode_work(path)
        size = work.cache_bytes
        if size > self.limit_bytes or _file_signature(path) != signature:
            return work

        while self._used_bytes + size > self.limit_bytes:
            _, (_, oldest) = self._entries.popitem(last=False)
            self._used_bytes -= oldest.cache_bytes
        self._entries[path] = (signature, work)
        self._used_bytes += size
        return work


class IndexedPixelartDataset(Dataset):
    """Sample one work, then one clean logical target and its surrounding degraded RGB context."""

    def __init__(self, config: DatasetConfig, degradation_config: DegradationConfig):
        self.input_size = config.input_size
        self.target_size = config.target_size
        if not 0 < self.target_size <= self.input_size:
            raise ValueError("Expected 0 < target_size <= input_size")
        self.epoch_length = config.epoch_length
        self.pipeline = DegradationPipeline(degradation_config)
        cache_mib = getattr(config, "pixelart_cache_mib", DatasetConfig.pixelart_cache_mib)
        if type(cache_mib) is not int or cache_mib < 0:
            raise ValueError("pixelart_cache_mib must be a nonnegative integer")
        self._cache = _WorkCache(cache_mib * 1024**2)
        manifest_path = getattr(config, "manifest_path", None)
        self.image_paths = resolve_pixelart_sources(config.data_dir, manifest_path=manifest_path)
        if not self.image_paths:
            source_desc = manifest_path or config.data_dir
            raise ValueError(f"No .pixelart works found in {source_desc}")

    def __len__(self) -> int:
        return self.epoch_length

    def _select_patch_anchor(
        self, work: _DecodedWork
    ) -> tuple[np.ndarray | None, int | None, int | None]:
        if self.pipeline.uses_sparse_replacements() and random() < SPARSE_REPLACEMENT_PROB:
            corrupted, replacements = apply_sparse_pixel_replacements(
                work.rgb(work.indices),
                work.visible_mask(),
                mode="mixed",
                palette=work.visible_palette(),
            )
            if replacements:
                if random() < SPARSE_REPLACEMENT_ANCHOR_PROB:
                    picked = choice(replacements)
                    return corrupted, picked.y, picked.x
                return corrupted, None, None
        elif (
            self.pipeline.uses_detail_oversampling()
            and len(work.isolated_coords) > 0
            and random() < DETAIL_OVERSAMPLE_PROB
        ):
            chosen_idx = randint(0, len(work.isolated_coords) - 1)
            return None, int(work.isolated_coords[chosen_idx, 0]), int(work.isolated_coords[chosen_idx, 1])
        return None, None, None

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if not -len(self) <= idx < len(self):
            raise IndexError(idx)
        work = self._cache.load(choice(self.image_paths))
        height, width = work.indices.shape
        palette, transparent = work.palette, work.transparent_index

        sparse_corrupted_full, anchor_y, anchor_x = self._select_patch_anchor(work)

        ys, y_valid = _context_axis(height, self.input_size, self.target_size, anchor=anchor_y)
        xs, x_valid = _context_axis(width, self.input_size, self.target_size, anchor=anchor_x)
        indices = work.indices[np.ix_(ys, xs)]
        valid = y_valid[:, None] & x_valid
        if transparent is not None:
            indices[~valid] = transparent
        rgb = work.rgb(indices)

        if sparse_corrupted_full is not None:
            context = sparse_corrupted_full[np.ix_(ys, xs)].copy()
            if transparent is not None:
                context[~valid] = 0
            degraded = Image.fromarray(context)
        else:
            reduced_size = self.pipeline.sample_rescale_size((width, height))
            if reduced_size is None:
                degraded = self.pipeline.apply_local(Image.fromarray(rgb))
            else:
                original = Image.fromarray(work.rgb(work.indices))
                resampled = bilinear_round_trip(original, reduced_size)
                context = np.asarray(resampled)[np.ix_(ys, xs)].copy()
                if transparent is not None:
                    context[~valid] = 0
                degraded = Image.fromarray(context)

        start = (self.input_size - self.target_size) // 2
        center = slice(start, start + self.target_size)
        labels = torch.from_numpy(indices[center, center].astype(np.int64))
        transparent_index = -1 if transparent is None else transparent
        return {
            "input_rgb": F.to_tensor(degraded).float(),
            "target_rgb": F.to_tensor(rgb[center, center]).float(),
            "target_indices": labels,
            "palette": torch.from_numpy(palette).float().div_(255),
            "transparent_mask": labels == transparent_index,
            "transparent_index": torch.tensor(transparent_index, dtype=torch.long),
            "valid_mask": torch.from_numpy(valid[center, center].copy()),
        }


def collate_indexed_patches(samples: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack patches and pad only the palettes, keeping each work's local labels intact."""
    palettes = [sample["palette"] for sample in samples]
    batch = default_collate(
        [{k: v for k, v in sample.items() if k != "palette"} for sample in samples]
    )
    batch["palette"] = pad_sequence(palettes, batch_first=True)
    lengths = torch.tensor([len(palette) for palette in palettes])
    batch["palette_mask"] = torch.arange(batch["palette"].size(1)) < lengths[:, None]
    return batch
