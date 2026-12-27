import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, default_collate

from pixelarter.models.palette_refiner import (
    build_single_tile_stage82_palette,
    extract_global_canvas_palette,
)

from .degradations import DegradationPipeline, bilinear_round_trip, reflect_coords
from .indexed import (
    GLOBAL_PALETTE_DROPOUT_PROB,
    SPARSE_REPLACEMENT_ANCHOR_PROB,
    IndexedPixelartDataset,
    _build_selective_stroke_masks_v5,
    _hwc_uint8_to_tensor,
    _sampled_arc_gaps,
    _sampled_gaps,
    collate_indexed_patches,
    mcu_subwindow_bounds,
    pixelart_files,
)
from .pseudo_pixelart import detect_exterior_background_mask
from .single_pixel import choose_replacement_color, sample_replacement_count

__all__ = [
    "IndexedPixelartDataset",
    "PixelartDataset",
    "collate_indexed_patches",
    "collate_selective_refiner_batch",
]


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


def _raster_reflect_axis(
    length: int,
    input_size: int,
    target_size: int,
    anchor: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    if length <= target_size:
        origin = 0
    elif anchor is not None:
        lo = max(0, anchor - target_size + 1)
        hi = min(length - target_size, anchor)
        origin = random.randint(lo, hi) if lo <= hi else random.randint(0, length - target_size)
    else:
        origin = random.randint(0, length - target_size)
    raw = np.arange(input_size) + origin - (input_size - target_size) // 2
    return reflect_coords(raw, length), (raw >= 0) & (raw < length)


class PixelartDataset(Dataset):
    """RGB training pairs. Prefer canonical works when the directory also contains previews."""

    def __init__(self, config, degradation_config):
        self.cfg = config
        self.data_dir = Path(self.cfg.data_dir)
        self.input_size = self.cfg.input_size
        self.target_size = self.cfg.target_size
        self.epoch_length = self.cfg.epoch_length
        self._return_candidate_palette = False
        self._selective_refiner_mode = False
        self._candidate_palette_size = 64
        self._gap_anchor_prob = 0.0
        self._opening_anchor_prob = 0.0
        self._arc_anchor_share = 0.35
        self._emit_v6_masks = False
        self._teacher_cache: Any = None
        self._teacher_mix_prob = 0.38

        source_format = getattr(config, "source_format", "auto")
        if source_format not in {"auto", "pixelart", "raster"}:
            raise ValueError(f"Unknown dataset source_format: {source_format!r}")
        self.indexed_dataset = None
        self.stroke_visibility = False
        has_manifest = bool(getattr(config, "manifest_path", None)) or (
            self.data_dir.is_file() and self.data_dir.suffix.lower() == ".jsonl"
        )
        if source_format == "pixelart" or (
            source_format == "auto"
            and (
                has_manifest
                or (
                    self.data_dir.is_dir() and next(pixelart_files(self.data_dir), None) is not None
                )
            )
        ):
            self.indexed_dataset = IndexedPixelartDataset(config, degradation_config)
            self.image_paths = self.indexed_dataset.image_paths
            self.pipeline = self.indexed_dataset.pipeline
            return

        active_pools = [
            name
            for name, attr in (
                ("fonts_ui", "fonts_ui_pool_prob"),
                ("portraits_micro", "portraits_micro_pool_prob"),
                ("complex_silhouettes", "complex_silhouettes_pool_prob"),
            )
            if getattr(config, attr, 0.0)
        ]
        if active_pools:
            raise ValueError(
                f"{', '.join(active_pools)} sampling requires a labeled .pixelart manifest"
            )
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

    def enable_candidate_palette(self, palette_size: int = 64) -> None:
        self._return_candidate_palette = True
        self._candidate_palette_size = int(palette_size)
        if self.indexed_dataset is not None:
            self.indexed_dataset.enable_candidate_palette(palette_size=palette_size)

    def enable_selective_refiner(
        self,
        palette_size: int = 64,
        *,
        gap_anchor_prob: float = 0.0,
        opening_anchor_prob: float = 0.0,
        arc_anchor_share: float = 0.35,
        emit_v6_masks: bool = False,
    ) -> None:
        self._return_candidate_palette = True
        self._selective_refiner_mode = True
        self._candidate_palette_size = int(palette_size)
        self._gap_anchor_prob = float(gap_anchor_prob)
        self._opening_anchor_prob = float(opening_anchor_prob)
        self._arc_anchor_share = float(arc_anchor_share)
        self._emit_v6_masks = bool(emit_v6_masks)
        if self.indexed_dataset is not None:
            self.indexed_dataset.enable_selective_refiner(
                palette_size=palette_size,
                gap_anchor_prob=gap_anchor_prob,
                opening_anchor_prob=opening_anchor_prob,
                arc_anchor_share=arc_anchor_share,
                emit_v6_masks=emit_v6_masks,
            )

    def set_pass1_teacher_cache(self, cache: Any, *, real_mix_prob: float = 0.38) -> None:
        self._teacher_cache = cache
        self._teacher_mix_prob = float(real_mix_prob)
        if self.indexed_dataset is not None:
            self.indexed_dataset.set_pass1_teacher_cache(cache, real_mix_prob=real_mix_prob)

    def __len__(self):
        return self.epoch_length

    def _sample_sparse_crop(
        self, img: Image.Image, w: int, h: int
    ) -> tuple[list[tuple[int, int, tuple[int, int, int]]] | None, int, int]:
        top = random.randint(0, h - self.input_size)
        left = random.randint(0, w - self.input_size)
        sparse_prob = self.pipeline.sparse_replacement_prob()
        if not (sparse_prob > 0.0 and random.random() < sparse_prob):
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

    def _build_palette_conditioned_raster_item(
        self,
        path: Path,
        img: Image.Image,
        arr: np.ndarray,
        ys: np.ndarray,
        xs: np.ndarray,
        replacements,
        target_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        teacher_entry = (
            self._teacher_cache.get(path)
            if (self._teacher_cache is not None and random.random() < self._teacher_mix_prob)
            else None
        )
        if teacher_entry is not None:
            pass1_u8, global_pal = teacher_entry
            input_rgb = pass1_u8[np.ix_(ys, xs)].copy()
        else:
            if replacements:
                deg_work = arr.copy()
                for ry, rx, new_rgb in replacements:
                    deg_work[ry, rx] = new_rgb
            elif not self.pipeline.cfg.enabled:
                deg_work = arr
            else:
                deg_work = np.asarray(self.pipeline.apply(img), dtype=np.uint8)
            input_rgb = deg_work[np.ix_(ys, xs)].copy()
            global_pal = extract_global_canvas_palette(deg_work)
        use_global = None if random.random() < GLOBAL_PALETTE_DROPOUT_PROB else global_pal
        cand_np = build_single_tile_stage82_palette(
            input_rgb,
            palette_size=self._candidate_palette_size,
            global_palette=use_global,
        )
        return _hwc_uint8_to_tensor(input_rgb), target_t, torch.from_numpy(cand_np)

    def _build_selective_refiner_raster_item(
        self,
        path: Path,
        img: Image.Image,
        arr: np.ndarray,
        ys: np.ndarray,
        xs: np.ndarray,
        y_valid: np.ndarray,
        x_valid: np.ndarray,
        replacements,
        target_t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        entry = (
            self._teacher_cache.get_selective_entry(path)
            if (self._teacher_cache is not None and random.random() < self._teacher_mix_prob)
            else None
        )
        gaps = ()
        openings = ()
        arc_gaps = ()
        clean_arcs = ()
        line_tips = ()
        refine_mode = 0.0
        is_clean_source = False
        bleed_crop_u8: np.ndarray | None = None
        split_crop_u8: np.ndarray | None = None
        dither_crop_u8: np.ndarray | None = None
        isthmus_crop_u8: np.ndarray | None = None
        if entry is not None:
            f_raw_u8 = entry.pass1_u8[np.ix_(ys, xs)].copy()
            source_u8 = entry.source_u8[np.ix_(ys, xs)].copy()
            vis_full = torch.from_numpy(
                entry.visible_u8[np.ix_(ys, xs)].astype(np.float32)
            ).unsqueeze(0)
            use_global = (
                None if random.random() < GLOBAL_PALETTE_DROPOUT_PROB else entry.global_palette
            )
            cand_np = build_single_tile_stage82_palette(
                f_raw_u8,
                palette_size=self._candidate_palette_size,
                global_palette=use_global,
            )
            target_pal = entry.target_palette_f32.clone()
            f_raw_t = _hwc_uint8_to_tensor(f_raw_u8)
            source_t = _hwc_uint8_to_tensor(source_u8)
            gaps = entry.gaps
            openings = getattr(entry, "openings", ())
            arc_gaps = getattr(entry, "arc_gaps", ())
            clean_arcs = getattr(entry, "clean_arcs", ())
            line_tips = getattr(entry, "line_tips", ())
            refine_mode = float(getattr(entry, "refine_mode", 0.0))
            is_clean_source = bool(getattr(entry, "is_clean_source", False))
            bleed_u8 = getattr(entry, "bleed_mask_u8", None)
            split_u8 = getattr(entry, "bridge_split_mask_u8", None)
            dither_u8 = getattr(entry, "dither_mask_u8", None)
            isthmus_u8 = getattr(entry, "isthmus_mask_u8", None)
            bleed_crop_u8 = bleed_u8[np.ix_(ys, xs)].copy() if bleed_u8 is not None else None
            split_crop_u8 = split_u8[np.ix_(ys, xs)].copy() if split_u8 is not None else None
            dither_crop_u8 = dither_u8[np.ix_(ys, xs)].copy() if dither_u8 is not None else None
            isthmus_crop_u8 = isthmus_u8[np.ix_(ys, xs)].copy() if isthmus_u8 is not None else None
        else:
            if replacements:
                deg_work = arr.copy()
                for ry, rx, new_rgb in replacements:
                    deg_work[ry, rx] = new_rgb
            elif not self.pipeline.cfg.enabled:
                deg_work = arr
                is_clean_source = True
            else:
                deg_img, refine_mode, is_clean_source, bleed_b, split_b, dither_b, isthmus_b = (
                    self.pipeline.apply_with_stage12_masks(img)
                )
                deg_work = np.asarray(deg_img, dtype=np.uint8)
                if bleed_b is not None:
                    bleed_crop_u8 = bleed_b.astype(np.uint8, copy=False)[np.ix_(ys, xs)].copy()
                if split_b is not None:
                    split_crop_u8 = split_b.astype(np.uint8, copy=False)[np.ix_(ys, xs)].copy()
                if dither_b is not None:
                    dither_crop_u8 = dither_b.astype(np.uint8, copy=False)[np.ix_(ys, xs)].copy()
                if isthmus_b is not None:
                    isthmus_crop_u8 = isthmus_b.astype(np.uint8, copy=False)[np.ix_(ys, xs)].copy()
            patch_u8 = deg_work[np.ix_(ys, xs)].copy()
            use_global = (
                None
                if random.random() < GLOBAL_PALETTE_DROPOUT_PROB
                else extract_global_canvas_palette(deg_work)
            )
            cand_np = build_single_tile_stage82_palette(
                patch_u8,
                palette_size=self._candidate_palette_size,
                global_palette=use_global,
            )
            flat = arr.reshape(-1, 3)
            packed = (
                (flat[:, 0].astype(np.int32) << 16)
                | (flat[:, 1].astype(np.int32) << 8)
                | flat[:, 2].astype(np.int32)
            )
            _, first_idx = np.unique(packed, return_index=True)
            first_idx.sort()
            target_pal = (
                torch.from_numpy(np.ascontiguousarray(flat[first_idx]))
                .to(torch.float32)
                .div_(255.0)
            )
            f_raw_t = _hwc_uint8_to_tensor(patch_u8)
            source_t = f_raw_t.clone()
            vis_full = torch.ones((1, self.input_size, self.input_size), dtype=torch.float32)

        start = (self.input_size - self.target_size) // 2
        center = slice(start, start + self.target_size)
        t_ys, t_xs = ys[center], xs[center]
        t_yv, t_xv = y_valid[center], x_valid[center]
        (
            gap_mask,
            opening_mask,
            chord_mask,
            tip_mask,
            arc_gap_mask,
            clean_arc_mask,
        ) = _build_selective_stroke_masks_v5(
            gaps,
            openings,
            t_ys,
            t_xs,
            t_yv,
            t_xv,
            arc_gaps=arc_gaps,
            clean_arcs=clean_arcs,
            line_tips=line_tips,
        )
        out = {
            "f_raw": f_raw_t,
            "source_rgb": source_t,
            "visible_full": vis_full,
            "visible_target": vis_full[:, center, center].clone(),
            "target_rgb": target_t,
            "candidate_palette": torch.from_numpy(cand_np),
            "target_palette": target_pal,
            "gap_mask": gap_mask,
            "opening_mask": opening_mask,
            "chord_mask": chord_mask,
            "tip_mask": tip_mask,
            "arc_gap_mask": arc_gap_mask,
            "clean_arc_mask": clean_arc_mask,
            "refine_mode": torch.tensor(float(refine_mode), dtype=torch.float32),
            "is_clean_source": torch.tensor(1.0 if is_clean_source else 0.0, dtype=torch.float32),
            "sampled_gaps": _sampled_gaps(gaps, t_ys[t_yv], t_xs[t_xv]),
            "sampled_arc_gaps": _sampled_arc_gaps(arc_gaps, t_ys[t_yv], t_xs[t_xv]),
        }
        if self._emit_v6_masks:
            t_valid = np.outer(t_yv, t_xv)
            bleed_t = (
                (t_valid & (bleed_crop_u8[center, center] > 0)).astype(np.float32)
                if bleed_crop_u8 is not None
                else np.zeros((self.target_size, self.target_size), dtype=np.float32)
            )
            split_t = (
                (t_valid & (split_crop_u8[center, center] > 0)).astype(np.float32)
                if split_crop_u8 is not None
                else np.zeros((self.target_size, self.target_size), dtype=np.float32)
            )
            ext_bg_full = detect_exterior_background_mask(arr).astype(np.uint8)
            ext_bg_crop = ext_bg_full[np.ix_(t_ys, t_xs)]
            ext_bg_t = (t_valid & (ext_bg_crop > 0)).astype(np.float32)
            dither_t = (
                (t_valid & (dither_crop_u8[center, center] > 0)).astype(np.float32)
                if dither_crop_u8 is not None
                else np.zeros((self.target_size, self.target_size), dtype=np.float32)
            )
            isthmus_t = (
                (t_valid & (isthmus_crop_u8[center, center] > 0)).astype(np.float32)
                if isthmus_crop_u8 is not None
                else np.zeros((self.target_size, self.target_size), dtype=np.float32)
            )
            out["bleed_mask"] = torch.from_numpy(bleed_t).unsqueeze(0)
            out["bridge_split_mask"] = torch.from_numpy(split_t).unsqueeze(0)
            out["exterior_bg_mask"] = torch.from_numpy(ext_bg_t).unsqueeze(0)
            out["dither_mask"] = torch.from_numpy(dither_t).unsqueeze(0)
            out["isthmus_mask"] = torch.from_numpy(isthmus_t).unsqueeze(0)
        return out

    def _select_raster_anchor(
        self, path: Path, arr: np.ndarray
    ) -> tuple[list[tuple[int, int, tuple[int, int, int]]] | None, int | None, int | None]:
        if (
            self._selective_refiner_mode
            and self._teacher_cache is not None
            and (self._gap_anchor_prob > 0.0 or self._opening_anchor_prob > 0.0)
        ):
            entry = self._teacher_cache.get_selective_entry(path)
            if entry is not None:
                draw = random.random()
                arc_gaps = getattr(entry, "arc_gaps", ())
                if (entry.gaps or arc_gaps) and draw < self._gap_anchor_prob:
                    if arc_gaps and (not entry.gaps or random.random() < self._arc_anchor_share):
                        ag = random.choice(arc_gaps)
                        ay, ax = ag.arc_path[len(ag.arc_path) // 2]
                        return None, ay, ax
                    ay, ax = random.choice(entry.gaps).at(1)
                    return None, ay, ax
                if entry.openings and draw < self._gap_anchor_prob + self._opening_anchor_prob:
                    ay, ax = random.choice(entry.openings).at(1)
                    return None, ay, ax
        sparse_prob = self.pipeline.sparse_replacement_prob()
        if sparse_prob > 0.0 and random.random() < sparse_prob:
            replacements = _sample_raster_replacements(arr)
            if replacements and random.random() < SPARSE_REPLACEMENT_ANCHOR_PROB:
                ay, ax, _ = random.choice(replacements)
                return replacements, ay, ax
            return replacements, None, None
        return None, None, None

    def _get_reflect_mcu_item(
        self, path: Path, img: Image.Image
    ) -> tuple | dict[str, torch.Tensor]:
        arr = np.asarray(img)
        h, w, _ = arr.shape
        replacements, anchor_y, anchor_x = self._select_raster_anchor(path, arr)
        ys, y_valid = _raster_reflect_axis(h, self.input_size, self.target_size, anchor_y)
        xs, x_valid = _raster_reflect_axis(w, self.input_size, self.target_size, anchor_x)
        clean_rgb = arr[np.ix_(ys, xs)].copy()
        start = (self.input_size - self.target_size) // 2
        center = slice(start, start + self.target_size)
        target_t = _hwc_uint8_to_tensor(clean_rgb[center, center])

        if self._selective_refiner_mode:
            return self._build_selective_refiner_raster_item(
                path, img, arr, ys, xs, y_valid, x_valid, replacements, target_t
            )
        if self._return_candidate_palette:
            return self._build_palette_conditioned_raster_item(
                path, img, arr, ys, xs, replacements, target_t
            )

        if replacements:
            deg_work = arr.copy()
            for ry, rx, new_rgb in replacements:
                deg_work[ry, rx] = new_rgb
            input_rgb = deg_work[np.ix_(ys, xs)].copy()
        else:
            reduced_size = self.pipeline.sample_rescale_size((w, h))
            if reduced_size is not None:
                resampled = self.pipeline.degrade_rescaled_work(
                    bilinear_round_trip(img, reduced_size)
                )
                input_rgb = np.asarray(resampled)[np.ix_(ys, xs)].copy()
            else:
                cy0, cy1 = mcu_subwindow_bounds(ys, h)
                cx0, cx1 = mcu_subwindow_bounds(xs, w)
                deg_sub = np.asarray(
                    self.pipeline.apply_local(Image.fromarray(arr[cy0:cy1, cx0:cx1]))
                )
                input_rgb = deg_sub[np.ix_(ys - cy0, xs - cx0)].copy()
        return _hwc_uint8_tensor_or_f(input_rgb), target_t

    def _indexed_item(self, idx):
        sample = self.indexed_dataset[idx]
        if self._selective_refiner_mode:
            out = {
                "f_raw": sample["f_raw"],
                "source_rgb": sample["source_rgb"],
                "visible_full": sample["visible_full"],
                "visible_target": sample["visible_target"],
                "target_rgb": sample["target_rgb"],
                "candidate_palette": sample["candidate_palette"],
                "target_palette": sample["target_palette"],
                "gap_mask": sample["gap_mask"],
                "opening_mask": sample["opening_mask"],
                "chord_mask": sample["chord_mask"],
                "tip_mask": sample["tip_mask"],
                "arc_gap_mask": sample["arc_gap_mask"],
                "clean_arc_mask": sample["clean_arc_mask"],
                "refine_mode": sample["refine_mode"],
                "is_clean_source": sample["is_clean_source"],
                "sampled_gaps": sample["sampled_gaps"],
                "sampled_arc_gaps": sample["sampled_arc_gaps"],
            }
            for key in ("bleed_mask", "bridge_split_mask", "exterior_bg_mask", "dither_mask", "isthmus_mask"):
                if key in sample:
                    out[key] = sample[key]
            return out
        if self.stroke_visibility:
            visible = sample["valid_mask"] & ~sample["transparent_mask"]
            batch = sample["input_rgb"], sample["target_rgb"], visible
            if "stroke_meta" in sample:
                return *batch, sample["stroke_meta"]
            return batch
        if self._return_candidate_palette:
            return sample["input_rgb"], sample["target_rgb"], sample["candidate_palette"]
        return sample["input_rgb"], sample["target_rgb"]

    def __getitem__(self, idx):
        if self.indexed_dataset is not None:
            return self._indexed_item(idx)

        path = random.choice(self.image_paths)
        with Image.open(path) as source:
            img = source.convert("RGB")

        if self.pipeline.uses_reflect_mcu_context() or self._return_candidate_palette:
            return self._get_reflect_mcu_item(path, img)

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


def _hwc_uint8_tensor_or_f(arr: np.ndarray) -> torch.Tensor:
    return _hwc_uint8_to_tensor(arr)


def collate_selective_refiner_batch(
    samples: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Stack Stage 9 refiner patches and pad variable-length full-work target palettes with -1."""
    target_palettes = [s["target_palette"] for s in samples]
    batch = default_collate(
        [{k: v for k, v in s.items() if k != "target_palette"} for s in samples]
    )
    batch["target_palette"] = pad_sequence(target_palettes, batch_first=True, padding_value=-1.0)
    return batch
