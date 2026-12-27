import io
import random

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image, ImageFilter

from .pass2_palette import (
    apply_palette_drift_and_halo,
    apply_pass1_craft_and_dust,
    apply_pass2_v2_craft,
    apply_pass2_v2_drift_and_halo,
    apply_pass2_v2_mild_ringing,
    apply_pass2_v3_drift_and_halo,
)
from .pseudo_pixelart import (
    apply_background_bleed,
    apply_false_bridge_split_defect,
    apply_palette_pocket_bleed,
    apply_pseudo_pixelart_defects,
    apply_pseudo_pixelart_v2_defects,
    apply_pseudo_pixelart_v3_defects,
    apply_pseudo_pixelart_v4_defects,
    apply_pseudo_pixelart_v5_defects_with_masks,
    apply_pseudo_pixelart_v6_defects_with_masks,
    apply_ramp_to_dither_defect,
    compute_thin_silhouette_isthmus_mask,
)

_SPARSE_REPLACEMENT_PROBS = {
    "near_pixelart_v2": 0.15,
    "near_pixelart_v3": 0.08,
    "near_pixelart_v4": 0.08,
    "pseudo_pixelart_v1": 0.06,
    "pseudo_pixelart_v2": 0.06,
    "unified_art_v1": 0.05,
    "unified_art_v2": 0.03,
    "unified_art_v3": 0.03,
    "unified_art_v4": 0.03,
    "unified_art_v5": 0.03,
    "unified_art_v6": 0.03,
}
_RESCALE_PROBS = {
    "near_pixelart_rescale_v1": 0.30,
    "near_pixelart_v2": 0.30,
    "near_pixelart_v3": 0.24,
    "near_pixelart_v4": 0.25,
    "pseudo_pixelart_v1": 0.12,
    "pseudo_pixelart_v2": 0.12,
    "unified_art_v1": 0.14,
    "unified_art_v2": 0.03,
    "unified_art_v3": 0.03,
    "unified_art_v4": 0.03,
    "unified_art_v5": 0.03,
    "unified_art_v6": 0.03,
}
_QUASI_GRID_SPECS: tuple[tuple[int, int], ...] = (
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 5),
    (8, 4),
)
_CELL_ORDERS: dict[int, np.ndarray] = {}


def _center_first_order(side: int) -> np.ndarray:
    order = _CELL_ORDERS.get(side)
    if order is None:
        y, x = np.indices((side, side))
        distance = (2 * y - side + 1) ** 2 + (2 * x - side + 1) ** 2
        order = np.argsort(distance.ravel(), kind="stable")
        _CELL_ORDERS[side] = order
    return order


def fast_grid_downsample(
    img: Image.Image,
    cell_size: int,
    *,
    method: str = "medoid",
    sample_side: int | None = None,
) -> Image.Image:
    """Vectorized block Medoid/Mean grid downsampler matching inference.grid.sample_grid."""
    if cell_size < 1:
        raise ValueError(f"cell_size must be >= 1, got {cell_size}")
    side = cell_size if sample_side is None else sample_side
    if not 1 <= side <= cell_size:
        raise ValueError(f"sample_side must satisfy 1 <= sample_side <= cell_size ({cell_size})")
    if method not in ("medoid", "mean"):
        raise ValueError(f"Unknown grid downsample method: {method!r}")

    arr = np.asarray(img.convert("RGB"))
    h_hi, w_hi = arr.shape[:2]
    if h_hi % cell_size != 0 or w_hi % cell_size != 0:
        raise ValueError(f"Raster shape {(w_hi, h_hi)} must be divisible by cell_size={cell_size}")
    if cell_size == 1:
        return img.convert("RGB")

    h, w = h_hi // cell_size, w_hi // cell_size
    margin = (cell_size - side) // 2
    blocks = (
        arr.reshape(h, cell_size, w, cell_size, 3)[
            :, margin : margin + side, :, margin : margin + side, :
        ]
        .transpose(0, 2, 1, 3, 4)
        .reshape(h, w, side * side, 3)
    )
    if method == "mean":
        means = np.floor(blocks.mean(axis=2, dtype=np.float64) + 0.5).astype(np.uint8)
        return Image.fromarray(means, mode="RGB")

    pts = blocks[:, :, _center_first_order(side), :]
    out = pts[:, :, 0, :].copy()
    non_uniform = ~(pts == pts[:, :, :1, :]).all(axis=(2, 3))
    if np.any(non_uniform):
        active = pts[non_uniform]
        chosen = np.empty((len(active), 3), dtype=np.uint8)
        chunk_size = 1024
        for start in range(0, len(active), chunk_size):
            chunk = active[start : start + chunk_size]
            pts_f = chunk.astype(np.float64)
            diff = pts_f[:, :, None, :] - pts_f[:, None, :, :]
            scores = np.sqrt(np.einsum("bijc,bijc->bij", diff, diff)).sum(axis=2)
            best = scores.min(axis=1, keepdims=True)
            idx = np.argmax(np.isclose(scores, best, rtol=1e-14, atol=0.0), axis=1)
            chosen[start : start + len(chunk)] = chunk[np.arange(len(chunk)), idx]
        out[non_uniform] = chosen
    return Image.fromarray(out, mode="RGB")


def reflect_coords(coords: np.ndarray, length: int) -> np.ndarray:
    """Map arbitrary integer coordinates onto [0, length) using exact whole-pixel reflection."""
    if length <= 1:
        return np.zeros_like(coords)
    period = 2 * (length - 1)
    mod = np.mod(coords, period)
    return np.where(mod < length, mod, period - mod)


def _jpeg(img, quality, *, subsampling=-1):
    with io.BytesIO() as buffer:
        img.save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def _jpeg_with_phase(
    img: Image.Image,
    quality: int,
    *,
    subsampling: int = -1,
    phase: tuple[int, int] = (0, 0),
) -> Image.Image:
    py, px = phase
    if py == 0 and px == 0:
        return _jpeg(img, quality, subsampling=subsampling)
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    ys = reflect_coords(np.arange(h + py) - py, h)
    xs = reflect_coords(np.arange(w + px) - px, w)
    shifted = Image.fromarray(arr[np.ix_(ys, xs)])
    decoded = _jpeg(shifted, quality, subsampling=subsampling)
    return decoded.crop((px, py, px + w, py + h))


def _sample_v3_jpeg_phase() -> tuple[int, int]:
    if random.random() < 0.25:
        return random.randint(0, 15), random.randint(0, 15)
    return 0, 0


def _apply_smooth_raster_drift(img: Image.Image, max_amp: float = 6.5) -> Image.Image:
    """Add low-frequency smooth RGB drift simulating AI flat-fill tone wander before JPEG."""
    w, h = img.size
    coarse_w = max(2, w // 16 + 1)
    coarse_h = max(2, h // 16 + 1)
    amp = random.uniform(1.5, max_amp)
    rng = np.array(
        [random.uniform(-amp, amp) for _ in range(coarse_h * coarse_w * 3)],
        dtype=np.float32,
    ).reshape(coarse_h, coarse_w, 3)
    shifted = np.clip(np.rint(rng + 128.0), 0, 255).astype(np.uint8)
    up = Image.fromarray(shifted, mode="RGB").resize((w, h), Image.Resampling.BILINEAR)
    drift = np.asarray(up, dtype=np.int16) - 128
    out = np.clip(np.asarray(img, dtype=np.int16) + drift, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _quasi_medoid_v4(img: Image.Image, *, max_jpeg_quality: int = 90) -> Image.Image:
    """
    Simulate real quasi-pixel-art pipeline: k× raster upscale -> edge softness / smooth drift
    + high-res JPEG compression -> Medoid or Mean logical grid downsampling back to 1x.
    """
    w, h = img.size
    cell_size, sample_side = random.choice(_QUASI_GRID_SPECS)
    if max(w, h) * cell_size > 768 and cell_size > 4:
        cell_size, sample_side = 4, 4

    hi = img.resize((w * cell_size, h * cell_size), Image.Resampling.NEAREST)
    if random.random() < 0.85:
        radius = random.uniform(0.28, 0.85) * (0.5 * cell_size)
        hi = hi.filter(ImageFilter.GaussianBlur(radius=radius))
    if random.random() < 0.65:
        hi = _apply_smooth_raster_drift(hi, max_amp=6.5)
    if random.random() < 0.92:
        quality = random.randint(55, max_jpeg_quality)
        subsampling = 2 if random.random() < 0.80 else 0
        phase = (random.randint(0, 15), random.randint(0, 15))
        hi = _jpeg_with_phase(hi, quality, subsampling=subsampling, phase=phase)

    method = "medoid" if random.random() < 0.75 else "mean"
    return fast_grid_downsample(hi, cell_size, method=method, sample_side=sample_side)


def _rescale(img: Image.Image, scale: float, down_method, up_method) -> Image.Image:
    w, h = img.size
    new_w, new_h = max(1, int(w / scale)), max(1, int(h / scale))
    return img.resize((new_w, new_h), resample=down_method).resize((w, h), resample=up_method)


def bilinear_round_trip(img: Image.Image, reduced_size: tuple[int, int]) -> Image.Image:
    reduced = img.resize(reduced_size, Image.Resampling.BILINEAR)
    return reduced.resize(img.size, Image.Resampling.BILINEAR)


class DegradationPipeline:
    """Degradation pipeline to synthesize 'nearly-pixel-art' from clean pixel art."""

    def __init__(self, config):
        self.cfg = config
        self.resample_methods = [
            Image.Resampling.NEAREST,
            Image.Resampling.BILINEAR,
            Image.Resampling.BICUBIC,
        ]
        self._last_refine_mode: float = 0.0
        self._last_clean_identity: bool = False
        self._last_bleed_mask: np.ndarray | None = None
        self._last_bridge_split_mask: np.ndarray | None = None
        self._last_dither_mask: np.ndarray | None = None
        self._last_isthmus_mask: np.ndarray | None = None

    def sparse_replacement_prob(self) -> float:
        """Probability of synthesizing whole-work sparse single-pixel color replacements."""
        if not self.cfg.enabled:
            return 0.0
        return _SPARSE_REPLACEMENT_PROBS.get(getattr(self.cfg, "profile", None), 0.0)

    def uses_sparse_replacements(self) -> bool:
        """Whether this profile synthesizes whole-work sparse single-pixel color replacements."""
        return self.sparse_replacement_prob() > 0.0

    def uses_detail_oversampling(self) -> bool:
        """Whether this profile oversamples patches containing authorial 1px isolated details."""
        return bool(
            self.cfg.enabled
            and getattr(self.cfg, "profile", None)
            in (
                "near_pixelart_v2",
                "near_pixelart_v3",
                "near_pixelart_v4",
                "pseudo_pixelart_v1",
                "pseudo_pixelart_v2",
                "pass2_palette_v2",
                "pass2_palette_v3",
                "unified_art_v1",
                "unified_art_v2",
                "unified_art_v3",
                "unified_art_v4",
                "unified_art_v5",
                "unified_art_v6",
            )
        )

    def uses_reflect_mcu_context(self) -> bool:
        """Whether dataset crops degrade MCU-aligned work subwindows and reflect borders."""
        return bool(
            self.cfg.enabled
            and getattr(self.cfg, "profile", None)
            in (
                "near_pixelart_v3",
                "near_pixelart_v4",
                "pseudo_pixelart_v1",
                "pseudo_pixelart_v2",
                "pass2_palette_v2",
                "pass2_palette_v3",
                "unified_art_v1",
                "unified_art_v2",
                "unified_art_v3",
                "unified_art_v4",
                "unified_art_v5",
                "unified_art_v6",
            )
        )

    def sample_rescale_size(self, size: tuple[int, int]) -> tuple[int, int] | None:
        """Choose the intermediate size on the original grid; None selects a local effect."""
        profile = getattr(self.cfg, "profile", None)
        rescale_prob = _RESCALE_PROBS.get(profile, 0.0)
        if not self.cfg.enabled or rescale_prob <= 0.0:
            return None
        width, height = size
        if max(size) < 20 or random.random() >= rescale_prob:
            return None
        if min(size) >= 20:
            axes = random.choice(("x", "y", "xy"))
        else:
            axes = "x" if width >= 20 else "y"

        def shrink(length: int) -> int:
            return length - random.randint((length + 49) // 50, length // 20)

        return (shrink(width) if "x" in axes else width, shrink(height) if "y" in axes else height)

    def degrade_rescaled_work(self, resampled: Image.Image) -> Image.Image:
        """Optionally chain post-resize JPEG compression on v3/v4/pseudo whole-work resizes."""
        if not self.cfg.enabled:
            return resampled
        profile = getattr(self.cfg, "profile", None)
        if profile == "near_pixelart_v3" and random.random() < 0.20:
            quality = random.randint(65, 88)
            subsampling = 2 if random.random() < 0.75 else 0
            return _jpeg(resampled, quality, subsampling=subsampling)
        if (
            profile
            in (
                "near_pixelart_v4",
                "pseudo_pixelart_v1",
                "pseudo_pixelart_v2",
                "unified_art_v1",
                "unified_art_v2",
                "unified_art_v3",
                "unified_art_v4",
                "unified_art_v5",
                "unified_art_v6",
            )
            and random.random() < 0.12
        ):
            quality = random.randint(72, 95)
            subsampling = 2 if random.random() < 0.75 else 0
            return _jpeg(resampled, quality, subsampling=subsampling)
        return resampled

    def apply(self, img: Image.Image) -> Image.Image:
        """Apply the profile when the supplied image is the entire work."""
        self._last_refine_mode = 0.0
        self._last_clean_identity = not self.cfg.enabled
        self._last_bleed_mask = None
        self._last_bridge_split_mask = None
        self._last_dither_mask = None
        self._last_isthmus_mask = None
        size = self.sample_rescale_size(img.size)
        if size is not None:
            return self.degrade_rescaled_work(bilinear_round_trip(img, size))
        return self.apply_local(img)

    def apply_with_mode(self, img: Image.Image) -> tuple[Image.Image, float, bool]:
        """Apply degradation and return `(degraded_img, refine_mode, is_clean_identity)`.

        `refine_mode == 1.0` marks smooth non-pixel-art 2D illustration branches;
        `refine_mode == 0.0` marks surgical pixel-art / JPEG / quasi restoration branches.
        Consumes the exact same RNG stream as `apply()`.
        """
        out = self.apply(img)
        return out, self._last_refine_mode, self._last_clean_identity

    def apply_with_masks(
        self, img: Image.Image
    ) -> tuple[Image.Image, float, bool, np.ndarray | None, np.ndarray | None]:
        """Apply degradation and also return optional `(bleed_mask, bridge_split_mask)`."""
        out = self.apply(img)
        return (
            out,
            self._last_refine_mode,
            self._last_clean_identity,
            self._last_bleed_mask,
            self._last_bridge_split_mask,
        )

    def apply_with_stage12_masks(
        self, img: Image.Image
    ) -> tuple[
        Image.Image,
        float,
        bool,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        """Apply degradation and return `(img, refine_mode, is_clean, bleed, split, dither, isthmus)`."""
        out = self.apply(img)
        return (
            out,
            self._last_refine_mode,
            self._last_clean_identity,
            self._last_bleed_mask,
            self._last_bridge_split_mask,
            self._last_dither_mask,
            self._last_isthmus_mask,
        )

    def apply_local(self, img: Image.Image) -> Image.Image:
        """Apply the patch-local part after sample_rescale_size selected no whole-work resize."""
        self._last_refine_mode = 0.0
        self._last_bleed_mask = None
        self._last_bridge_split_mask = None
        self._last_dither_mask = None
        self._last_isthmus_mask = None
        if not self.cfg.enabled:
            self._last_clean_identity = True
            return img
        self._last_clean_identity = False

        profile = getattr(self.cfg, "profile", "baseline")
        handlers = {
            "near_pixelart_v1": self._near_pixelart_v1,
            "near_pixelart_hard_v1": self._near_pixelart_hard_v1,
            "near_pixelart_rescale_v1": self._near_pixelart_hard_v1,
            "near_pixelart_v2": self._near_pixelart_hard_v1,
            "near_pixelart_v3": self._near_pixelart_v3,
            "near_pixelart_v4": self._near_pixelart_v4,
            "pseudo_pixelart_v1": self._pseudo_pixelart_v1,
            "pseudo_pixelart_v2": self._pseudo_pixelart_v2,
            "pass2_palette_v1": self._pass2_palette_v1,
            "pass2_palette_v2": self._pass2_palette_v2,
            "pass2_palette_v3": self._pass2_palette_v3,
            "unified_art_v1": self._unified_art_v1,
            "unified_art_v2": self._unified_art_v2,
            "unified_art_v3": self._unified_art_v3,
            "unified_art_v4": self._unified_art_v4,
            "unified_art_v5": self._unified_art_v5,
            "unified_art_v6": self._unified_art_v6,
            "clean_weak_mix": self._clean_weak_mix,
            "restoration_v1": self._restoration_v1,
        }
        return handlers.get(profile, self._baseline)(img)

    def _clean_weak_mix(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.25:
            self._last_clean_identity = True
            return img
        if draw < 0.375:
            return img.filter(ImageFilter.GaussianBlur(radius=0.5))
        if draw < 0.5:
            return _jpeg(img, 95, subsampling=0)
        return self._baseline(img)

    def _near_pixelart_v1(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.5:
            self._last_clean_identity = True
            return img
        if draw < 0.75:
            radius = random.uniform(0.25, 0.5)
            return img.filter(ImageFilter.GaussianBlur(radius=radius))
        return _jpeg(img, 95, subsampling=0)

    def _near_pixelart_hard_v1(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.20:
            self._last_clean_identity = True
            return img
        if draw < 0.50:
            radius = random.uniform(0.45, 0.95)
            return img.filter(ImageFilter.GaussianBlur(radius=radius))
        if draw < 0.80:
            quality = random.randint(50, 80)
            subsampling = 2 if random.random() < 0.8 else 0
            return _jpeg(img, quality, subsampling=subsampling)

        blurred = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.35, 0.75)))
        quality = random.randint(55, 85)
        subsampling = 2 if random.random() < 0.8 else 0
        return _jpeg(blurred, quality, subsampling=subsampling)

    def _near_pixelart_v3(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.12:
            self._last_clean_identity = True
            return img
        if draw < 0.32:
            radius = random.uniform(0.40, 0.95)
            return img.filter(ImageFilter.GaussianBlur(radius=radius))
        if draw < 0.58:
            quality = random.randint(50, 85)
            subsampling = 2 if random.random() < 0.75 else 0
            phase = _sample_v3_jpeg_phase()
            return _jpeg_with_phase(img, quality, subsampling=subsampling, phase=phase)

        blurred = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.35, 0.85)))
        quality = random.randint(52, 82)
        subsampling = 2 if random.random() < 0.85 else 0
        phase = _sample_v3_jpeg_phase()
        return _jpeg_with_phase(blurred, quality, subsampling=subsampling, phase=phase)

    def _near_pixelart_v4(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.18:
            self._last_clean_identity = True
            return img
        if draw < 0.36:
            radius = random.uniform(0.38, 0.95)
            return img.filter(ImageFilter.GaussianBlur(radius=radius))
        if draw < 0.56:
            quality = random.randint(50, 85)
            subsampling = 2 if random.random() < 0.75 else 0
            phase = _sample_v3_jpeg_phase()
            return _jpeg_with_phase(img, quality, subsampling=subsampling, phase=phase)
        if draw < 0.76:
            blurred = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.35, 0.85)))
            quality = random.randint(52, 84)
            subsampling = 2 if random.random() < 0.85 else 0
            phase = _sample_v3_jpeg_phase()
            return _jpeg_with_phase(blurred, quality, subsampling=subsampling, phase=phase)
        return _quasi_medoid_v4(img)

    def _pseudo_pixelart_v1(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.12:
            self._last_clean_identity = True
            return img
        if draw < 0.22:
            return self._near_pixelart_v4(img)

        pseudo = apply_pseudo_pixelart_defects(img)
        tail = random.random()
        if tail < 0.50:
            return pseudo
        if tail < 0.85:
            return _quasi_medoid_v4(pseudo, max_jpeg_quality=95)
        if random.random() < 0.45:
            pseudo = pseudo.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.30, 0.62)))
        quality = random.randint(70, 95)
        subsampling = 2 if random.random() < 0.75 else 0
        return _jpeg_with_phase(
            pseudo, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
        )

    def _pseudo_pixelart_v2(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.14:
            self._last_clean_identity = True
            return img
        if draw < 0.26:
            return self._near_pixelart_v4(img)

        pseudo = apply_pseudo_pixelart_v2_defects(img)
        tail = random.random()
        if tail < 0.48:
            return pseudo
        if tail < 0.84:
            return _quasi_medoid_v4(pseudo, max_jpeg_quality=95)
        if random.random() < 0.45:
            pseudo = pseudo.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.28, 0.60)))
        quality = random.randint(68, 95)
        subsampling = 2 if random.random() < 0.75 else 0
        return _jpeg_with_phase(
            pseudo, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
        )

    def _restoration_v1(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.20:
            self._last_clean_identity = True
            return img
        if draw < 0.45:
            radius = random.uniform(0.3, 1.0)
            return img.filter(ImageFilter.GaussianBlur(radius=radius))
        if draw < 0.70:
            scale = random.uniform(1.25, 2.25)
            down_method = random.choice(
                [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.BOX]
            )
            up_method = random.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC])
            return _rescale(img, scale, down_method, up_method)
        if draw < 0.90:
            quality = random.randint(65, 95)
            subsampling = 2 if random.random() < 0.5 else 0
            return _jpeg(img, quality, subsampling=subsampling)

        if random.random() < 0.5:
            out = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.6)))
        else:
            out = _rescale(
                img,
                random.uniform(1.25, 1.75),
                Image.Resampling.BILINEAR,
                Image.Resampling.BILINEAR,
            )
        out = _jpeg(out, random.randint(70, 92), subsampling=2 if random.random() < 0.5 else 0)
        noise_std = random.uniform(0.0, 0.015)
        if noise_std > 0:
            t_img = F.to_tensor(out)
            t_img = torch.clamp(t_img + torch.randn_like(t_img) * noise_std, 0.0, 1.0)
            out = F.to_pil_image(t_img)
        return out

    def _pass2_palette_v1(self, img: Image.Image) -> Image.Image:
        p = random.random()
        if p < 0.20:
            self._last_clean_identity = True
            return img
        rng = np.random.default_rng(random.getrandbits(64))
        if p < 0.45:
            return apply_palette_drift_and_halo(img, rng)
        if p < 0.70:
            return apply_pass1_craft_and_dust(img, rng)
        if p < 0.88:
            return self._pseudo_pixelart_v2(img)
        return self._near_pixelart_v4(img)

    def _pass2_palette_v2(self, img: Image.Image) -> Image.Image:
        p = random.random()
        if p < 0.30:
            self._last_clean_identity = True
            return img
        rng = np.random.default_rng(random.getrandbits(64))
        if p < 0.65:
            return apply_pass2_v2_drift_and_halo(img, rng)
        if p < 0.90:
            return apply_pass2_v2_craft(img, rng)
        return apply_pass2_v2_mild_ringing(img, rng)

    def _pass2_palette_v3(self, img: Image.Image) -> Image.Image:
        """
        Stage 8.2 ramp-preserving + global-canvas Pass-2 synthetic degradation mix:
        - 28% untouched clean 1x identity lock (drives snap_gate -> 0.0 on clean ramps & details)
        - 38% ramp-protected Pass-1 RGB float wobble + contrast-boundary 1px halos
        - 24% structural L-corner partial doubles & boundary bleed (protecting 1px, strokes, ramps)
        - 10% mild high-quality JPEG chroma/ringing residual (isolated 1px locked)
        """
        p = random.random()
        if p < 0.28:
            self._last_clean_identity = True
            return img
        rng = np.random.default_rng(random.getrandbits(64))
        if p < 0.66:
            return apply_pass2_v3_drift_and_halo(img, rng)
        if p < 0.90:
            return apply_pass2_v2_craft(img, rng, protect_subtle_ramps=True)
        return apply_pass2_v2_mild_ringing(img, rng)

    def _unified_art_v1(self, img: Image.Image) -> Image.Image:
        """
        Stage 8.3 unified single-pass degradation mix across raw, quasi, and subtle palette drift:
        - 18% clean 1x identity lock (protects clean art, manual AA, 1px strokes, subtle ramps)
        - 24% classic near_pixelart_v4 (blur/JPEG/quasi-medoid for calib43)
        - 38% pseudo_pixelart_v2 (AI pseudo-pixelart + quasi-medoid for calib43_quasi)
        - 20% mild Pass-1 palette drift / halo / L-corner craft residual
        """
        p = random.random()
        if p < 0.18:
            self._last_clean_identity = True
            return img
        if p < 0.42:
            return self._near_pixelart_v4(img)
        if p < 0.80:
            return self._pseudo_pixelart_v2(img)
        rng = np.random.default_rng(random.getrandbits(64))
        if random.random() < 0.65:
            return apply_pass2_v3_drift_and_halo(img, rng)
        return apply_pass2_v2_craft(img, rng, protect_subtle_ramps=True)

    def _moderate_jpeg_blur(self, img: Image.Image) -> Image.Image:
        """Real-world moderate compression (JPEG 72-95) and/or light blur (0.20-0.50)."""
        out = img
        mode = random.random()
        if mode < 0.30:
            return out.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.20, 0.50)))
        if mode < 0.72:
            quality = random.randint(72, 95)
            subsampling = 2 if random.random() < 0.70 else 0
            return _jpeg_with_phase(
                out, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
            )
        out = out.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.20, 0.45)))
        quality = random.randint(74, 95)
        subsampling = 2 if random.random() < 0.70 else 0
        return _jpeg_with_phase(
            out, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
        )

    def _unified_art_v2(self, img: Image.Image) -> Image.Image:
        """
        Stage 8.4 quasi-pixel-art focused single-pass degradation mix:
        Effective batch budget (with 3% whole-work xy rescale + 3% sparse replacement):
        - ~12% clean 1x identity lock
        - ~62% quasi-pixel-art craft (dither-to-gradient mush, systemic contours, k*x quasi-grid)
        - ~16% moderate JPEG 72-95 / light blur 0.20-0.50
        - ~7% Pass-2 subtle palette drift / halo / craft residual
        """
        p = random.random()
        if p < 0.13:
            self._last_clean_identity = True
            return img
        if p < 0.77:
            pseudo = apply_pseudo_pixelart_v3_defects(img)
            tail = random.random()
            if tail < 0.45:
                return pseudo
            if tail < 0.80:
                return _quasi_medoid_v4(pseudo, max_jpeg_quality=95)
            if random.random() < 0.45:
                pseudo = pseudo.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.18, 0.42)))
            quality = random.randint(76, 95)
            subsampling = 2 if random.random() < 0.70 else 0
            return _jpeg_with_phase(
                pseudo, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
            )
        if p < 0.93:
            return self._moderate_jpeg_blur(img)
        rng = np.random.default_rng(random.getrandbits(64))
        if random.random() < 0.65:
            return apply_pass2_v3_drift_and_halo(img, rng)
        return apply_pass2_v2_craft(img, rng, protect_subtle_ramps=True)

    def _smooth_illustration_round_trip(self, img: Image.Image) -> Image.Image:
        """Simulate smooth non-pixel-art 2D illustration (AA curves & soft brush edges) -> 1x."""
        w, h = img.size
        scale = 2 if (max(w, h) >= 384 or random.random() < 0.55) else 3
        up_method = Image.Resampling.LANCZOS if random.random() < 0.5 else Image.Resampling.BICUBIC
        hi = img.resize((w * scale, h * scale), resample=up_method)
        radius = random.uniform(0.35, 0.95)
        hi = hi.filter(ImageFilter.GaussianBlur(radius=radius))
        down_method = Image.Resampling.BOX if random.random() < 0.55 else Image.Resampling.LANCZOS
        out = hi.resize((w, h), resample=down_method)
        if random.random() < 0.50:
            quality = random.randint(80, 95)
            subsampling = 2 if random.random() < 0.60 else 0
            out = _jpeg_with_phase(
                out, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
            )
        return out

    def _unified_art_v3(self, img: Image.Image) -> Image.Image:
        """
        Stage 9D/9E unified art mix preserving smooth non-pixel-art illustration -> pixel-art
        conversion alongside quasi-pixel-art craft, moderate JPEG/blur, and clean 1x lock:
        - 12% clean 1x identity lock (`refine_mode=0.0`, `is_clean_identity=True`)
        - 52% quasi-pixel-art craft (`refine_mode=0.0`)
        - 14% smooth-brush / AA non-pixel-art round-trip (`refine_mode=1.0`)
        - 15% moderate JPEG 72-95 / light blur 0.20-0.50 (`refine_mode=0.0`)
        - 7% Pass-2 subtle palette drift / halo / craft residual (`refine_mode=0.0`)
        """
        p = random.random()
        if p < 0.12:
            self._last_clean_identity = True
            return img
        if p < 0.64:
            pseudo = apply_pseudo_pixelart_v3_defects(img)
            tail = random.random()
            if tail < 0.45:
                return pseudo
            if tail < 0.80:
                return _quasi_medoid_v4(pseudo, max_jpeg_quality=95)
            if random.random() < 0.45:
                pseudo = pseudo.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.18, 0.42)))
            quality = random.randint(76, 95)
            subsampling = 2 if random.random() < 0.70 else 0
            return _jpeg_with_phase(
                pseudo, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
            )
        if p < 0.78:
            self._last_refine_mode = 1.0
            return self._smooth_illustration_round_trip(img)
        if p < 0.93:
            return self._moderate_jpeg_blur(img)
        rng = np.random.default_rng(random.getrandbits(64))
        if random.random() < 0.65:
            return apply_pass2_v3_drift_and_halo(img, rng)
        return apply_pass2_v2_craft(img, rng, protect_subtle_ramps=True)

    def _apply_quasi_tail(self, pseudo: Image.Image) -> Image.Image:
        tail = random.random()
        if tail < 0.45:
            return pseudo
        if tail < 0.80:
            return _quasi_medoid_v4(pseudo, max_jpeg_quality=95)
        if random.random() < 0.45:
            pseudo = pseudo.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.18, 0.42)))
        quality = random.randint(76, 95)
        subsampling = 2 if random.random() < 0.70 else 0
        return _jpeg_with_phase(
            pseudo, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
        )

    def _apply_background_bleed_branch(self, img: Image.Image) -> Image.Image:
        bled = Image.fromarray(
            apply_background_bleed(np.asarray(img.convert("RGB"))), mode="RGB"
        )
        if random.random() < 0.40:
            quality = random.randint(80, 95)
            subsampling = 2 if random.random() < 0.65 else 0
            return _jpeg_with_phase(
                bled, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
            )
        return bled

    def _unified_art_v4(self, img: Image.Image) -> Image.Image:
        """
        Phase 2 / Stage 10 unified art mix extending v3 with explicit exterior background-bleed
        degradations (both inside quasi-pixel-art craft v4, as a dedicated clean-bleed branch,
        and on smooth-illustration round-trips):
        - 12% clean 1x identity lock (`refine_mode=0.0`, `is_clean_identity=True`)
        - 48% quasi-pixel-art craft v4 including background bleed (`refine_mode=0.0`)
        - 14% smooth-brush / AA non-pixel-art round-trip + optional bleed (`refine_mode=1.0`)
        - 10% dedicated exterior background bleed + optional mild JPEG (`refine_mode=0.0`)
        - 10% moderate JPEG 72-95 / light blur 0.20-0.50 (`refine_mode=0.0`)
        - 6% Pass-2 subtle palette drift / halo / craft residual (`refine_mode=0.0`)
        """
        p = random.random()
        if p < 0.12:
            self._last_clean_identity = True
            return img
        if p < 0.60:
            return self._apply_quasi_tail(apply_pseudo_pixelart_v4_defects(img))
        if p < 0.74:
            self._last_refine_mode = 1.0
            base = (
                Image.fromarray(apply_background_bleed(np.asarray(img.convert("RGB"))), mode="RGB")
                if random.random() < 0.35
                else img
            )
            return self._smooth_illustration_round_trip(base)
        if p < 0.84:
            return self._apply_background_bleed_branch(img)
        if p < 0.94:
            return self._moderate_jpeg_blur(img)
        rng = np.random.default_rng(random.getrandbits(64))
        if random.random() < 0.65:
            return apply_pass2_v3_drift_and_halo(img, rng)
        return apply_pass2_v2_craft(img, rng, protect_subtle_ramps=True)

    def _maybe_mild_jpeg(self, img: Image.Image, prob: float = 0.40) -> Image.Image:
        if random.random() < prob:
            quality = random.randint(80, 95)
            subsampling = 2 if random.random() < 0.65 else 0
            return _jpeg_with_phase(
                img, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase()
            )
        return img

    def _unified_art_v5(self, img: Image.Image) -> Image.Image:
        """Stage 11 unified art mix with exact pocket-bleed & false-bridge split masks:
        - 12% clean 1x identity lock (`refine_mode=0.0`, `is_clean_identity=True`)
        - 42% quasi-pixel-art craft v5 + pocket bleed + false-bridge split (`refine_mode=0.0`)
        - 14% smooth-brush / AA round-trip + optional pocket bleed / false bridge (`refine_mode=1.0`)
        - 12% dedicated hard exterior palette-pocket bleed + optional mild JPEG (`refine_mode=0.0`)
        - 10% dedicated multi-tone false-bridge split defect + optional mild JPEG (`refine_mode=0.0`)
        - 6% moderate JPEG 72-95 / light blur 0.20-0.50 (`refine_mode=0.0`)
        - 4% Pass-2 subtle palette drift / halo / craft residual (`refine_mode=0.0`)
        """
        p = random.random()
        if p < 0.12:
            self._last_clean_identity = True
            return img
        if p < 0.54:
            deg, b_mask, s_mask = apply_pseudo_pixelart_v5_defects_with_masks(img)
            self._last_bleed_mask = b_mask
            self._last_bridge_split_mask = s_mask
            return self._apply_quasi_tail(deg)
        if p < 0.68:
            self._last_refine_mode = 1.0
            arr = np.asarray(img.convert("RGB"))
            if random.random() < 0.45:
                arr, b_mask = apply_palette_pocket_bleed(arr)
                self._last_bleed_mask = b_mask
            if random.random() < 0.35:
                arr, s_mask = apply_false_bridge_split_defect(arr)
                self._last_bridge_split_mask = s_mask
            return self._smooth_illustration_round_trip(Image.fromarray(arr, mode="RGB"))
        if p < 0.80:
            arr = np.asarray(img.convert("RGB"))
            bled, b_mask = apply_palette_pocket_bleed(arr)
            self._last_bleed_mask = b_mask
            return self._maybe_mild_jpeg(Image.fromarray(bled, mode="RGB"))
        if p < 0.90:
            arr = np.asarray(img.convert("RGB"))
            bridged, s_mask = apply_false_bridge_split_defect(arr)
            self._last_bridge_split_mask = s_mask
            return self._maybe_mild_jpeg(Image.fromarray(bridged, mode="RGB"))
        if p < 0.96:
            return self._moderate_jpeg_blur(img)
        rng = np.random.default_rng(random.getrandbits(64))
        if random.random() < 0.65:
            return apply_pass2_v3_drift_and_halo(img, rng)
        return apply_pass2_v2_craft(img, rng, protect_subtle_ramps=True)

    def _unified_art_v6(self, img: Image.Image) -> Image.Image:
        """Stage 12 unified art mix: topological isthmus guard + bold ramp-to-dither recovery:
        - Always records GT `isthmus_mask` for thin silhouette protection in SelectiveRefinerLoss.v7
        - 12% clean 1x identity lock (`refine_mode=0.0`, `is_clean_identity=True`)
        - 38% quasi-pixel-art craft v6 (filtered bridges + pocket bleed + ramp-to-dither)
        - 14% dedicated ramp-to-dither recovery + optional mild JPEG (`refine_mode=0.0`)
        - 12% smooth-brush / AA round-trip (`refine_mode=1.0`) + optional bleed/split/dither
        - 10% dedicated hard exterior palette-pocket bleed + optional mild JPEG
        - 8% dedicated filtered multi-tone false-bridge split + optional mild JPEG
        - 6% moderate JPEG 72-95 / light blur 0.20-0.50
        """
        arr = np.asarray(img.convert("RGB"))
        self._last_isthmus_mask = compute_thin_silhouette_isthmus_mask(arr)
        p = random.random()
        if p < 0.12:
            self._last_clean_identity = True
            return img
        if p < 0.50:
            deg, b_mask, s_mask, d_mask, i_mask = apply_pseudo_pixelart_v6_defects_with_masks(img)
            self._last_bleed_mask = b_mask
            self._last_bridge_split_mask = s_mask
            self._last_dither_mask = d_mask
            self._last_isthmus_mask = i_mask
            return self._apply_quasi_tail(deg)
        if p < 0.64:
            dithered, d_mask = apply_ramp_to_dither_defect(arr)
            self._last_dither_mask = d_mask
            return self._maybe_mild_jpeg(Image.fromarray(dithered, mode="RGB"))
        if p < 0.76:
            self._last_refine_mode = 1.0
            cur = arr
            if random.random() < 0.40:
                cur, b_mask = apply_palette_pocket_bleed(cur)
                self._last_bleed_mask = b_mask
            if random.random() < 0.30:
                cur, s_mask = apply_false_bridge_split_defect(cur, filter_thin_silhouette=True)
                self._last_bridge_split_mask = s_mask
            if random.random() < 0.45:
                cur, d_mask = apply_ramp_to_dither_defect(cur)
                self._last_dither_mask = d_mask
            return self._smooth_illustration_round_trip(Image.fromarray(cur, mode="RGB"))
        if p < 0.86:
            bled, b_mask = apply_palette_pocket_bleed(arr)
            self._last_bleed_mask = b_mask
            return self._maybe_mild_jpeg(Image.fromarray(bled, mode="RGB"))
        if p < 0.94:
            bridged, s_mask = apply_false_bridge_split_defect(arr, filter_thin_silhouette=True)
            self._last_bridge_split_mask = s_mask
            return self._maybe_mild_jpeg(Image.fromarray(bridged, mode="RGB"))
        return self._moderate_jpeg_blur(img)

    def _baseline(self, img):
        scale = random.uniform(self.cfg.scale_range[0], self.cfg.scale_range[1])
        w, h = img.size
        new_w, new_h = max(1, int(w / scale)), max(1, int(h / scale))

        down_method = random.choice(self.resample_methods)
        img_down = img.resize((new_w, new_h), resample=down_method)

        up_method = random.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC])
        img = img_down.resize((w, h), resample=up_method)

        if random.random() < self.cfg.blur_prob:
            radius = random.uniform(0.1, 1.0)
            img = img.filter(ImageFilter.GaussianBlur(radius))

        if random.random() < self.cfg.shift_prob:
            dx = random.uniform(-0.5, 0.5)
            dy = random.uniform(-0.5, 0.5)
            img = img.transform(
                (w, h),
                Image.Transform.AFFINE,
                (1, 0, dx, 0, 1, dy),
                resample=Image.Resampling.BILINEAR,
            )

        if self.cfg.color_jitter_strength > 0:
            b = random.uniform(
                max(0, 1 - self.cfg.color_jitter_strength), 1 + self.cfg.color_jitter_strength
            )
            c = random.uniform(
                max(0, 1 - self.cfg.color_jitter_strength), 1 + self.cfg.color_jitter_strength
            )
            h_f = random.uniform(-self.cfg.color_jitter_strength, self.cfg.color_jitter_strength)

            t_img = F.to_tensor(img)
            t_img = F.adjust_brightness(t_img, b)
            t_img = F.adjust_contrast(t_img, c)
            t_img = F.adjust_hue(t_img, h_f)
            img = F.to_pil_image(t_img)

        if random.random() < self.cfg.jpeg_prob:
            quality = random.randint(60, 95)
            img = _jpeg(img, quality)

        noise_var = random.uniform(self.cfg.noise_var_range[0], self.cfg.noise_var_range[1])
        if noise_var > 0:
            t_img = F.to_tensor(out_img := img)
            noise = torch.randn_like(t_img) * (noise_var**0.5)
            t_img = torch.clamp(t_img + noise, 0.0, 1.0)
            img = F.to_pil_image(t_img)
            del out_img

        return img
