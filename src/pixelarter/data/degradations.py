import io
import random

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image, ImageFilter

from .pseudo_pixelart import apply_pseudo_pixelart_defects

_SPARSE_REPLACEMENT_PROBS = {
    "near_pixelart_v2": 0.15,
    "near_pixelart_v3": 0.08,
    "near_pixelart_v4": 0.08,
    "pseudo_pixelart_v1": 0.06,
}
_RESCALE_PROBS = {
    "near_pixelart_rescale_v1": 0.30,
    "near_pixelart_v2": 0.30,
    "near_pixelart_v3": 0.24,
    "near_pixelart_v4": 0.25,
    "pseudo_pixelart_v1": 0.12,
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
        raise ValueError(
            f"Raster shape {(w_hi, h_hi)} must be divisible by cell_size={cell_size}"
        )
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
    # Bilinearly upsample shifted positive field via Pillow for fast smooth interpolation.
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
    # Keep high-res temporary bounded when degrading large MCU subwindows.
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
    """
    Degradation pipeline to synthesize 'nearly-pixel-art' from clean pixel art.
    """

    def __init__(self, config):
        self.cfg = config
        self.resample_methods = [
            Image.Resampling.NEAREST,
            Image.Resampling.BILINEAR,
            Image.Resampling.BICUBIC,
        ]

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
            in ("near_pixelart_v2", "near_pixelart_v3", "near_pixelart_v4", "pseudo_pixelart_v1")
        )

    def uses_reflect_mcu_context(self) -> bool:
        """Whether dataset crops degrade MCU-aligned work subwindows and reflect borders."""
        return bool(
            self.cfg.enabled
            and getattr(self.cfg, "profile", None)
            in ("near_pixelart_v3", "near_pixelart_v4", "pseudo_pixelart_v1")
        )

    def sample_rescale_size(self, size: tuple[int, int]) -> tuple[int, int] | None:
        """Choose the intermediate size on the original grid; None selects a local effect."""
        profile = getattr(self.cfg, "profile", None)
        rescale_prob = _RESCALE_PROBS.get(profile, 0.0)
        if not self.cfg.enabled or rescale_prob <= 0.0:
            return None
        width, height = size
        # Below 20 cells even a one-cell reduction exceeds 5%.
        if max(size) < 20 or random.random() >= rescale_prob:
            return None
        if min(size) >= 20:
            axes = random.choice(("x", "y", "xy"))
        else:
            axes = "x" if width >= 20 else "y"

        def shrink(length: int) -> int:
            # Integer losses from ceil(2% of length) through floor(5% of length).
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
        if profile in ("near_pixelart_v4", "pseudo_pixelart_v1") and random.random() < 0.12:
            quality = random.randint(72, 95)
            subsampling = 2 if random.random() < 0.75 else 0
            return _jpeg(resampled, quality, subsampling=subsampling)
        return resampled

    def apply(self, img: Image.Image) -> Image.Image:
        """Apply the profile when the supplied image is the entire work."""
        size = self.sample_rescale_size(img.size)
        if size is not None:
            return self.degrade_rescaled_work(bilinear_round_trip(img, size))
        return self.apply_local(img)

    def apply_local(self, img: Image.Image) -> Image.Image:
        """Apply the patch-local part after sample_rescale_size selected no whole-work resize."""
        if not self.cfg.enabled:
            return img

        profile = getattr(self.cfg, "profile", "baseline")
        if profile == "near_pixelart_v1":
            return self._near_pixelart_v1(img)
        if profile in ("near_pixelart_hard_v1", "near_pixelart_rescale_v1", "near_pixelart_v2"):
            return self._near_pixelart_hard_v1(img)
        if profile == "near_pixelart_v3":
            return self._near_pixelart_v3(img)
        if profile == "near_pixelart_v4":
            return self._near_pixelart_v4(img)
        if profile == "pseudo_pixelart_v1":
            return self._pseudo_pixelart_v1(img)
        if profile == "clean_weak_mix":
            return self._clean_weak_mix(img)
        if profile == "restoration_v1":
            return self._restoration_v1(img)
        return self._baseline(img)

    def _clean_weak_mix(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.25:
            return img
        if draw < 0.375:
            return img.filter(ImageFilter.GaussianBlur(radius=0.5))
        if draw < 0.5:
            return _jpeg(img, 95, subsampling=0)
        return self._baseline(img)

    def _near_pixelart_v1(self, img: Image.Image) -> Image.Image:
        draw = random.random()
        if draw < 0.5:
            return img
        if draw < 0.75:
            radius = random.uniform(0.25, 0.5)
            return img.filter(ImageFilter.GaussianBlur(radius=radius))
        return _jpeg(img, 95, subsampling=0)

    def _near_pixelart_hard_v1(self, img: Image.Image) -> Image.Image:
        """
        Harsher native-1x-grid degradation mix that preserves logical pixel positions.

        20% clean, 30% stronger 1x-grid Gaussian blur (0.45..0.95 px),
        30% harsh JPEG (quality 50..80, 80% 4:2:0 / 20% 4:4:4 chroma),
        and 20% compound blur (0.35..0.75 px) + harsh JPEG (quality 55..85, 80% 4:2:0).
        """
        draw = random.random()
        if draw < 0.20:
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
        """
        Stage 4 native-1x-grid mix emphasizing compound blur+JPEG and truthful MCU phase.

        12% clean, 20% Gaussian blur (0.40..0.95 px), 26% harsh JPEG (quality 50..85,
        75% 4:2:0 / 25% 4:4:4), and 42% compound Gaussian blur (0.35..0.85 px) + harsh JPEG
        (quality 52..82, 85% 4:2:0 / 15% 4:4:4) with 25% arbitrary 16x16 sub-MCU crop phase.
        """
        draw = random.random()
        if draw < 0.12:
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
        """
        Stage 5 balanced 1x + k× quasi-pixel-art Medoid/Mean grid degradation mix.

        18% clean (restoring strict flat-fill identity & f(f(x)) idempotency),
        18% 1x Gaussian blur (0.38..0.95 px),
        20% 1x harsh JPEG (quality 50..85, 75% 4:2:0 / 25% 4:4:4, MCU phase),
        20% 1x compound blur + harsh JPEG (0.35..0.85 px + quality 52..84, MCU phase),
        and 24% k× raster upscale + edge softness/drift + high-res JPEG -> Medoid/Mean 1x grid.
        """
        draw = random.random()
        if draw < 0.18:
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
        """
        Stage 6 discrete pseudo-pixel-art craft polishing mix (`pseudo_pixelart_v1`).

        12% untouched clean ground truth (anchoring identity across s in [0, 1]),
        10% classic Stage 5 raster/grid degradations (`_near_pixelart_v4`),
        and 78% discrete sharp pseudo-pixel-art craft flaws (cluster encroachments, L-doubles
        & jaggies, muddy AA/pillow-banding, broken dithering & Medoid chatter), of which:
          - 50% remain razor-sharp (breaking blur-only activation bias),
          - 35% chain through k× upscale + drift + JPEG (Q55..95) -> Medoid/Mean 1x grid,
          - 15% chain through mild 1x JPEG (Q70..95) or soft 1x halo.
        """
        draw = random.random()
        if draw < 0.12:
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
        return _jpeg_with_phase(pseudo, quality, subsampling=subsampling, phase=_sample_v3_jpeg_phase())

    def _restoration_v1(self, img: Image.Image) -> Image.Image:
        """
        Physically grounded degradation mix for 1x-grid pixel art restoration.

        Omits hue rotation and blind subpixel affine shifts that force MSE models
        into spatial/color averaging.
        """
        draw = random.random()
        if draw < 0.20:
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

        # Mild compound degradation: soft blur or mild rescale + JPEG + optional light noise.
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

    def _baseline(self, img):
        # 1. Scaling degradation (simulate upscaled pixel art with artifacts)
        scale = random.uniform(self.cfg.scale_range[0], self.cfg.scale_range[1])
        w, h = img.size
        new_w, new_h = max(1, int(w / scale)), max(1, int(h / scale))

        # Downscale
        down_method = random.choice(self.resample_methods)
        img_down = img.resize((new_w, new_h), resample=down_method)

        # Upscale back to original size (adds scaling artifacts)
        up_method = random.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC])
        img = img_down.resize((w, h), resample=up_method)

        # 2. Blur (anti-aliasing-like effect)
        if random.random() < self.cfg.blur_prob:
            radius = random.uniform(0.1, 1.0)
            img = img.filter(ImageFilter.GaussianBlur(radius))

        # 3. Subpixel shift
        if random.random() < self.cfg.shift_prob:
            dx = random.uniform(-0.5, 0.5)
            dy = random.uniform(-0.5, 0.5)
            img = img.transform(
                (w, h),
                Image.Transform.AFFINE,
                (1, 0, dx, 0, 1, dy),
                resample=Image.Resampling.BILINEAR,
            )

        # 4. Color jitter / palette drift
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

        # 5. JPEG-like artifact
        if random.random() < self.cfg.jpeg_prob:
            quality = random.randint(60, 95)
            img = _jpeg(img, quality)

        # 6. Noise
        noise_var = random.uniform(self.cfg.noise_var_range[0], self.cfg.noise_var_range[1])
        if noise_var > 0:
            t_img = F.to_tensor(img)
            noise = torch.randn_like(t_img) * (noise_var**0.5)
            t_img = torch.clamp(t_img + noise, 0.0, 1.0)
            img = F.to_pil_image(t_img)

        return img
