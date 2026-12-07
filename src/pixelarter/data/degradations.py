import io
import random

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image, ImageFilter

_SPARSE_REPLACEMENT_PROBS = {
    "near_pixelart_v2": 0.15,
    "near_pixelart_v3": 0.08,
}
_RESCALE_PROBS = {
    "near_pixelart_rescale_v1": 0.30,
    "near_pixelart_v2": 0.30,
    "near_pixelart_v3": 0.24,
}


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
            and getattr(self.cfg, "profile", None) in ("near_pixelart_v2", "near_pixelart_v3")
        )

    def uses_reflect_mcu_context(self) -> bool:
        """Whether dataset crops degrade MCU-aligned work subwindows and reflect borders."""
        return bool(
            self.cfg.enabled and getattr(self.cfg, "profile", None) == "near_pixelart_v3"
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
        """Optionally chain post-resize JPEG compression on near_pixelart_v3 whole-work resizes."""
        if (
            self.cfg.enabled
            and getattr(self.cfg, "profile", None) == "near_pixelart_v3"
            and random.random() < 0.20
        ):
            quality = random.randint(65, 88)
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
