import io
import random

import torch
import torchvision.transforms.functional as F
from PIL import Image, ImageFilter


def _jpeg(img, quality, *, subsampling=-1):
    with io.BytesIO() as buffer:
        img.save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def _rescale(img: Image.Image, scale: float, down_method, up_method) -> Image.Image:
    w, h = img.size
    new_w, new_h = max(1, int(w / scale)), max(1, int(h / scale))
    return img.resize((new_w, new_h), resample=down_method).resize((w, h), resample=up_method)


def bilinear_round_trip(img: Image.Image, reduced_size: tuple[int, int]) -> Image.Image:
    reduced = img.resize(reduced_size, Image.Resampling.BILINEAR)
    return reduced.resize(img.size, Image.Resampling.BILINEAR)


class DegradationPipeline:
    """
    Baseline degradation pipeline to synthesize 'nearly-pixel-art' from clean pixel art.
    """
    def __init__(self, config):
        self.cfg = config
        self.resample_methods = [
            Image.Resampling.NEAREST,
            Image.Resampling.BILINEAR,
            Image.Resampling.BICUBIC
        ]

    def uses_sparse_replacements(self) -> bool:
        """Whether this profile synthesizes whole-work sparse single-pixel color replacements."""
        return bool(self.cfg.enabled and getattr(self.cfg, "profile", None) == "near_pixelart_v2")

    def uses_detail_oversampling(self) -> bool:
        """Whether this profile oversamples patches containing authorial 1px isolated details."""
        return bool(self.cfg.enabled and getattr(self.cfg, "profile", None) == "near_pixelart_v2")

    def sample_rescale_size(self, size: tuple[int, int]) -> tuple[int, int] | None:
        """Choose the intermediate size on the original grid; None selects a local effect."""
        profile = getattr(self.cfg, "profile", None)
        if not self.cfg.enabled or profile not in ("near_pixelart_rescale_v1", "near_pixelart_v2"):
            return None
        width, height = size
        # Below 20 cells even a one-cell reduction exceeds 5%.
        if max(size) < 20 or random.random() >= 0.30:
            return None
        if min(size) >= 20:
            axes = random.choice(("x", "y", "xy"))
        else:
            axes = "x" if width >= 20 else "y"

        def shrink(length: int) -> int:
            # Integer losses from ceil(2% of length) through floor(5% of length).
            return length - random.randint((length + 49) // 50, length // 20)

        return (shrink(width) if "x" in axes else width, shrink(height) if "y" in axes else height)

    def apply(self, img: Image.Image) -> Image.Image:
        """Apply the profile when the supplied image is the entire work."""
        size = self.sample_rescale_size(img.size)
        if size is not None:
            return bilinear_round_trip(img, size)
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
        if profile == "clean_weak_mix":
            draw = random.random()
            if draw < 0.25:
                return img
            if draw < 0.375:
                return img.filter(ImageFilter.GaussianBlur(radius=0.5))
            if draw < 0.5:
                return _jpeg(img, 95, subsampling=0)
            return self._baseline(img)
        if profile == "restoration_v1":
            return self._restoration_v1(img)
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
            img = img.transform((w, h), Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy), resample=Image.Resampling.BILINEAR)

        # 4. Color jitter / palette drift
        if self.cfg.color_jitter_strength > 0:
            # simple brightness/contrast/hue adjustments
            b = random.uniform(max(0, 1 - self.cfg.color_jitter_strength), 1 + self.cfg.color_jitter_strength)
            c = random.uniform(max(0, 1 - self.cfg.color_jitter_strength), 1 + self.cfg.color_jitter_strength)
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
            noise = torch.randn_like(t_img) * (noise_var ** 0.5)
            t_img = torch.clamp(t_img + noise, 0.0, 1.0)
            img = F.to_pil_image(t_img)

        return img
