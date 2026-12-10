import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gated_residual import GatedResidualBlock


def _srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    rgb_c = rgb.clamp(0.0, 1.0)
    return torch.where(
        rgb_c <= 0.04045,
        rgb_c / 12.92,
        ((rgb_c + 0.055) / 1.055).clamp_min(1e-8) ** 2.4,
    )


def rgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB tensor in [0, 1] with channel dim -1 or 1 to OKLab."""
    if rgb.ndim == 4 and rgb.shape[1] == 3:
        # (B, 3, H, W)
        lin = _srgb_to_linear(rgb)
        r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
        l_ch = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp_min(1e-8) ** (
            1.0 / 3.0
        )
        m_ch = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp_min(1e-8) ** (
            1.0 / 3.0
        )
        s_ch = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp_min(1e-8) ** (
            1.0 / 3.0
        )
        L = 0.2104542553 * l_ch + 0.7936177850 * m_ch - 0.0040720468 * s_ch
        a = 1.9779984951 * l_ch - 2.4285922050 * m_ch + 0.4505937099 * s_ch
        b_lab = 0.0259040371 * l_ch + 0.7827717662 * m_ch - 0.8086757660 * s_ch
        return torch.stack((L, a, b_lab), dim=1)

    # (..., 3)
    lin = _srgb_to_linear(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ch = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp_min(1e-8) ** (1.0 / 3.0)
    m_ch = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp_min(1e-8) ** (1.0 / 3.0)
    s_ch = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp_min(1e-8) ** (1.0 / 3.0)
    L = 0.2104542553 * l_ch + 0.7936177850 * m_ch - 0.0040720468 * s_ch
    a = 1.9779984951 * l_ch - 2.4285922050 * m_ch + 0.4505937099 * s_ch
    b_lab = 0.0259040371 * l_ch + 0.7827717662 * m_ch - 0.8086757660 * s_ch
    return torch.stack((L, a, b_lab), dim=-1)


@torch.no_grad()
def extract_candidate_palette(x: torch.Tensor, palette_size: int = 32) -> torch.Tensor:
    """
    Extract a dynamic candidate RGB palette (B, K, 3) from input image/tile x (B, 3, H, W).

    Combines two complementary halves:
    - First K // 2 entries: flatness-weighted dominant flat-fill anchors from 5-bit RGB buckets,
      so clean interior fills dominate over anti-aliased edge halos.
    - Remaining K - K // 2 entries: iterative OKLab Farthest-Point Sampling (FPS) over all pixels,
      guaranteeing that isolated 1px specular highlights, eye glints, and rare accents are captured.
    """
    if palette_size < 2:
        raise ValueError(f"palette_size must be >= 2, got {palette_size!r}")

    x_f = x.detach().float().clamp(0.0, 1.0)
    b_size, _, h, w = x_f.shape
    n_pixels = h * w
    device = x_f.device

    # 1. Local flatness score: exp(-12 * max_4nbr_L1_diff)
    padded = F.pad(x_f, (1, 1, 1, 1), mode="replicate")
    diff_u = (x_f - padded[:, :, :-2, 1:-1]).abs().amax(dim=1)
    diff_d = (x_f - padded[:, :, 2:, 1:-1]).abs().amax(dim=1)
    diff_l = (x_f - padded[:, :, 1:-1, :-2]).abs().amax(dim=1)
    diff_r = (x_f - padded[:, :, 1:-1, 2:]).abs().amax(dim=1)
    max_nbr = torch.maximum(torch.maximum(diff_u, diff_d), torch.maximum(diff_l, diff_r))
    flat_w = torch.exp(-12.0 * max_nbr).reshape(b_size, n_pixels)  # (B, N)

    pixels_rgb = x_f.permute(0, 2, 3, 1).reshape(b_size, n_pixels, 3)  # (B, N, 3)
    pixels_lab = rgb_to_oklab(pixels_rgb)  # (B, N, 3)

    # 2. Coarse 5-bit bucket (32^3 = 32768 buckets) weighted by flatness
    k_flat = palette_size // 2
    k_fps = palette_size - k_flat
    q = (pixels_rgb * 31.0).round().long().clamp(0, 31)
    bucket_idx = (q[:, :, 0] << 10) | (q[:, :, 1] << 5) | q[:, :, 2]  # (B, N)

    num_buckets = 32768
    weight_acc = torch.zeros((b_size, num_buckets), device=device, dtype=torch.float32)
    weight_acc.scatter_add_(1, bucket_idx, flat_w + 1e-4)

    top_w, top_buckets = torch.topk(weight_acc, k=k_flat, dim=1, largest=True, sorted=True)

    # Compute flatness-weighted RGB mean for each selected bucket
    flat_anchors = torch.zeros((b_size, k_flat, 3), device=device, dtype=torch.float32)
    # Vectorized via bucket match: (B, N, 1) == (B, 1, k_flat)
    # Memory: B * N * 16 * 1 byte (for B=16, N=4096 -> 1 MB)
    matches = bucket_idx.unsqueeze(2) == top_buckets.unsqueeze(1)  # (B, N, k_flat)
    w_match = matches.float() * (flat_w + 1e-4).unsqueeze(2)  # (B, N, k_flat)
    denom = w_match.sum(dim=1, keepdim=True).clamp_min(1e-8)  # (B, 1, k_flat)
    weighted_rgb = torch.einsum("bnk,bnc->bkc", w_match, pixels_rgb) / denom.transpose(1, 2)

    # Fallback for empty buckets (when artwork has fewer than k_flat distinct buckets)
    fallback_rgb = weighted_rgb[:, 0:1, :].expand(-1, k_flat, -1)
    has_weight = (top_w > 0.0).unsqueeze(-1)
    flat_anchors = torch.where(has_weight, weighted_rgb, fallback_rgb)

    # 3. Iterative OKLab Farthest-Point Sampling for the remaining k_fps slots
    anchors_lab = rgb_to_oklab(flat_anchors)  # (B, k_flat, 3)
    # Initial min squared distance from every pixel to the flat anchors
    # cdist: (B, N, k_flat)
    min_dist = torch.cdist(pixels_lab, anchors_lab, p=2).amin(dim=2)  # (B, N)

    fps_colors = torch.empty((b_size, k_fps, 3), device=device, dtype=torch.float32)
    batch_arange = torch.arange(b_size, device=device)
    for step in range(k_fps):
        farthest_idx = min_dist.argmax(dim=1)  # (B,)
        chosen_rgb = pixels_rgb[batch_arange, farthest_idx]  # (B, 3)
        chosen_lab = pixels_lab[batch_arange, farthest_idx]  # (B, 3)
        fps_colors[:, step, :] = chosen_rgb
        if step + 1 < k_fps:
            dist_new = (pixels_lab - chosen_lab.unsqueeze(1)).norm(dim=-1)  # (B, N)
            min_dist = torch.minimum(min_dist, dist_new)

    return torch.cat((flat_anchors, fps_colors), dim=1).clamp(0.0, 1.0)


class PalettePointerHead(nn.Module):
    """
    Differentiable OKLab palette pointer head with bounded residual fallback.

    At initialization (step 0), query_proj and residual_proj are zero-initialized and log_beta
    is positive, so attention logits are dominated by negative OKLab distance to candidate colors.
    This anchors step 0 near exact nearest-palette identity before spatial refinement kicks in.
    """

    def __init__(
        self,
        in_channels: int,
        pointer_dim: int = 32,
        residual_cap: float = 0.25,
    ):
        super().__init__()
        self.pointer_dim = pointer_dim
        self.residual_cap = float(residual_cap)
        self.scale = 1.0 / math.sqrt(pointer_dim)

        self.query_proj = nn.Conv2d(in_channels, pointer_dim, kernel_size=1)
        nn.init.zeros_(self.query_proj.weight)
        nn.init.zeros_(self.query_proj.bias)

        self.temp_proj = nn.Conv2d(in_channels, 1, kernel_size=1)
        nn.init.zeros_(self.temp_proj.weight)
        nn.init.constant_(self.temp_proj.bias, -2.2)  # initial tau ~ 0.145

        self.res_proj = nn.Conv2d(in_channels, 3, kernel_size=1)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)

        self.key_mlp = nn.Sequential(
            nn.Linear(6, pointer_dim),
            nn.GELU(),
            nn.Linear(pointer_dim, pointer_dim),
        )
        # softplus(3.0) ~ 3.05 -> strong initial OKLab nearest-color bias
        self.log_beta = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))

    def forward(
        self,
        features: torch.Tensor,
        x_rgb: torch.Tensor,
        palette_rgb: torch.Tensor,
    ) -> torch.Tensor:
        # features: (B, C, H, W), x_rgb: (B, 3, H, W), palette_rgb: (B, K, 3)
        palette_lab = rgb_to_oklab(palette_rgb.float())  # (B, K, 3)
        x_lab = rgb_to_oklab(x_rgb.float())  # (B, 3, H, W)

        key_in = torch.cat((palette_rgb.float(), palette_lab), dim=-1).to(features.dtype)
        keys = self.key_mlp(key_in)  # (B, K, D)
        queries = self.query_proj(features)  # (B, D, H, W)

        sim = torch.einsum("bdhw,bkd->bkhw", queries.float(), keys.float()) * self.scale

        # Exact OKLab L2 distance: (B, K, H, W)
        diff = x_lab.unsqueeze(1) - palette_lab.unsqueeze(-1).unsqueeze(-1)
        dist = torch.sqrt((diff * diff).sum(dim=2) + 1e-8)

        beta = F.softplus(self.log_beta.float())
        tau = 0.05 + 0.95 * torch.sigmoid(self.temp_proj(features).float())
        logits = (sim - beta * dist) / tau
        probs = torch.softmax(logits, dim=1)  # (B, K, H, W)

        snapped = torch.einsum("bkhw,bkc->bchw", probs, palette_rgb.float())
        delta = self.residual_cap * torch.tanh(self.res_proj(features).float())
        return (snapped + delta).to(features.dtype)


class PaletteRefinerCNN(nn.Module):
    """
    Stage 8 Pass-2 palette-aware pixel-art refiner (palette_refiner_cnn).

    Takes a 1x RGB image or Pass-1 output, extracts a dynamic K=32 OKLab candidate palette
    (16 flatness-weighted flat fills + 16 OKLab FPS outliers) unless an explicit palette tensor
    is supplied, refines spatial context with a gated residual trunk, and outputs palette-snapped
    RGB modulated by polish_strength in [0, 1].
    """

    supports_polish_strength = True

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        out_channels: int = 3,
        num_blocks: int = 16,
        head_type: str = "rgb",
        palette_size: int = 32,
        pointer_dim: int = 32,
        residual_cap: float = 0.25,
    ):
        super().__init__()
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks!r}")
        if head_type != "rgb" or in_channels != 3 or out_channels != 3:
            raise ValueError("palette_refiner_cnn currently supports 3-channel RGB head_type='rgb'")

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.head_type = head_type
        self.palette_size = palette_size

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([GatedResidualBlock(base_channels) for _ in range(num_blocks)])
        self.fuse = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pointer_head = PalettePointerHead(
            in_channels=base_channels,
            pointer_dim=pointer_dim,
            residual_cap=residual_cap,
        )

    def _resolve_strength(
        self, polish_strength: float | torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        if isinstance(polish_strength, torch.Tensor):
            s = polish_strength.to(device=x.device, dtype=x.dtype)
            while s.ndim < 4:
                s = s.unsqueeze(-1)
            return s.clamp(0.0, 1.0)
        return torch.tensor(float(polish_strength), device=x.device, dtype=x.dtype).clamp(0.0, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        polish_strength: float | torch.Tensor = 1.0,
        palette: torch.Tensor | None = None,
    ) -> torch.Tensor:
        s = self._resolve_strength(polish_strength, x)
        if palette is None:
            cand_palette = extract_candidate_palette(x, palette_size=self.palette_size)
        else:
            cand_palette = palette.to(device=x.device, dtype=torch.float32).clamp(0.0, 1.0)
            if cand_palette.ndim == 2:
                cand_palette = cand_palette.unsqueeze(0).expand(x.shape[0], -1, -1)

        feat = self.stem(x)
        for block in self.blocks:
            feat = block(feat)
        feat = self.fuse(feat)

        refined = self.pointer_head(feat, x, cand_palette)
        return x + s * (refined - x)
