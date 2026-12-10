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
def extract_candidate_palette(
    x: torch.Tensor,
    palette_size: int = 48,
    *,
    fine_buckets: bool = True,
) -> torch.Tensor:
    """
    Extract a dynamic candidate RGB palette (B, K, 3) from input image/tile x (B, 3, H, W).

    Combines two complementary halves:
    - First K // 2 entries: flatness-weighted dominant flat-fill anchors (6-bit 64^3 buckets by
      default in Stage 8.1 so adjacent subtle ramp shades never average together, or 5-bit 32^3
      buckets when fine_buckets=False for legacy Stage 8.0 checkpoints).
    - Remaining K - K // 2 entries: iterative OKLab Farthest-Point Sampling (FPS) over all pixels,
      guaranteeing that isolated 1px specular highlights, eye glints, and rare accents are captured.
    """
    if palette_size < 2:
        raise ValueError(f"palette_size must be >= 2, got {palette_size!r}")

    x_f = x.detach().float().clamp(0.0, 1.0)
    b_size, _, h, w = x_f.shape
    n_pixels = h * w
    device = x_f.device

    padded = F.pad(x_f, (1, 1, 1, 1), mode="replicate")
    diff_u = (x_f - padded[:, :, :-2, 1:-1]).abs().amax(dim=1)
    diff_d = (x_f - padded[:, :, 2:, 1:-1]).abs().amax(dim=1)
    diff_l = (x_f - padded[:, :, 1:-1, :-2]).abs().amax(dim=1)
    diff_r = (x_f - padded[:, :, 1:-1, 2:]).abs().amax(dim=1)
    max_nbr = torch.maximum(torch.maximum(diff_u, diff_d), torch.maximum(diff_l, diff_r))
    flat_w = torch.exp(-12.0 * max_nbr).reshape(b_size, n_pixels)  # (B, N)

    pixels_rgb = x_f.permute(0, 2, 3, 1).reshape(b_size, n_pixels, 3)  # (B, N, 3)
    pixels_lab = rgb_to_oklab(pixels_rgb)  # (B, N, 3)

    k_flat = palette_size // 2
    k_fps = palette_size - k_flat
    if fine_buckets:
        q = (pixels_rgb * 63.0).round().long().clamp(0, 63)
        bucket_idx = (q[:, :, 0] << 12) | (q[:, :, 1] << 6) | q[:, :, 2]
        num_buckets = 262144
        pixel_w = flat_w * flat_w + 1e-4
    else:
        q = (pixels_rgb * 31.0).round().long().clamp(0, 31)
        bucket_idx = (q[:, :, 0] << 10) | (q[:, :, 1] << 5) | q[:, :, 2]
        num_buckets = 32768
        pixel_w = flat_w + 1e-4

    weight_acc = torch.zeros((b_size, num_buckets), device=device, dtype=torch.float32)
    weight_acc.scatter_add_(1, bucket_idx, pixel_w)

    top_w, top_buckets = torch.topk(weight_acc, k=k_flat, dim=1, largest=True, sorted=True)

    matches = bucket_idx.unsqueeze(2) == top_buckets.unsqueeze(1)  # (B, N, k_flat)
    w_match = matches.float() * pixel_w.unsqueeze(2)  # (B, N, k_flat)
    denom = w_match.sum(dim=1, keepdim=True).clamp_min(1e-8)  # (B, 1, k_flat)
    weighted_rgb = torch.einsum("bnk,bnc->bkc", w_match, pixels_rgb) / denom.transpose(1, 2)

    fallback_rgb = weighted_rgb[:, 0:1, :].expand(-1, k_flat, -1)
    has_weight = (top_w > 0.0).unsqueeze(-1)
    flat_anchors = torch.where(has_weight, weighted_rgb, fallback_rgb)

    anchors_lab = rgb_to_oklab(flat_anchors)  # (B, k_flat, 3)
    min_dist = torch.cdist(pixels_lab, anchors_lab, p=2, compute_mode="donot_use_mm_for_euclid_dist").amin(dim=2)  # (B, N)
    min_dist = torch.where(min_dist < 1e-5, torch.zeros_like(min_dist), min_dist)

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
    Differentiable OKLab palette pointer head with direct identity snap_gate and micro-residual.

    Stage 8.1 adds a per-pixel identity bypass gate (`snap_gate_proj`) with a small rectified
    deadzone (`relu(sigmoid(z) - 0.03) / 0.97`): already-clean plateau pixels and intentional
    isolated 1px details close `snap_gate -> 0.0` (exact bit-for-bit identity `x_rgb`), while
    edge halos, L-doubles, and flat-fill drift open `snap_gate -> 1.0` toward the OKLab palette.
    Legacy Stage 8.0 checkpoints without `snap_gate_proj` run in exact v1 mode via pre-hook.
    """

    def __init__(
        self,
        in_channels: int,
        pointer_dim: int = 32,
        residual_cap: float = 0.08,
        gate_deadzone: float = 0.03,
    ):
        super().__init__()
        self.pointer_dim = pointer_dim
        self.residual_cap = float(residual_cap)
        self.gate_deadzone = float(gate_deadzone)
        self.scale = 1.0 / math.sqrt(pointer_dim)
        self._legacy_v1_mode = False

        self.query_proj = nn.Conv2d(in_channels, pointer_dim, kernel_size=1)
        nn.init.zeros_(self.query_proj.weight)
        nn.init.zeros_(self.query_proj.bias)

        self.temp_proj = nn.Conv2d(in_channels, 1, kernel_size=1)
        nn.init.zeros_(self.temp_proj.weight)
        nn.init.constant_(self.temp_proj.bias, -2.2)

        self.res_proj = nn.Conv2d(in_channels, 3, kernel_size=1)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)

        self.snap_gate_proj = nn.Conv2d(in_channels, 1, kernel_size=1)
        nn.init.zeros_(self.snap_gate_proj.weight)
        nn.init.constant_(self.snap_gate_proj.bias, -1.8)  # initial gate ~0.115 after deadzone

        self.key_mlp = nn.Sequential(
            nn.Linear(6, pointer_dim),
            nn.GELU(),
            nn.Linear(pointer_dim, pointer_dim),
        )
        self.log_beta = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))

    def compute_snap_gate(self, features: torch.Tensor) -> torch.Tensor:
        if self._legacy_v1_mode:
            return torch.ones(
                (features.shape[0], 1, features.shape[2], features.shape[3]),
                device=features.device,
                dtype=torch.float32,
            )
        raw_gate = torch.sigmoid(self.snap_gate_proj(features).float())
        dz = self.gate_deadzone
        if dz <= 0.0:
            return raw_gate
        return F.relu(raw_gate - dz) / (1.0 - dz)

    def forward(
        self,
        features: torch.Tensor,
        x_rgb: torch.Tensor,
        palette_rgb: torch.Tensor,
    ) -> torch.Tensor:
        palette_lab = rgb_to_oklab(palette_rgb.float())  # (B, K, 3)
        x_lab = rgb_to_oklab(x_rgb.float())  # (B, 3, H, W)

        key_in = torch.cat((palette_rgb.float(), palette_lab), dim=-1).to(features.dtype)
        keys = self.key_mlp(key_in)  # (B, K, D)
        queries = self.query_proj(features)  # (B, D, H, W)

        b_size, dim, h, w = queries.shape
        k_size = keys.shape[1]
        q_flat = queries.float().reshape(b_size, dim, h * w)
        sim = torch.matmul(keys.float(), q_flat).reshape(b_size, k_size, h, w) * self.scale

        diff = x_lab.unsqueeze(1) - palette_lab.unsqueeze(-1).unsqueeze(-1)
        dist = torch.sqrt((diff * diff).sum(dim=2) + 1e-8)

        if self.training:
            beta = F.softplus(self.log_beta.float())
        else:
            beta = float(F.softplus(self.log_beta.detach().float()).item())
        if self._legacy_v1_mode:
            tau = 0.05 + 0.95 * torch.sigmoid(self.temp_proj(features).float())
            cap = 0.25
        else:
            tau = 0.02 + 0.48 * torch.sigmoid(self.temp_proj(features).float())
            cap = self.residual_cap

        logits = (sim - beta * dist) / tau
        probs = torch.softmax(logits, dim=1)  # (B, K, H, W)

        probs_flat = probs.reshape(b_size, k_size, h * w)
        pal_t = palette_rgb.float().transpose(1, 2)
        snapped = torch.matmul(pal_t, probs_flat).reshape(b_size, 3, h, w)
        delta = cap * torch.tanh(self.res_proj(features).float())
        pal_target = snapped + delta
        if self._legacy_v1_mode:
            return pal_target.to(features.dtype)

        snap_gate = self.compute_snap_gate(features)
        out = x_rgb.float() + snap_gate * (pal_target - x_rgb.float())
        return out.to(features.dtype)


class PaletteRefinerCNN(nn.Module):
    """
    Stage 8 / 8.1 Pass-2 palette-aware pixel-art refiner (palette_refiner_cnn).

    Stage 8.1 extracts a K=48 dynamic OKLab candidate palette (24 fine 6-bit flat-fill anchors +
    24 OKLab FPS outliers) and blends its OKLab pointer target with the input pixel via a direct
    rectified `snap_gate`, preserving clean pixels and isolated 1px accents bit-for-bit while
    retaining `strict=True` backwards compatibility with Stage 8.0 checkpoints.
    """

    supports_polish_strength = True

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        out_channels: int = 3,
        num_blocks: int = 16,
        head_type: str = "rgb",
        palette_size: int = 48,
        pointer_dim: int = 32,
        residual_cap: float = 0.08,
        default_polish_strength: float = 1.0,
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
        self.default_polish_strength = float(default_polish_strength)
        self._legacy_v1_mode = False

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
        self._register_load_state_dict_pre_hook(self._upgrade_legacy_v1_state_dict)

    def _upgrade_legacy_v1_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        w_key = f"{prefix}pointer_head.snap_gate_proj.weight"
        b_key = f"{prefix}pointer_head.snap_gate_proj.bias"
        query_key = f"{prefix}pointer_head.query_proj.weight"
        if query_key in state_dict and w_key not in state_dict:
            self._legacy_v1_mode = True
            self.pointer_head._legacy_v1_mode = True
            state_dict[w_key] = torch.zeros_like(self.pointer_head.snap_gate_proj.weight)
            state_dict[b_key] = torch.full_like(self.pointer_head.snap_gate_proj.bias, 20.0)
        elif w_key in state_dict:
            self._legacy_v1_mode = False
            self.pointer_head._legacy_v1_mode = False

    def _resolve_strength(
        self, polish_strength: float | torch.Tensor | None, x: torch.Tensor
    ) -> torch.Tensor:
        if polish_strength is None:
            polish_strength = self.default_polish_strength
        if isinstance(polish_strength, torch.Tensor):
            s = polish_strength.to(device=x.device, dtype=x.dtype)
            while s.ndim < 4:
                s = s.unsqueeze(-1)
            return s.clamp(0.0, 1.0)
        return torch.tensor(float(polish_strength), device=x.device, dtype=x.dtype).clamp(0.0, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        polish_strength: float | torch.Tensor | None = None,
        palette: torch.Tensor | None = None,
    ) -> torch.Tensor:
        s = self._resolve_strength(polish_strength, x)
        if palette is None:
            if self._legacy_v1_mode:
                cand_palette = extract_candidate_palette(x, palette_size=32, fine_buckets=False)
            else:
                cand_palette = extract_candidate_palette(
                    x, palette_size=self.palette_size, fine_buckets=True
                )
        else:
            cand_palette = palette.to(device=x.device, dtype=torch.float32).clamp(0.0, 1.0)
            if cand_palette.ndim == 2:
                cand_palette = cand_palette.unsqueeze(0).expand(x.shape[0], -1, -1)

        feat = self.stem(x)
        for block in self.blocks:
            feat = block(feat)
        feat = self.fuse(feat)

        refined = self.pointer_head(feat, x, cand_palette)
        out = x + s * (refined - x)
        if not self.training and not self._legacy_v1_mode:
            out = out.clamp(0.0, 1.0)
        return out
