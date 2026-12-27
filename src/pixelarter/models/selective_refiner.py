"""Stage 9 Pass-2 selective multi-scale pixel-art refiner (`selective_multiscale_refiner_cnn`).

Takes Pass-1 raw restoration output `F_raw` (from a frozen Pass-1 model such as
`stage87-v5-fonts05` in `eval()`) together with the original corrupted canvas `x_corrupt`
and optional `visible_mask` — never ground truth or target palette — and applies:

1. A multi-scale backbone (`1x` sharp residual trunk + anisotropic `1x7`/`7x1` axial
   stroke-context + optional Stage 9E `BilateralCurveContextBlock` (`L * R` two-sided
   curve/arch bridge gating) + `1/2x` and `1/4x` context branches fused back into `1x`
   with optional `ModeFiLM` dual-mode conditioning), preserving exact 1px edges and `2x2`
   dither phase alignment.
2. A dedicated **decision / selective gate head** (`edit_logits`) trained on the residual
   error of `F_raw` vs target with an asymmetric penalty for modifying already-correct
   `F_raw` pixels. During inference, rejected pixels (`edit_prob < gate_threshold`) pass
   through `F_raw` bit-for-bit without float round-trip drift.
3. A dedicated **color proposal head** combining a zero-initialized unconstrained coarse
   color-jump anchor (`coarse_proj`) with the Stage 8.2 `K=64` `PalettePointerHead`
   conditioned on `GlobalCanvasPalette` extracted from the full `F_raw` canvas, overcoming
   the exponential OKLab distance barrier when jumping from background color to stroke ink
   across broken gaps while retaining bit-exact legacy v1-v4 checkpoint compatibility.
"""

from __future__ import annotations

from collections import deque
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .gated_residual import GatedResidualBlock
from .palette_refiner import (
    GlobalCanvasPalette,
    PalettePointerHead,
    extract_global_canvas_palette,
    extract_stage82_candidate_palette,
    rgb_to_oklab,
)

_OFFSETS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_OFFSETS_8 = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)

# 8 paired opposing half-ray families in a 9x9 window (center at dy=0, dx=0).
# For every family, L and R lie in strictly disjoint open half-planes (dx < 0 vs dx > 0,
# or dy < 0 vs dy > 0), guaranteeing that any one-sided free line tip from any of the 8
# compass directions into open uniform background produces zero response on at least one arm,
# so `tanh(L) * tanh(R) == 0.0` identically.
_BILATERAL_CURVE_FAMILIES: tuple[
    tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]], ...
] = (
    # 0: Horizontal straight (0 deg)
    (((0, -1), (0, -2), (0, -3), (0, -4)), ((0, 1), (0, 2), (0, 3), (0, 4))),
    # 1: Vertical straight (90 deg)
    (((-1, 0), (-2, 0), (-3, 0), (-4, 0)), ((1, 0), (2, 0), (3, 0), (4, 0))),
    # 2: Main diagonal + shallow 2:1 / 1:2 (+45 deg, NW <-> SE)
    (((-1, -1), (-2, -2), (-1, -2), (-2, -1)), ((1, 1), (2, 2), (1, 2), (2, 1))),
    # 3: Anti-diagonal + shallow 2:1 / 1:2 (-45 deg, NE <-> SW)
    (((-1, 1), (-2, 2), (-1, 2), (-2, 1)), ((1, -1), (2, -2), (1, -2), (2, -1))),
    # 4: Top-apex horizontal arch / corner chamfer (anchors down-left & down-right)
    (((0, -1), (1, -1), (1, -2), (2, -3)), ((0, 1), (1, 1), (1, 2), (2, 3))),
    # 5: Bottom-apex horizontal arch / corner chamfer (anchors up-left & up-right)
    (((0, -1), (-1, -1), (-1, -2), (-2, -3)), ((0, 1), (-1, 1), (-1, 2), (-2, 3))),
    # 6: Left-apex vertical arch (anchors up-right & down-right)
    (((-1, 0), (-1, 1), (-2, 1), (-3, 2)), ((1, 0), (1, 1), (2, 1), (3, 2))),
    # 7: Right-apex vertical arch (anchors up-left & down-left)
    (((-1, 0), (-1, -1), (-2, -1), (-3, -2)), ((1, 0), (1, -1), (2, -1), (3, -2))),
)


def _build_bilateral_arm_flat_indices() -> torch.Tensor:
    """Return `(16, 4)` int64 flat indices in a `9x9` kernel (center = 40)."""
    rows: list[list[int]] = []
    for left_pts, right_pts in _BILATERAL_CURVE_FAMILIES:
        for arm in (left_pts, right_pts):
            rows.append([(4 + dy) * 9 + (4 + dx) for dy, dx in arm])
    return torch.tensor(rows, dtype=torch.long)


def _extract_low_component(
    start_y: int,
    start_x: int,
    low_mask: np.ndarray,
    visited: np.ndarray,
    offsets: tuple[tuple[int, int], ...],
) -> list[tuple[int, int]]:
    h, w = low_mask.shape
    visited[start_y, start_x] = True
    queue: deque[tuple[int, int]] = deque([(start_y, start_x)])
    comp: list[tuple[int, int]] = []
    while queue:
        cy, cx = queue.popleft()
        comp.append((cy, cx))
        for dy, dx in offsets:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and low_mask[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))
    return comp


def _validate_hysteresis_inputs(
    edit_prob: np.ndarray,
    visible_mask: np.ndarray | None,
    connectivity: int,
    max_component_pixels: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    prob = np.asarray(edit_prob)
    if prob.ndim != 2:
        raise ValueError(f"Expected 2D edit_prob, got shape {prob.shape}")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}")
    if max_component_pixels is not None and int(max_component_pixels) < 1:
        raise ValueError(
            f"max_component_pixels must be >= 1 when set, got {max_component_pixels!r}"
        )
    if visible_mask is None:
        return prob, np.ones(prob.shape, dtype=bool)
    vis = np.asarray(visible_mask) > 0
    if vis.shape != prob.shape:
        raise ValueError(f"visible_mask shape {vis.shape} does not match {prob.shape}")
    return prob, vis


def hysteresis_gate_mask(
    edit_prob: np.ndarray,
    visible_mask: np.ndarray | None,
    low_threshold: float,
    high_threshold: float | None = None,
    *,
    connectivity: int = 8,
    max_component_pixels: int | None = None,
) -> np.ndarray:
    """Two-threshold connected-component hysteresis gate on a 2D `edit_prob` map.

    Seeds pixels with `edit_prob >= high_threshold` and grows connected components
    (8-connected by default so 1px diagonal pixel-art strokes stay bridged) through
    `edit_prob >= low_threshold`. When `max_component_pixels` is set and a seeded
    component exceeds that size, it falls back to only its seed pixels so monotonicity
    `seed_mask <= out <= low_mask` always holds.
    """
    prob, vis = _validate_hysteresis_inputs(
        edit_prob, visible_mask, connectivity, max_component_pixels
    )
    low = float(low_threshold)
    low_mask = (prob >= low) & vis
    if high_threshold is None or float(high_threshold) <= low:
        return low_mask

    seed_mask = (prob >= float(high_threshold)) & vis
    if not np.any(seed_mask):
        return seed_mask

    offsets = _OFFSETS_8 if connectivity == 8 else _OFFSETS_4
    max_cap = None if max_component_pixels is None else int(max_component_pixels)
    out = np.zeros(prob.shape, dtype=bool)
    visited = np.zeros(prob.shape, dtype=bool)
    seed_ys, seed_xs = np.nonzero(seed_mask)

    for sy, sx in zip(seed_ys.tolist(), seed_xs.tolist(), strict=True):
        if visited[sy, sx]:
            continue
        comp = _extract_low_component(sy, sx, low_mask, visited, offsets)
        fallback_to_seeds = max_cap is not None and len(comp) > max_cap
        for cy, cx in comp:
            if not fallback_to_seeds or seed_mask[cy, cx]:
                out[cy, cx] = True
    return out


def _count_endpoint_clusters(points: set[tuple[int, int]]) -> int:
    """Count 8-connected clusters among a small set of boundary endpoint coordinates."""
    remaining = set(points)
    clusters = 0
    while remaining:
        clusters += 1
        stack = [remaining.pop()]
        while stack:
            cy, cx = stack.pop()
            for dy, dx in _OFFSETS_8:
                nb = (cy + dy, cx + dx)
                if nb in remaining:
                    remaining.remove(nb)
                    stack.append(nb)
    return clusters


def _classify_bridge_neighbors(
    comp: list[tuple[int, int]],
    f_f: np.ndarray,
    vis: np.ndarray,
    p_col: np.ndarray,
    f_col: np.ndarray,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    h, w = vis.shape
    comp_set = set(comp)
    endpoints: set[tuple[int, int]] = set()
    bg_neighbors: set[tuple[int, int]] = set()
    for cy, cx in comp:
        for dy, dx in _OFFSETS_8:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and vis[ny, nx] and (ny, nx) not in comp_set:
                nb_rgb = f_f[ny, nx]
                if float(np.linalg.norm(nb_rgb - p_col)) < float(np.linalg.norm(nb_rgb - f_col)):
                    endpoints.add((ny, nx))
                else:
                    bg_neighbors.add((ny, nx))
    return endpoints, bg_neighbors


def _component_bridge_evidence(
    comp: list[tuple[int, int]],
    bg_neighbors: set[tuple[int, int]],
    s_f: np.ndarray,
    p_col: np.ndarray,
    min_contrast: float,
) -> float | None:
    bg_ys = [pt[0] for pt in bg_neighbors]
    bg_xs = [pt[1] for pt in bg_neighbors]
    global_bg = np.median(s_f[bg_ys, bg_xs], axis=0)
    vec = p_col - global_bg
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm < min_contrast:
        return None
    vec_unit = vec / vec_norm

    max_evidence = 0.0
    for cy, cx in comp:
        local_pts = [(cy + dy, cx + dx) for dy, dx in _OFFSETS_8 if (cy + dy, cx + dx) in bg_neighbors]
        if local_pts:
            local_bg = np.median(s_f[[p[0] for p in local_pts], [p[1] for p in local_pts]], axis=0)
        else:
            local_bg = global_bg
        proj = float(np.dot(s_f[cy, cx] - local_bg, vec_unit))
        if proj > max_evidence:
            max_evidence = proj
    return max_evidence


def filter_unbacked_bridges(
    active_mask: np.ndarray,
    f_raw_u8: np.ndarray,
    proposed_u8: np.ndarray,
    source_rgb: np.ndarray,
    visible_mask: np.ndarray | None = None,
    *,
    min_evidence_delta: float = 10.0,
    min_bridge_pixels: int = 2,
    min_stroke_contrast: float = 12.0,
    connectivity: int = 8,
) -> np.ndarray:
    """Suppress multi-pixel Pass-2 bridges over completely clean background in `source_rgb`.

    Blocks connected edit components of size `>= min_bridge_pixels` that connect two or
    more distinct stroke-colored endpoint clusters in `f_raw_u8` across a background region
    where `source_rgb` shows no directional evidence (darkening, blur, or residual trace)
    toward `proposed_u8` relative to adjacent background pixels. Single-pixel edits
    (`len < min_bridge_pixels`) and non-bridging edits are always preserved.
    """
    active = np.asarray(active_mask, dtype=bool)
    delta = float(min_evidence_delta)
    if delta <= 0.0 or not np.any(active):
        return active.copy()

    h, w = active.shape
    vis = np.ones((h, w), dtype=bool) if visible_mask is None else (np.asarray(visible_mask) > 0)
    f_f = np.asarray(f_raw_u8, dtype=np.float32)
    p_f = np.asarray(proposed_u8, dtype=np.float32)
    s_f = np.asarray(source_rgb, dtype=np.float32)
    offsets = _OFFSETS_8 if connectivity == 8 else _OFFSETS_4
    min_px = max(2, int(min_bridge_pixels))
    min_contrast = float(min_stroke_contrast)

    out = active.copy()
    visited = np.zeros((h, w), dtype=bool)
    ys_all, xs_all = np.nonzero(active & vis)

    for sy, sx in zip(ys_all.tolist(), xs_all.tolist(), strict=True):
        if visited[sy, sx]:
            continue
        comp = _extract_low_component(sy, sx, active & vis, visited, offsets)
        if len(comp) < min_px:
            continue
        comp_ys = [pt[0] for pt in comp]
        comp_xs = [pt[1] for pt in comp]
        p_col = p_f[comp_ys, comp_xs].mean(axis=0)
        f_col = f_f[comp_ys, comp_xs].mean(axis=0)
        if float(np.linalg.norm(p_col - f_col)) < min_contrast:
            continue
        endpoints, bg_neighbors = _classify_bridge_neighbors(comp, f_f, vis, p_col, f_col)
        if len(bg_neighbors) < 2 or _count_endpoint_clusters(endpoints) < 2:
            continue
        evidence = _component_bridge_evidence(comp, bg_neighbors, s_f, p_col, min_contrast)
        if evidence is not None and evidence < delta:
            out[comp_ys, comp_xs] = False

    return out


class AxialStrokeContextBlock(nn.Module):
    """Anisotropic 1x7 and 7x1 depthwise-separable stroke context on the 1x trunk.

    Extends directional reach across 3..5 px horizontal/vertical gaps without smearing
    perpendicular 1px edges.
    """

    def __init__(self, channels: int, residual_scale: float = 0.1):
        super().__init__()
        self.dw_h = nn.Conv2d(
            channels, channels, kernel_size=(1, 7), padding=(0, 3), groups=channels
        )
        self.dw_v = nn.Conv2d(
            channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels
        )
        self.pw = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.residual_scale = float(residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.dw_h(x))
        v = F.gelu(self.dw_v(x))
        return x + self.residual_scale * self.pw(torch.cat((h, v), dim=1))


class BilateralCurveContextBlock(nn.Module):
    """Stage 9E two-sided curve, diagonal, and arch bridge context (`tanh(L) * tanh(R)`).

    Evaluates 8 opposing half-ray families in a `9x9` zero-sum center-contrast depthwise
    footprint (`0 deg`, `90 deg`, `+-45 deg` shallow diagonals, and 4 curved arch orientations).
    Because each half-ray measures contrast relative to `(0, 0)` across disjoint half-planes
    and `out_proj` is bias-free, any one-sided free `line_tip` terminating into uniform open
    background yields an identically zero residual while two-sided curved arches and gaps fire.
    """

    def __init__(self, channels: int, init_scale: float = 0.15):
        super().__init__()
        self.channels = int(channels)
        self.mid_ch = max(32, self.channels // 2)
        self.in_proj = nn.Conv2d(self.channels, self.mid_ch, kernel_size=1)
        self.arm_weights = nn.Parameter(torch.empty(self.mid_ch, 16, 4))
        nn.init.normal_(self.arm_weights, mean=0.25, std=0.05)
        self.register_buffer("_arm_flat_idx", _build_bilateral_arm_flat_indices(), persistent=False)
        self.out_proj = nn.Sequential(
            nn.Conv2d(self.mid_ch * 8, self.channels, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=False),
        )
        nn.init.normal_(self.out_proj[-1].weight, mean=0.0, std=0.01)
        self.residual_scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))

    def build_zero_sum_kernels(self, dtype: torch.dtype) -> torch.Tensor:
        """Assemble `(mid_ch * 16, 1, 9, 9)` zero-sum center-contrast depthwise kernels."""
        base = self.arm_weights.new_zeros((self.mid_ch, 16, 81))
        idx = self._arm_flat_idx.unsqueeze(0).expand(self.mid_ch, -1, -1)
        placed = base.scatter(2, idx, self.arm_weights)
        center_idx = torch.full(
            (self.mid_ch, 16, 1), 40, device=self.arm_weights.device, dtype=torch.long
        )
        center_vals = -self.arm_weights.sum(dim=-1, keepdim=True)
        full = placed.scatter(2, center_idx, center_vals)
        return full.reshape(self.mid_ch * 16, 1, 9, 9).to(dtype=dtype)

    def forward_bridge_map(self, x: torch.Tensor) -> torch.Tensor:
        """Return `(B, mid_ch, 8, H, W)` multiplicative `tanh(L) * tanh(R)` bridge activations."""
        b, _, h, w = x.shape
        u = F.gelu(self.in_proj(x))
        kernel = self.build_zero_sum_kernels(u.dtype)
        rays = F.conv2d(u, kernel, padding=4, groups=self.mid_ch)
        rays = rays.view(b, self.mid_ch, 8, 2, h, w)
        return torch.tanh(rays[:, :, :, 0]) * torch.tanh(rays[:, :, :, 1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        bridge = self.forward_bridge_map(x).reshape(b, self.mid_ch * 8, h, w)
        delta = self.out_proj(bridge)
        return x + self.residual_scale.to(x.dtype) * delta


class ModeFiLM(nn.Module):
    """Zero-initialized Feature-wise Linear Modulation conditioned on `refine_mode in [0, 1]`.

    `refine_mode = 0.0` designates surgical pixel-art / JPEG / quasi restoration (default),
    while `refine_mode = 1.0` designates smooth non-pixel-art 2D illustration conversion.
    Completely independent of `polish_strength` so both `0.0` and `1.0` execute full Pass-2 edits.
    """

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(32, int(channels) // 4)
        self.mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, int(channels) * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feat: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
        m = mode.reshape(feat.shape[0], 1).to(device=feat.device, dtype=feat.dtype).clamp(0.0, 1.0)
        emb = torch.cat((m, 1.0 - m), dim=1)
        gb = self.mlp(emb).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * torch.tanh(beta)


def _even_hook_positions(num_blocks: int, count: int) -> tuple[int, ...]:
    if count <= 0:
        return ()
    return tuple(((i + 1) * num_blocks) // (count + 1) for i in range(count))


class RegionSelfAttentionBlock(nn.Module):
    """Stage 10 global 1/8x region self-attention + translation-equivariant DWConv FFN.

    Gives every 1x pixel full-window awareness of surrounding regions (faces, eyebrows, eyes,
    hair silhouettes, exterior sky/backdrop) using exact `torch.bmm` attention so `gpu_profile`
    traces arithmetic intensity cleanly and arbitrary HxW canvas sizes work at inference.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        ffn_ratio: int = 2,
        window_size: int | None = None,
    ):
        super().__init__()
        heads = num_heads if channels % num_heads == 0 else 1
        self.channels = channels
        self.num_heads = heads
        self.head_dim = channels // heads
        self.scale = float(self.head_dim) ** -0.5
        if window_size is not None and window_size < 1:
            raise ValueError(f"window_size must be >= 1 or None, got {window_size!r}")
        self.window_size = window_size

        self.norm1 = nn.GroupNorm(min(8, channels) if channels % min(8, channels) == 0 else 1, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.proj.bias)

        hidden = max(channels, channels * ffn_ratio)
        self.norm2 = nn.GroupNorm(min(8, channels) if channels % min(8, channels) == 0 else 1, channels)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc2.bias)

    def _attend_2d(self, x_norm: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x_norm.shape
        n = h * w
        qkv = self.qkv(x_norm).reshape(b, 3, self.num_heads, self.head_dim, n)
        q = qkv[:, 0].permute(0, 1, 3, 2).reshape(b * self.num_heads, n, self.head_dim)
        k = qkv[:, 1].reshape(b * self.num_heads, self.head_dim, n)
        v = qkv[:, 2].permute(0, 1, 3, 2).reshape(b * self.num_heads, n, self.head_dim)

        attn = torch.bmm(q, k) * self.scale
        attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(v.dtype)
        out = torch.bmm(attn, v)
        return out.reshape(b, self.num_heads, n, self.head_dim).permute(0, 1, 3, 2).reshape(b, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_norm = self.norm1(x)
        ws = self.window_size
        if ws is not None and (h > ws or w > ws):
            pad_h = (-h) % ws
            pad_w = (-w) % ws
            if pad_h or pad_w:
                x_norm = F.pad(x_norm, (0, pad_w, 0, pad_h), mode="replicate")
            hp, wp = x_norm.shape[-2:]
            nh, nw = hp // ws, wp // ws
            wins = (
                x_norm.reshape(b, c, nh, ws, nw, ws)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(b * nh * nw, c, ws, ws)
            )
            out = (
                self._attend_2d(wins)
                .reshape(b, nh, nw, c, ws, ws)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(b, c, hp, wp)[:, :, :h, :w]
            )
        else:
            out = self._attend_2d(x_norm)
        x = x + self.proj(out)

        ffn = self.fc2(self.act(self.dwconv(self.fc1(self.norm2(x)))))
        return x + ffn


class RegionBoundaryEvidenceGate(nn.Module):
    """Stage 10 zero-init FiLM modulator driven by deterministic input-evidence & region contrast.

    Computes 7 physical channels directly from `(x_corrupt, f_raw, visible)`:
    - `|x_corrupt - avg3x3(x_corrupt)|` (3 ch): local input-evidence (near 0 on clean uniform skin
      between eyebrows, high on real JPEG/blur/broken-stroke traces).
    - `f_raw - avg9x9(f_raw)` (3 ch): exterior-vs-interior silhouette contrast for background bleed.
    - `visible` (1 ch).
    Output projection is zero-initialized so step-0 behavior is bit-identical to Stage 9E.
    """

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(32, channels // 4)
        self.net = nn.Sequential(
            nn.Conv2d(7, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels * 2, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        feat: torch.Tensor,
        x_corrupt: torch.Tensor,
        f_raw: torch.Tensor,
        visible: torch.Tensor,
    ) -> torch.Tensor:
        x_local = F.avg_pool2d(x_corrupt, kernel_size=3, stride=1, padding=1)
        x_evidence = (x_corrupt - x_local).abs()
        f_region = F.avg_pool2d(f_raw, kernel_size=9, stride=1, padding=4)
        f_delta = f_raw - f_region
        ev = torch.cat((x_evidence, f_delta, visible), dim=1).to(dtype=feat.dtype)
        gamma, beta = self.net(ev).chunk(2, dim=1)
        return feat * (1.0 + 0.5 * torch.tanh(gamma)) + beta


class SelectiveMultiScaleRefinerCNN(nn.Module):
    """Stage 9 Pass-2 selective multi-scale refiner (`128 -> 64` or Stage 9E `160 -> 64`)."""

    accepts_source_rgb: bool = True
    uses_global_canvas_palette: bool = True
    supports_polish_strength: bool = True
    default_input_size: int = 128
    default_target_size: int = 64

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 96,
        out_channels: int = 3,
        num_blocks: int = 8,
        head_type: str = "rgb",
        palette_size: int = 64,
        pointer_dim: int = 32,
        residual_cap: float = 0.08,
        default_polish_strength: float = 1.0,
        default_gate_threshold: float = 0.5,
        default_gate_high_threshold: float | None = None,
        default_gate_max_component_pixels: int | None = None,
        default_gate_bridge_guard_delta: float | None = None,
        init_gate_bias: float = -3.5,
        curve_context_blocks: int | None = None,
        film_conditioning: bool | None = None,
        region_aware_context: bool | None = None,
        multiscale_region_context: bool | None = None,
        exterior_bg_head: bool | None = None,
        grid_parity_input: bool | None = None,
        dither_gate_head: bool | None = None,
        default_dither_gate_threshold: float | None = None,
        default_dither_gate_high_threshold: float | None = None,
        default_dither_gate_max_component_pixels: int | None = None,
        default_refine_mode: float = 0.0,
        gradient_checkpointing: bool | Literal["partial"] | None = None,
    ):
        super().__init__()
        if num_blocks < 2:
            raise ValueError(f"num_blocks must be >= 2, got {num_blocks!r}")
        if head_type != "rgb" or in_channels != 3 or out_channels != 3:
            raise ValueError(
                "selective_multiscale_refiner_cnn currently supports 3-channel RGB head_type='rgb'"
            )
        if not 0.0 < default_gate_threshold < 1.0:
            raise ValueError(
                f"default_gate_threshold must be in (0, 1), got {default_gate_threshold!r}"
            )

        resolved_curve_blocks = (
            (4 if num_blocks >= 24 else 0)
            if curve_context_blocks is None
            else int(curve_context_blocks)
        )
        if resolved_curve_blocks < 0:
            raise ValueError(f"curve_context_blocks must be >= 0, got {resolved_curve_blocks!r}")
        resolved_film = (num_blocks >= 24) if film_conditioning is None else bool(film_conditioning)
        resolved_multiscale_region = (
            bool(multiscale_region_context) if multiscale_region_context is not None else False
        )
        resolved_region = (
            (bool(region_aware_context) if region_aware_context is not None else False)
            or resolved_multiscale_region
        )
        resolved_exterior_bg = bool(exterior_bg_head) if exterior_bg_head is not None else False
        resolved_grid_parity = bool(grid_parity_input) if grid_parity_input is not None else False
        resolved_dither_gate = bool(dither_gate_head) if dither_gate_head is not None else False

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.head_type = head_type
        self.palette_size = palette_size
        self.curve_context_blocks = resolved_curve_blocks
        self.uses_film_conditioning = resolved_film
        self.uses_region_aware_context = resolved_region
        self.uses_multiscale_region_context = resolved_multiscale_region
        self.uses_exterior_bg_head = resolved_exterior_bg
        self.uses_grid_parity_input = resolved_grid_parity
        self.uses_dither_gate_head = resolved_dither_gate
        if (
            gradient_checkpointing is not None
            and type(gradient_checkpointing) is not bool
            and gradient_checkpointing != "partial"
        ):
            raise ValueError("gradient_checkpointing must be True, False, 'partial' or None")
        self.partial_checkpointing = gradient_checkpointing == "partial"
        self.gradient_checkpointing = (
            (num_blocks >= 24) if gradient_checkpointing is None else bool(gradient_checkpointing)
        )
        self.default_refine_mode = float(default_refine_mode)
        self.default_polish_strength = float(default_polish_strength)
        self.default_gate_threshold = float(default_gate_threshold)
        self.default_gate_high_threshold = (
            None if default_gate_high_threshold is None else float(default_gate_high_threshold)
        )
        self.default_gate_max_component_pixels = (
            None
            if default_gate_max_component_pixels is None
            else int(default_gate_max_component_pixels)
        )
        self.default_gate_bridge_guard_delta = (
            None
            if default_gate_bridge_guard_delta is None
            else float(default_gate_bridge_guard_delta)
        )
        self.default_dither_gate_threshold = (
            None
            if default_dither_gate_threshold is None
            else float(default_dither_gate_threshold)
        )
        self.default_dither_gate_high_threshold = (
            None
            if default_dither_gate_high_threshold is None
            else float(default_dither_gate_high_threshold)
        )
        self.default_dither_gate_max_component_pixels = (
            None
            if default_dither_gate_max_component_pixels is None
            else int(default_dither_gate_max_component_pixels)
        )

        # Input channels: [x_corrupt (3), f_raw (3), x_corrupt - f_raw (3), visible (1)] = 10.
        self.stem = nn.Sequential(
            nn.Conv2d(10, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # Sharp 1x trunk split around axial stroke context and multi-scale fusion.
        n_pre = max(1, num_blocks // 2)
        n_post = max(1, num_blocks - n_pre)
        self.pre_blocks = nn.ModuleList([GatedResidualBlock(base_channels) for _ in range(n_pre)])
        self.axial_ctx = AxialStrokeContextBlock(base_channels)

        # 1/2x context branch (exact 2x2 stride preserves 2x2 dither phase on aligned tiles).
        mid_ch = max(32, base_channels)
        self.down_half = nn.Sequential(
            nn.Conv2d(base_channels, mid_ch, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )
        self.half_blocks = nn.ModuleList([GatedResidualBlock(mid_ch), GatedResidualBlock(mid_ch)])
        self.up_half_proj = nn.Conv2d(mid_ch, base_channels, kernel_size=3, padding=1)
        nn.init.normal_(self.up_half_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.up_half_proj.bias)
        self.scale_half = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        # 1/4x context branch (effective 4x receptive field for multi-pixel gaps & fills).
        low_ch = max(32, base_channels)
        self.down_quarter = nn.Sequential(
            nn.Conv2d(mid_ch, low_ch, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )
        self.quarter_blocks = nn.ModuleList(
            [GatedResidualBlock(low_ch), GatedResidualBlock(low_ch)]
        )
        self.up_quarter_proj = nn.Conv2d(low_ch, base_channels, kernel_size=3, padding=1)
        nn.init.normal_(self.up_quarter_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.up_quarter_proj.bias)
        self.scale_quarter = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        self.post_blocks = nn.ModuleList([GatedResidualBlock(base_channels) for _ in range(n_post)])
        self.fuse = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # Head 1: Decision / selective gate head (edit_logits).
        gate_hidden = max(16, base_channels // 2)
        self.decision_head = nn.Sequential(
            nn.Conv2d(base_channels, gate_hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(gate_hidden, 1, kernel_size=1),
        )
        nn.init.normal_(self.decision_head[-1].weight, mean=0.0, std=0.01)
        nn.init.constant_(self.decision_head[-1].bias, float(init_gate_bias))

        # Head 2: Fixed K=64 OKLab palette pointer head anchored on coarse_rgb + GlobalCanvasPalette.
        self.pointer_head = PalettePointerHead(
            in_channels=base_channels,
            pointer_dim=pointer_dim,
            residual_cap=residual_cap,
        )
        nn.init.constant_(self.pointer_head.snap_gate_proj.bias, 2.0)
        nn.init.normal_(self.pointer_head.query_proj.weight, mean=0.0, std=0.01)

        # Stage 9A-v2 coarse color-jump anchor head (constructed after pointer_head so legacy RNG
        # stream and step-0 tile-seam sharpness stay bit-exact; zero-init output layer == F_raw at step 0).
        self.coarse_proj = nn.Sequential(
            nn.Conv2d(base_channels, gate_hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(gate_hidden, 3, kernel_size=1),
        )
        nn.init.zeros_(self.coarse_proj[-1].weight)
        nn.init.zeros_(self.coarse_proj[-1].bias)

        # Stage 9E Ultra modules appended strictly at the end (and omitted when disabled)
        # so all num_blocks < 24 checkpoints (9A, 9A-v2, 9C, 9D) stay 100% bit-exact.
        if resolved_curve_blocks > 0:
            n_c_pre = resolved_curve_blocks // 2
            n_c_post = resolved_curve_blocks - n_c_pre
            self._pre_curve_hooks = _even_hook_positions(n_pre, n_c_pre)
            self._post_curve_hooks = _even_hook_positions(n_post, n_c_post)
            self.pre_curve_blocks: nn.ModuleList | None = nn.ModuleList(
                [BilateralCurveContextBlock(base_channels) for _ in range(n_c_pre)]
            )
            self.post_curve_blocks: nn.ModuleList | None = nn.ModuleList(
                [BilateralCurveContextBlock(base_channels) for _ in range(n_c_post)]
            )
        else:
            self._pre_curve_hooks = ()
            self._post_curve_hooks = ()
            self.pre_curve_blocks = None
            self.post_curve_blocks = None

        if resolved_film:
            self.film_mid: ModeFiLM | None = ModeFiLM(base_channels)
            self.film_head: ModeFiLM | None = ModeFiLM(base_channels)
        else:
            self.film_mid = None
            self.film_head = None

        # Stage 10 Region-Aware Context appended strictly at the end (omitted when disabled)
        # so all Stage 9A-9E checkpoints stay 100% bit-exact and warm-start cleanly.
        if resolved_region:
            self.down_eighth: nn.Sequential | None = nn.Sequential(
                nn.Conv2d(low_ch, low_ch, kernel_size=2, stride=2),
                nn.ReLU(inplace=True),
            )
            self.region_attn: RegionSelfAttentionBlock | None = RegionSelfAttentionBlock(low_ch)
            self.up_eighth_proj: nn.Conv2d | None = nn.Conv2d(
                low_ch, base_channels, kernel_size=3, padding=1
            )
            nn.init.zeros_(self.up_eighth_proj.weight)
            nn.init.zeros_(self.up_eighth_proj.bias)
            self.scale_eighth: nn.Parameter | None = nn.Parameter(
                torch.tensor(0.1, dtype=torch.float32)
            )
            self.region_boundary_gate: RegionBoundaryEvidenceGate | None = (
                RegionBoundaryEvidenceGate(base_channels)
            )
        else:
            self.down_eighth = None
            self.region_attn = None
            self.up_eighth_proj = None
            self.scale_eighth = None
            self.region_boundary_gate = None

        # Stage 11 Phase 2 modules appended strictly at the end (omitted when disabled)
        # so Stage 9A-9E and Stage 10 checkpoints stay 100% bit-exact and warm-start cleanly.
        self._init_stage11_modules(
            low_ch=low_ch,
            base_channels=base_channels,
            gate_hidden=gate_hidden,
            multiscale_region=resolved_multiscale_region,
            exterior_bg=resolved_exterior_bg,
        )
        self._init_stage12_modules(
            base_channels=base_channels,
            gate_hidden=gate_hidden,
            init_gate_bias=init_gate_bias,
            grid_parity=resolved_grid_parity,
            dither_gate=resolved_dither_gate,
        )

        self._register_load_state_dict_pre_hook(self._upgrade_legacy_state_dict)

    def _init_stage11_modules(
        self,
        *,
        low_ch: int,
        base_channels: int,
        gate_hidden: int,
        multiscale_region: bool,
        exterior_bg: bool,
    ) -> None:
        if multiscale_region:
            self.region_attn_quarter: RegionSelfAttentionBlock | None = RegionSelfAttentionBlock(
                low_ch, window_size=16
            )
            self.up_quarter_region_proj: nn.Conv2d | None = nn.Conv2d(
                low_ch, base_channels, kernel_size=3, padding=1
            )
            nn.init.zeros_(self.up_quarter_region_proj.weight)
            nn.init.zeros_(self.up_quarter_region_proj.bias)
            self.scale_quarter_region: nn.Parameter | None = nn.Parameter(
                torch.tensor(0.1, dtype=torch.float32)
            )
        else:
            self.region_attn_quarter = None
            self.up_quarter_region_proj = None
            self.scale_quarter_region = None

        if exterior_bg:
            self.exterior_bg_head: nn.Sequential | None = nn.Sequential(
                nn.Conv2d(base_channels, gate_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(gate_hidden, 1, kernel_size=1),
            )
            nn.init.normal_(self.exterior_bg_head[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.exterior_bg_head[-1].bias)
            self.exterior_bg_inject: nn.Sequential | None = nn.Sequential(
                nn.Conv2d(2, gate_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(gate_hidden, base_channels, kernel_size=1),
            )
            nn.init.zeros_(self.exterior_bg_inject[-1].weight)
            nn.init.zeros_(self.exterior_bg_inject[-1].bias)
        else:
            self.exterior_bg_head = None
            self.exterior_bg_inject = None

    def _init_stage12_modules(
        self,
        *,
        base_channels: int,
        gate_hidden: int,
        init_gate_bias: float,
        grid_parity: bool,
        dither_gate: bool,
    ) -> None:
        if grid_parity:
            self.grid_parity_inject: nn.Conv2d | None = nn.Conv2d(
                3, base_channels, kernel_size=1, bias=False
            )
            nn.init.zeros_(self.grid_parity_inject.weight)
        else:
            self.grid_parity_inject = None

        if dither_gate:
            self.dither_gate_head: nn.Sequential | None = nn.Sequential(
                nn.Conv2d(base_channels, gate_hidden, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(gate_hidden, 1, kernel_size=1),
            )
            nn.init.normal_(self.dither_gate_head[-1].weight, mean=0.0, std=0.01)
            nn.init.constant_(self.dither_gate_head[-1].bias, float(init_gate_bias))
        else:
            self.dither_gate_head = None

    def _upgrade_legacy_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        """Backfill zero-initialized `coarse_proj` on Stage 9A v1 checkpoints for bit-exact parity."""
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        stem_key = f"{prefix}stem.0.weight"
        coarse_w0 = f"{prefix}coarse_proj.0.weight"
        if stem_key in state_dict and coarse_w0 not in state_dict:
            state_dict[coarse_w0] = torch.zeros_like(self.coarse_proj[0].weight)
            state_dict[f"{prefix}coarse_proj.0.bias"] = torch.zeros_like(self.coarse_proj[0].bias)
            state_dict[f"{prefix}coarse_proj.2.weight"] = torch.zeros_like(
                self.coarse_proj[2].weight
            )
            state_dict[f"{prefix}coarse_proj.2.bias"] = torch.zeros_like(self.coarse_proj[2].bias)
        if stem_key in state_dict:
            self._backfill_optional_modules(state_dict, prefix)

    def _backfill_optional_modules(
        self, state_dict: dict[str, torch.Tensor], prefix: str
    ) -> None:
        own: dict[str, torch.Tensor] | None = None
        groups: list[tuple[bool, str, tuple[str, ...]]] = [
            (
                self.uses_region_aware_context,
                f"{prefix}region_attn.qkv.weight",
                (
                    "down_eighth.",
                    "region_attn.",
                    "up_eighth_proj.",
                    "scale_eighth",
                    "region_boundary_gate.",
                ),
            ),
            (
                self.uses_multiscale_region_context,
                f"{prefix}region_attn_quarter.qkv.weight",
                ("region_attn_quarter.", "up_quarter_region_proj.", "scale_quarter_region"),
            ),
            (
                self.uses_exterior_bg_head,
                f"{prefix}exterior_bg_head.0.weight",
                ("exterior_bg_head.", "exterior_bg_inject."),
            ),
            (
                self.uses_grid_parity_input,
                f"{prefix}grid_parity_inject.weight",
                ("grid_parity_inject.",),
            ),
            (
                self.uses_dither_gate_head,
                f"{prefix}dither_gate_head.0.weight",
                ("dither_gate_head.",),
            ),
        ]
        for enabled, sentinel_key, mod_prefixes in groups:
            if not enabled or sentinel_key in state_dict:
                continue
            if own is None:
                own = self.state_dict()
            for mod_prefix in mod_prefixes:
                for k, v in own.items():
                    if k == mod_prefix or k.startswith(mod_prefix):
                        state_dict.setdefault(f"{prefix}{k}", v.detach().clone())

    _STAGE10_FAST_PREFIXES: tuple[str, ...] = (
        "down_eighth.",
        "region_attn.",
        "up_eighth_proj.",
        "scale_eighth",
        "region_boundary_gate.",
        "region_attn_quarter.",
        "up_quarter_region_proj.",
        "scale_quarter_region",
        "exterior_bg_head.",
        "exterior_bg_inject.",
        "grid_parity_inject.",
        "dither_gate_head.",
        "decision_head.",
        "coarse_proj.",
        "pointer_head.",
    )

    def build_optimizer_param_groups(
        self,
        base_lr: float,
        epoch_1b: int = 1,
        *,
        stem_lr_mult: float | None = None,
    ) -> list[dict]:
        """Build 1-group (legacy) or 2-group (warm-start differential-LR) optimizer groups."""
        del epoch_1b
        if stem_lr_mult is None:
            return [
                {
                    "params": [p for p in self.parameters() if p.requires_grad],
                    "lr": float(base_lr),
                }
            ]
        fast_params: list[nn.Parameter] = []
        backbone_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if any(name == pref or name.startswith(pref) for pref in self._STAGE10_FAST_PREFIXES):
                fast_params.append(param)
            else:
                backbone_params.append(param)
        groups: list[dict] = [
            {
                "params": fast_params,
                "lr": float(base_lr),
                "lr_mult": 1.0,
                "group_name": "region_and_heads",
            }
        ]
        if backbone_params:
            mult = float(stem_lr_mult)
            groups.append(
                {
                    "params": backbone_params,
                    "lr": float(base_lr) * mult,
                    "lr_mult": mult,
                    "group_name": "backbone",
                }
            )
        return groups

    def update_optimizer_lrs(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        epoch_1b: int,
        *,
        stem_lr_mult: float | None = None,
    ) -> None:
        """Scale each optimizer param group by its `lr_mult` (default 1.0)."""
        del epoch_1b
        for group in optimizer.param_groups:
            if group.get("group_name") == "backbone" and stem_lr_mult is not None:
                group["lr_mult"] = float(stem_lr_mult)
            mult = float(group.get("lr_mult", 1.0))
            group["lr"] = float(base_lr) * mult

    def _resolve_strength(
        self, polish_strength: float | torch.Tensor | None, x: torch.Tensor
    ) -> torch.Tensor:
        if polish_strength is None:
            polish_strength = self.default_polish_strength
        if isinstance(polish_strength, torch.Tensor):
            s = polish_strength.to(device=x.device, dtype=torch.float32)
            while s.ndim < 4:
                s = s.unsqueeze(-1)
            return s.clamp(0.0, 1.0)
        return torch.tensor(float(polish_strength), device=x.device, dtype=torch.float32).clamp(
            0.0, 1.0
        )

    def _resolve_refine_mode(
        self, refine_mode: float | torch.Tensor | None, x: torch.Tensor
    ) -> torch.Tensor:
        b = x.shape[0]
        if refine_mode is None:
            val = float(self.default_refine_mode)
            return torch.full((b, 1), val, device=x.device, dtype=torch.float32).clamp(0.0, 1.0)
        if isinstance(refine_mode, torch.Tensor):
            m = refine_mode.to(device=x.device, dtype=torch.float32).reshape(-1)
            if m.numel() == 1 and b > 1:
                m = m.expand(b)
            elif m.numel() != b:
                raise ValueError(f"refine_mode tensor must have 1 or {b} elements, got {m.numel()}")
            return m.reshape(b, 1).clamp(0.0, 1.0)
        return torch.full((b, 1), float(refine_mode), device=x.device, dtype=torch.float32).clamp(
            0.0, 1.0
        )

    def _build_input_tensor(
        self,
        f_raw: torch.Tensor,
        source_rgb: torch.Tensor | None,
        visible_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_corrupt = (
            f_raw if source_rgb is None else source_rgb.to(device=f_raw.device, dtype=f_raw.dtype)
        )
        b, _, h, w = f_raw.shape
        if visible_mask is None:
            vis = torch.ones((b, 1, h, w), device=f_raw.device, dtype=f_raw.dtype)
        else:
            vm = visible_mask.to(device=f_raw.device)
            if vm.ndim == 3:
                vm = vm.unsqueeze(1)
            if vm.ndim != 4 or vm.shape != (b, 1, h, w):
                raise ValueError(
                    f"visible_mask must have shape {(b, h, w)} or {(b, 1, h, w)}, got {tuple(visible_mask.shape)}"
                )
            vis = (vm > 0).to(dtype=f_raw.dtype)
        inp = torch.cat((x_corrupt, f_raw, x_corrupt - f_raw, vis), dim=1)
        return inp, vis

    def _run_trunk_stage(
        self,
        feat: torch.Tensor,
        blocks: nn.ModuleList,
        curve_blocks: nn.ModuleList | None,
        curve_hooks: tuple[int, ...],
        *,
        use_ckpt: bool,
        chunk_size: int = 4,
    ) -> torch.Tensor:
        hook_map = {pos: idx for idx, pos in enumerate(curve_hooks)}
        total = len(blocks)
        for start in range(0, total, chunk_size):
            end = min(total, start + chunk_size)

            def _chunk_fn(x: torch.Tensor, s: int = start, e: int = end) -> torch.Tensor:
                out = x
                for idx in range(s, e):
                    out = blocks[idx](out)
                    b_pos = idx + 1
                    if curve_blocks is not None and b_pos in hook_map:
                        out = curve_blocks[hook_map[b_pos]](out)
                return out

            # Keep ordinary trunk chunks eager in partial mode. The high-memory curve
            # chunks, axial context and multi-scale pyramid still recompute in backward.
            recompute = use_ckpt and (
                not self.partial_checkpointing or any(start < pos <= end for pos in hook_map)
            )
            feat = (
                checkpoint(_chunk_fn, feat, use_reentrant=False) if recompute else _chunk_fn(feat)
            )
        return feat

    def _run_multiscale_pyramid(self, feat: torch.Tensor) -> torch.Tensor:
        _, _, h, w = feat.shape
        pad_h = (-h) % 4
        pad_w = (-w) % 4
        feat_pad = F.pad(feat, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else feat

        half = self.down_half(feat_pad)
        for block in self.half_blocks:
            half = block(half)

        quarter = self.down_quarter(half)
        for block in self.quarter_blocks:
            quarter = block(quarter)

        half_up = F.interpolate(half, size=feat_pad.shape[-2:], mode="nearest")
        half_up = self.up_half_proj(half_up)[:, :, :h, :w]

        quarter_up = F.interpolate(quarter, size=feat_pad.shape[-2:], mode="nearest")
        quarter_up = self.up_quarter_proj(quarter_up)[:, :, :h, :w]

        out = (
            feat
            + self.scale_half.to(feat.dtype) * half_up
            + self.scale_quarter.to(feat.dtype) * quarter_up
        )
        if (
            self.region_attn_quarter is not None
            and self.up_quarter_region_proj is not None
            and self.scale_quarter_region is not None
        ):
            quarter_ctx = self.region_attn_quarter(quarter)
            quarter_ctx_up = F.interpolate(quarter_ctx, size=feat_pad.shape[-2:], mode="nearest")
            quarter_ctx_up = self.up_quarter_region_proj(quarter_ctx_up)[:, :, :h, :w]
            out = out + self.scale_quarter_region.to(feat.dtype) * quarter_ctx_up
        if (
            self.down_eighth is not None
            and self.region_attn is not None
            and self.up_eighth_proj is not None
            and self.scale_eighth is not None
        ):
            qh, qw = quarter.shape[-2:]
            q_pad_h = qh % 2
            q_pad_w = qw % 2
            quarter_pad = (
                F.pad(quarter, (0, q_pad_w, 0, q_pad_h), mode="replicate")
                if (q_pad_h or q_pad_w)
                else quarter
            )
            eighth = self.region_attn(self.down_eighth(quarter_pad))
            eighth_up = F.interpolate(
                eighth,
                size=(quarter_pad.shape[-2] * 4, quarter_pad.shape[-1] * 4),
                mode="nearest",
            )
            eighth_up = self.up_eighth_proj(eighth_up)[:, :, :h, :w]
            out = out + self.scale_eighth.to(feat.dtype) * eighth_up
        return out

    @staticmethod
    def _build_grid_parity_features(
        batch_size: int,
        height: int,
        width: int,
        *,
        grid_origin: tuple[int, int] | list[tuple[int, int]] | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build `(B, 3, H, W)` Walsh-Hadamard 2x2 grid parity channels `(py, px, py*px)` in `{-1, +1}`."""
        ys = torch.arange(height, device=device, dtype=torch.long)
        xs = torch.arange(width, device=device, dtype=torch.long)
        if grid_origin is None:
            y_offs = torch.zeros(batch_size, 1, device=device, dtype=torch.long)
            x_offs = torch.zeros(batch_size, 1, device=device, dtype=torch.long)
        elif isinstance(grid_origin, tuple) and len(grid_origin) == 2:
            y_offs = torch.full((batch_size, 1), int(grid_origin[0]), device=device, dtype=torch.long)
            x_offs = torch.full((batch_size, 1), int(grid_origin[1]), device=device, dtype=torch.long)
        else:
            if len(grid_origin) != batch_size:
                raise ValueError(
                    f"grid_origin list length {len(grid_origin)} must match batch_size {batch_size}"
                )
            y_offs = torch.tensor(
                [[int(pt[0])] for pt in grid_origin], device=device, dtype=torch.long
            )
            x_offs = torch.tensor(
                [[int(pt[1])] for pt in grid_origin], device=device, dtype=torch.long
            )
        py = (((ys.unsqueeze(0) + y_offs) & 1).to(dtype=dtype) * 2.0 - 1.0).view(
            batch_size, 1, height, 1
        ).expand(batch_size, 1, height, width)
        px = (((xs.unsqueeze(0) + x_offs) & 1).to(dtype=dtype) * 2.0 - 1.0).view(
            batch_size, 1, 1, width
        ).expand(batch_size, 1, height, width)
        p_diag = py * px
        return torch.cat((py, px, p_diag), dim=1)

    def _extract_features(
        self,
        inp: torch.Tensor,
        mode_vec: torch.Tensor | None = None,
        grid_origin: tuple[int, int] | list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        feat = self.stem(inp)
        if self.grid_parity_inject is not None:
            parity = self._build_grid_parity_features(
                inp.shape[0],
                inp.shape[2],
                inp.shape[3],
                grid_origin=grid_origin,
                device=feat.device,
                dtype=feat.dtype,
            )
            feat = feat + self.grid_parity_inject(parity)
        feat = self._run_trunk_stage(
            feat,
            self.pre_blocks,
            self.pre_curve_blocks,
            self._pre_curve_hooks,
            use_ckpt=use_ckpt,
        )
        feat = (
            checkpoint(self.axial_ctx, feat, use_reentrant=False)
            if use_ckpt
            else self.axial_ctx(feat)
        )
        feat = (
            checkpoint(self._run_multiscale_pyramid, feat, use_reentrant=False)
            if use_ckpt
            else self._run_multiscale_pyramid(feat)
        )
        if self.region_boundary_gate is not None:
            feat = self.region_boundary_gate(feat, inp[:, 0:3], inp[:, 3:6], inp[:, 9:10])
        if self.film_mid is not None and mode_vec is not None:
            feat = self.film_mid(feat, mode_vec)

        feat = self._run_trunk_stage(
            feat,
            self.post_blocks,
            self.post_curve_blocks,
            self._post_curve_hooks,
            use_ckpt=use_ckpt,
        )
        feat = self.fuse(feat)
        if self.film_head is not None and mode_vec is not None:
            feat = self.film_head(feat, mode_vec)
        return feat

    def forward_train_aux(
        self,
        f_raw: torch.Tensor,
        source_rgb: torch.Tensor | None = None,
        visible_mask: torch.Tensor | None = None,
        *,
        polish_strength: float | torch.Tensor | None = None,
        refine_mode: float | torch.Tensor | None = None,
        palette: torch.Tensor | None = None,
        global_palette: GlobalCanvasPalette | list[GlobalCanvasPalette | None] | None = None,
        hard_gate: bool = False,
        gate_threshold: float | None = None,
        return_coarse: bool = False,
        return_exterior_bg: bool = False,
        return_dither_gate: bool = False,
        grid_origin: tuple[int, int] | list[tuple[int, int]] | None = None,
    ) -> tuple:
        """Return `(composed_rgb, edit_logits, proposed_rgb[, coarse_rgb][, exterior_bg_logits][, dither_logits])`."""
        inp, vis = self._build_input_tensor(f_raw, source_rgb, visible_mask)
        mode_vec = (
            self._resolve_refine_mode(refine_mode, f_raw) if self.uses_film_conditioning else None
        )
        feat = self._extract_features(inp, mode_vec=mode_vec, grid_origin=grid_origin)
        exterior_bg_logits: torch.Tensor | None = None
        if self.exterior_bg_head is not None and self.exterior_bg_inject is not None:
            exterior_bg_logits = self.exterior_bg_head(feat).float()
            bg_in = torch.cat(
                (
                    torch.sigmoid(exterior_bg_logits),
                    exterior_bg_logits.clamp(-6.0, 6.0) / 6.0,
                ),
                dim=1,
            ).to(feat.dtype)
            feat = feat + self.exterior_bg_inject(bg_in)

        if palette is None:
            cand_palette = extract_stage82_candidate_palette(
                f_raw, palette_size=self.palette_size, global_palette=global_palette
            )
        else:
            cand_palette = palette.to(device=f_raw.device, dtype=torch.float32).clamp(0.0, 1.0)
            if cand_palette.ndim == 2:
                cand_palette = cand_palette.unsqueeze(0).expand(f_raw.shape[0], -1, -1)

        raw_coarse = f_raw.float() + 1.25 * torch.tanh(self.coarse_proj(feat).float())
        coarse_clamped = raw_coarse.clamp(0.0, 1.0)
        if self.training:
            coarse_ste = coarse_clamped + 0.05 * (
                (raw_coarse - coarse_clamped) - (raw_coarse - coarse_clamped).detach()
            )
        else:
            coarse_ste = coarse_clamped

        edit_logits = self.decision_head(feat).float()
        dither_logits = (
            self.dither_gate_head(feat).float()
            if return_dither_gate and self.dither_gate_head is not None
            else None
        )
        proposed_rgb = self.pointer_head(feat, coarse_clamped.to(feat.dtype), cand_palette)

        s = self._resolve_strength(polish_strength, f_raw)
        edit_prob = torch.sigmoid(edit_logits)
        if hard_gate:
            thresh = (
                self.default_gate_threshold if gate_threshold is None else float(gate_threshold)
            )
            gate = (edit_prob >= thresh).float() * (vis.float() > 0.5).float()
        else:
            gate = edit_prob * vis.float()

        out = f_raw.float() + (s * gate) * (proposed_rgb.float() - f_raw.float())
        if not self.training:
            out = out.clamp(0.0, 1.0)
        outputs: list[torch.Tensor | None] = [out.to(f_raw.dtype), edit_logits, proposed_rgb]
        if return_coarse:
            outputs.append(coarse_ste)
        if return_exterior_bg:
            outputs.append(exterior_bg_logits)
        if return_dither_gate:
            outputs.append(dither_logits)
        return tuple(outputs)

    def forward(
        self,
        f_raw: torch.Tensor,
        source_rgb: torch.Tensor | None = None,
        visible_mask: torch.Tensor | None = None,
        polish_strength: float | torch.Tensor | None = None,
        palette: torch.Tensor | None = None,
        global_palette: GlobalCanvasPalette | list[GlobalCanvasPalette | None] | None = None,
        *,
        refine_mode: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        out, _, _ = self.forward_train_aux(
            f_raw,
            source_rgb=source_rgb,
            visible_mask=visible_mask,
            polish_strength=polish_strength,
            refine_mode=refine_mode,
            palette=palette,
            global_palette=global_palette,
            hard_gate=not self.training,
        )
        return out

    @staticmethod
    def _compose_infer_active_mask(
        edit_prob_canvas: np.ndarray,
        vis_bool: np.ndarray,
        thresh: float,
        high_thresh: float | None,
        max_comp: int | None,
        dither_prob_canvas: np.ndarray | None,
        ext_bg_prob_canvas: np.ndarray | None,
        dither_thresh: float | None,
        dither_high_thresh: float | None,
        dither_max_comp: int | None,
    ) -> np.ndarray:
        active_full = hysteresis_gate_mask(
            edit_prob_canvas, vis_bool, thresh, high_thresh, max_component_pixels=max_comp
        )
        if dither_prob_canvas is not None and dither_thresh is not None:
            interior_vis = (
                vis_bool & (ext_bg_prob_canvas < 0.5) if ext_bg_prob_canvas is not None else vis_bool
            )
            dither_active = hysteresis_gate_mask(
                dither_prob_canvas,
                interior_vis,
                dither_thresh,
                dither_high_thresh,
                max_component_pixels=dither_max_comp,
            )
            active_full = active_full | dither_active
        return active_full

    @staticmethod
    def _scatter_tile_batch(
        batch: list[tuple[int, int]],
        target: int,
        height: int,
        width: int,
        prob_center: np.ndarray,
        blended_u8: np.ndarray,
        dither_center: np.ndarray | None,
        ext_bg_center: np.ndarray | None,
        edit_prob_canvas: np.ndarray,
        proposed_canvas: np.ndarray,
        dither_prob_canvas: np.ndarray | None,
        ext_bg_prob_canvas: np.ndarray | None,
    ) -> None:
        for idx, (y, x) in enumerate(batch):
            h_cur = min(target, height - y)
            w_cur = min(target, width - x)
            edit_prob_canvas[y : y + h_cur, x : x + w_cur] = prob_center[idx, :h_cur, :w_cur]
            proposed_canvas[y : y + h_cur, x : x + w_cur] = blended_u8[idx, :h_cur, :w_cur]
            if dither_prob_canvas is not None and dither_center is not None:
                dither_prob_canvas[y : y + h_cur, x : x + w_cur] = dither_center[idx, :h_cur, :w_cur]
            if ext_bg_prob_canvas is not None and ext_bg_center is not None:
                ext_bg_prob_canvas[y : y + h_cur, x : x + w_cur] = ext_bg_center[idx, :h_cur, :w_cur]

    @torch.inference_mode()
    def infer_full_canvas_aux(
        self,
        image: np.ndarray,
        *,
        source_rgb: np.ndarray | None = None,
        visible_mask: np.ndarray | None = None,
        window: int = 128,
        target: int = 64,
        device: str | torch.device = "cpu",
        batch_size: int = 8,
        polish_strength: float | None = None,
        refine_mode: float | None = None,
        gate_threshold: float | None = None,
        gate_high_threshold: float | None = None,
        gate_max_component_pixels: int | None = None,
        gate_bridge_guard_delta: float | None = None,
        dither_gate_threshold: float | None = None,
        dither_gate_high_threshold: float | None = None,
        dither_gate_max_component_pixels: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Full-canvas tiled Pass-2 inference returning `(out_canvas_u8, edit_prob_f32, proposed_u8)`."""
        if batch_size < 1 or not 0 < target <= window:
            raise ValueError("Expected a positive batch size and 0 < target <= window")
        f_raw_u8 = np.ascontiguousarray(image, dtype=np.uint8)
        height, width = f_raw_u8.shape[:2]
        src_u8 = (
            f_raw_u8 if source_rgb is None else np.ascontiguousarray(source_rgb, dtype=np.uint8)
        )
        if src_u8.shape != f_raw_u8.shape:
            raise ValueError(
                f"source_rgb shape {src_u8.shape} does not match image shape {f_raw_u8.shape}"
            )
        if visible_mask is None:
            vis_u8 = np.ones((height, width), dtype=np.uint8)
        else:
            vis_u8 = np.ascontiguousarray(visible_mask > 0, dtype=np.uint8)
            if vis_u8.shape != (height, width):
                raise ValueError(
                    f"visible_mask shape {vis_u8.shape} does not match {(height, width)}"
                )

        device = torch.device(device)
        strength = (
            self.default_polish_strength if polish_strength is None else float(polish_strength)
        )
        mode_val = self.default_refine_mode if refine_mode is None else float(refine_mode)
        thresh = self.default_gate_threshold if gate_threshold is None else float(gate_threshold)
        high_thresh = (
            self.default_gate_high_threshold
            if gate_high_threshold is None
            else float(gate_high_threshold)
        )
        max_comp = (
            self.default_gate_max_component_pixels
            if gate_max_component_pixels is None
            else int(gate_max_component_pixels)
        )
        bridge_guard = (
            self.default_gate_bridge_guard_delta
            if gate_bridge_guard_delta is None
            else float(gate_bridge_guard_delta)
        )
        dither_thresh = (
            self.default_dither_gate_threshold
            if dither_gate_threshold is None
            else float(dither_gate_threshold)
        )
        dither_high_thresh = (
            self.default_dither_gate_high_threshold
            if dither_gate_high_threshold is None
            else float(dither_gate_high_threshold)
        )
        dither_max_comp = (
            self.default_dither_gate_max_component_pixels
            if dither_gate_max_component_pixels is None
            else int(dither_gate_max_component_pixels)
        )
        use_dither_gate = self.dither_gate_head is not None and dither_thresh is not None
        use_ext_bg_for_dither = use_dither_gate and self.exterior_bg_head is not None
        global_pal = extract_global_canvas_palette(f_raw_u8)

        before = (window - target) // 2
        after = window - target - before
        pad_bottom = after + (-height) % target
        pad_right = after + (-width) % target

        f_pad = np.pad(
            f_raw_u8, ((before, pad_bottom), (before, pad_right), (0, 0)), mode="reflect"
        )
        s_pad = np.pad(src_u8, ((before, pad_bottom), (before, pad_right), (0, 0)), mode="reflect")
        v_pad = np.pad(vis_u8, ((before, pad_bottom), (before, pad_right)), mode="reflect")

        f_tensor = torch.from_numpy(f_pad).permute(2, 0, 1).contiguous().float().div_(255.0)
        s_tensor = torch.from_numpy(s_pad).permute(2, 0, 1).contiguous().float().div_(255.0)
        v_tensor = torch.from_numpy(v_pad).unsqueeze(0).contiguous().float()

        coords = [(y, x) for y in range(0, height, target) for x in range(0, width, target)]
        # Start from an exact copy of F_raw_u8 so every rejected pixel stays bit-for-bit identical.
        out_canvas = f_raw_u8.copy()
        edit_prob_canvas = np.zeros((height, width), dtype=np.float32)
        dither_prob_canvas = (
            np.zeros((height, width), dtype=np.float32) if use_dither_gate else None
        )
        ext_bg_prob_canvas = (
            np.zeros((height, width), dtype=np.float32) if use_ext_bg_for_dither else None
        )
        proposed_canvas = f_raw_u8.copy()

        for start in range(0, len(coords), batch_size):
            batch = coords[start : start + batch_size]
            f_tiles = torch.stack(
                [f_tensor[:, y : y + window, x : x + window] for y, x in batch]
            ).to(device)
            s_tiles = torch.stack(
                [s_tensor[:, y : y + window, x : x + window] for y, x in batch]
            ).to(device)
            v_tiles = torch.stack(
                [v_tensor[:, y : y + window, x : x + window] for y, x in batch]
            ).to(device)
            tile_origins = [(y - before, x - before) for y, x in batch]

            aux_out = self.forward_train_aux(
                f_tiles,
                source_rgb=s_tiles,
                visible_mask=v_tiles,
                polish_strength=strength,
                refine_mode=mode_val,
                global_palette=global_pal,
                hard_gate=False,
                return_exterior_bg=use_ext_bg_for_dither,
                return_dither_gate=use_dither_gate,
                grid_origin=tile_origins,
            )
            edit_logits = aux_out[1]
            proposed_rgb = aux_out[2]
            ext_bg_logits = aux_out[3] if use_ext_bg_for_dither else None
            dither_logits = aux_out[-1] if use_dither_gate else None

            edit_prob = torch.sigmoid(edit_logits)
            blended = (
                f_tiles.float() + strength * (proposed_rgb.float() - f_tiles.float())
            ).clamp_(0.0, 1.0)

            prob_center = (
                edit_prob[:, 0, before : before + target, before : before + target].cpu().numpy()
            )
            dither_center = (
                torch.sigmoid(dither_logits)[:, 0, before : before + target, before : before + target]
                .cpu()
                .numpy()
                if dither_logits is not None
                else None
            )
            ext_bg_center = (
                torch.sigmoid(ext_bg_logits)[:, 0, before : before + target, before : before + target]
                .cpu()
                .numpy()
                if ext_bg_logits is not None
                else None
            )
            blended_u8 = (
                (
                    blended[:, :, before : before + target, before : before + target]
                    .cpu()
                    .permute(0, 2, 3, 1)
                    .numpy()
                    * 255.0
                )
                .round()
                .astype(np.uint8)
            )
            self._scatter_tile_batch(
                batch,
                target,
                height,
                width,
                prob_center,
                blended_u8,
                dither_center,
                ext_bg_center,
                edit_prob_canvas,
                proposed_canvas,
                dither_prob_canvas,
                ext_bg_prob_canvas,
            )

        active_full = self._compose_infer_active_mask(
            edit_prob_canvas,
            vis_u8 > 0,
            thresh,
            high_thresh,
            max_comp,
            dither_prob_canvas,
            ext_bg_prob_canvas,
            dither_thresh,
            dither_high_thresh,
            dither_max_comp,
        )
        if (
            bridge_guard is not None
            and bridge_guard > 0.0
            and source_rgb is not None
            and np.any(active_full)
        ):
            active_full = filter_unbacked_bridges(
                active_full,
                f_raw_u8,
                proposed_canvas,
                src_u8,
                vis_u8 > 0,
                min_evidence_delta=bridge_guard,
            )
        if np.any(active_full):
            out_canvas[active_full] = proposed_canvas[active_full]

        return out_canvas, edit_prob_canvas, proposed_canvas

    @torch.inference_mode()
    def infer_full_canvas(
        self,
        image: np.ndarray,
        *,
        source_rgb: np.ndarray | None = None,
        visible_mask: np.ndarray | None = None,
        window: int = 128,
        target: int = 64,
        device: str | torch.device = "cpu",
        batch_size: int = 8,
        polish_strength: float | None = None,
        refine_mode: float | None = None,
        gate_threshold: float | None = None,
        gate_high_threshold: float | None = None,
        gate_max_component_pixels: int | None = None,
        gate_bridge_guard_delta: float | None = None,
        dither_gate_threshold: float | None = None,
        dither_gate_high_threshold: float | None = None,
        dither_gate_max_component_pixels: int | None = None,
    ) -> np.ndarray:
        """Full-canvas tiled Pass-2 inference with exact bitwise pass-through on rejected pixels."""
        out_canvas, _, _ = self.infer_full_canvas_aux(
            image,
            source_rgb=source_rgb,
            visible_mask=visible_mask,
            window=window,
            target=target,
            device=device,
            batch_size=batch_size,
            polish_strength=polish_strength,
            refine_mode=refine_mode,
            gate_threshold=gate_threshold,
            gate_high_threshold=gate_high_threshold,
            gate_max_component_pixels=gate_max_component_pixels,
            gate_bridge_guard_delta=gate_bridge_guard_delta,
            dither_gate_threshold=dither_gate_threshold,
            dither_gate_high_threshold=dither_gate_high_threshold,
            dither_gate_max_component_pixels=dither_gate_max_component_pixels,
        )
        return out_canvas


def _project_to_palette_batch(
    rgb: torch.Tensor,
    target: torch.Tensor,
    target_palette: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project `rgb` to nearest color in `target_palette` (training/loss-only, never model input).

    When `target_palette` is omitted, extracts the exact unique RGB palette of each `target`
    sample in the batch. Returns `(projected_rgb, nearest_wrong_dist)` where
    `nearest_wrong_dist` is the squared RGB distance from `rgb` to the closest palette color
    different from `target`.
    """
    b, _, h, w = rgb.shape
    if target_palette is None:
        palettes = []
        for sample in target.float():
            t = (sample.clamp(0, 1) * 255).round().int()
            keys = torch.unique(((t[0] << 16) | (t[1] << 8) | t[2]).flatten())
            palettes.append(
                torch.stack((keys >> 16, (keys >> 8) & 255, keys & 255), -1).float() / 255
            )
        target_palette = nn.utils.rnn.pad_sequence(palettes, batch_first=True, padding_value=-1)
    pal = target_palette.to(device=rgb.device, dtype=torch.float32)
    if pal.ndim == 2:
        pal = pal.unsqueeze(0).expand(b, -1, -1)
    if pal.ndim != 3 or pal.shape[0] != b or pal.shape[1] == 0 or pal.shape[2] != 3:
        raise ValueError("Expected a nonempty RGB palette per sample")
    valid = (pal >= 0).all(-1).unsqueeze(1)
    pal8 = (pal.clamp(0, 1) * 255).round().int()
    pixels = rgb.float().flatten(2).transpose(1, 2)
    pix8 = (pixels.clamp(0, 1) * 255).round().int()
    targ8 = (target.float().clamp(0, 1) * 255).round().int().flatten(2).transpose(1, 2)
    proj = torch.empty_like(pixels)
    wrong = torch.empty((b, h * w), device=rgb.device, dtype=torch.float32)
    chunk = max(1, 1_048_576 // (b * pal.shape[1]))
    for start in range(0, h * w, chunk):
        sl = slice(start, start + chunk)
        delta = pix8[:, sl, None, :] - pal8[:, None, :, :]
        d2 = (delta * delta).sum(-1, dtype=torch.int32)
        nearest = d2.masked_fill(~valid, 195076).argmin(-1)
        proj[:, sl] = pal8.gather(1, nearest[..., None].expand(-1, -1, 3)).float() / 255
        diff = pixels[:, sl, None, :] - pal[:, None, :, :]
        equal = (targ8[:, sl, None, :] == pal8[:, None, :, :]).all(-1)
        mw = (diff * diff).sum(-1).masked_fill(equal | ~valid, float("inf")).amin(-1)
        wrong[:, sl] = torch.where(torch.isfinite(mw), mw, torch.ones_like(mw))
    return proj.transpose(1, 2).reshape(b, 3, h, w), wrong.view(b, 1, h, w)


def _isolated_single_pixel_mask_torch(
    target_q: torch.Tensor, vis: torch.Tensor, eps: float = 0.5 / 255.0
) -> torch.Tensor:
    """Return float (B, 1, H, W) mask of visible pixels differing from all visible 8-neighbors."""
    b, _, h, w = target_q.shape
    if h == 0 or w == 0:
        return torch.zeros((b, 1, h, w), device=target_q.device, dtype=torch.float32)
    vis_b = vis > 0.5
    padded_col = F.pad(target_q, (1, 1, 1, 1), mode="constant", value=-2.0)
    padded_vis = F.pad(vis_b, (1, 1, 1, 1), mode="constant", value=False)
    has_vis_neighbor = torch.zeros_like(vis_b)
    matches_any = torch.zeros_like(vis_b)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            n_vis = padded_vis[:, :, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            n_col = padded_col[:, :, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            same_col = (n_col - target_q).abs().amax(dim=1, keepdim=True) <= eps
            has_vis_neighbor = has_vis_neighbor | n_vis
            matches_any = matches_any | (n_vis & same_col)
    return (vis_b & has_vis_neighbor & (~matches_any)).float()


class SelectiveRefinerLoss(nn.Module):
    """Stage 9 selective refiner loss supervising decision-space errors of F_raw.

    - `selective_refiner_v1`..`v4`: Stage 9A / 9A-v2 / 9C / 9D objectives (100% bit-exact).
    - `selective_refiner_v5` (`SelectiveRefinerLoss.v5()`): Stage 9E Ultra objective adding
      dedicated separately-normalized `arc_gap_mask` proposal & focal gate supervision,
      helpful-proposal logit seed margin (`logits -> 5.0`, `p >= 0.993` for `h0.99` hysteresis),
      active repair/trimming of `8.7 F` inherited curve/chord/tip defects, and a non-saturating
      logit-space false-gate margin barrier (`relu(logits + 2.0)^2`) eliminating high-confidence
      false edits on clean Art.
    """

    def __init__(
        self,
        *,
        residual_error_eps: float = 0.5 / 255.0,
        use_palette_projection: bool = True,
        false_edit_weight: float = 5.0,
        miss_edit_weight: float = 2.0,
        gate_loss_weight: float = 1.0,
        proposal_loss_weight: float = 1.0,
        composed_loss_weight: float = 1.0,
        false_edit_rgb_weight: float = 4.0,
        harmful_flip_weight: float = 4.0,
        oklab_weight: float = 0.5,
        gap_proposal_weight: float = 0.0,
        coarse_proposal_weight: float = 0.0,
        right_proposal_weight: float = 0.1,
        gap_gate_weight: float = 0.0,
        opening_protect_weight: float = 0.0,
        false_gate_margin: float = 0.18,
        false_gate_margin_weight: float = 0.0,
        gap_focal_boost: float = 0.0,
        auth1px_proposal_weight: float = 0.0,
        auth1px_gate_weight: float = 0.0,
        chord_protect_weight: float = 0.0,
        tip_protect_weight: float = 0.0,
        arc_proposal_weight: float = 0.0,
        arc_gate_weight: float = 0.0,
        arc_focal_boost: float = 0.0,
        helpful_seed_logit_target: float = 5.0,
        helpful_seed_logit_weight: float = 0.0,
        logit_false_margin: float = -2.0,
        logit_false_margin_weight: float = 0.0,
        f_defect_proposal_weight: float = 0.0,
        f_defect_gate_weight: float = 0.0,
        bleed_proposal_weight: float = 0.0,
        bleed_gate_weight: float = 0.0,
        bleed_focal_boost: float = 0.0,
        split_proposal_weight: float = 0.0,
        split_gate_weight: float = 0.0,
        split_focal_boost: float = 0.0,
        exterior_bg_aux_weight: float = 0.0,
        isthmus_protect_weight: float = 0.0,
        dither_proposal_weight: float = 0.0,
        dither_gate_weight: float = 0.0,
        dither_focal_boost: float = 0.0,
        dither_checker_weight: float = 0.0,
    ):
        super().__init__()
        self.residual_error_eps = float(residual_error_eps)
        self.use_palette_projection = bool(use_palette_projection)
        self.false_edit_weight = float(false_edit_weight)
        self.miss_edit_weight = float(miss_edit_weight)
        self.gate_loss_weight = float(gate_loss_weight)
        self.proposal_loss_weight = float(proposal_loss_weight)
        self.composed_loss_weight = float(composed_loss_weight)
        self.false_edit_rgb_weight = float(false_edit_rgb_weight)
        self.harmful_flip_weight = float(harmful_flip_weight)
        self.oklab_weight = float(oklab_weight)
        self.gap_proposal_weight = float(gap_proposal_weight)
        self.coarse_proposal_weight = float(coarse_proposal_weight)
        self.right_proposal_weight = float(right_proposal_weight)
        self.gap_gate_weight = float(gap_gate_weight)
        self.opening_protect_weight = float(opening_protect_weight)
        self.false_gate_margin = float(false_gate_margin)
        self.false_gate_margin_weight = float(false_gate_margin_weight)
        self.gap_focal_boost = float(gap_focal_boost)
        self.auth1px_proposal_weight = float(auth1px_proposal_weight)
        self.auth1px_gate_weight = float(auth1px_gate_weight)
        self.chord_protect_weight = float(chord_protect_weight)
        self.tip_protect_weight = float(tip_protect_weight)
        self.arc_proposal_weight = float(arc_proposal_weight)
        self.arc_gate_weight = float(arc_gate_weight)
        self.arc_focal_boost = float(arc_focal_boost)
        self.helpful_seed_logit_target = float(helpful_seed_logit_target)
        self.helpful_seed_logit_weight = float(helpful_seed_logit_weight)
        self.logit_false_margin = float(logit_false_margin)
        self.logit_false_margin_weight = float(logit_false_margin_weight)
        self.f_defect_proposal_weight = float(f_defect_proposal_weight)
        self.f_defect_gate_weight = float(f_defect_gate_weight)
        self.bleed_proposal_weight = float(bleed_proposal_weight)
        self.bleed_gate_weight = float(bleed_gate_weight)
        self.bleed_focal_boost = float(bleed_focal_boost)
        self.split_proposal_weight = float(split_proposal_weight)
        self.split_gate_weight = float(split_gate_weight)
        self.split_focal_boost = float(split_focal_boost)
        self.exterior_bg_aux_weight = float(exterior_bg_aux_weight)
        self.isthmus_protect_weight = float(isthmus_protect_weight)
        self.dither_proposal_weight = float(dither_proposal_weight)
        self.dither_gate_weight = float(dither_gate_weight)
        self.dither_focal_boost = float(dither_focal_boost)
        self.dither_checker_weight = float(dither_checker_weight)

    @classmethod
    def v2(cls) -> SelectiveRefinerLoss:
        """Construct calibrated Stage 9A-v2 loss resolving Branch-B gap proposal & gate collapse."""
        return cls(
            false_edit_weight=4.0,
            miss_edit_weight=2.0,
            gap_proposal_weight=1.5,
            coarse_proposal_weight=0.75,
            right_proposal_weight=0.35,
            gap_gate_weight=1.15,
            opening_protect_weight=1.15,
            false_gate_margin=0.18,
            false_gate_margin_weight=40.0,
        )

    @classmethod
    def v3(cls) -> SelectiveRefinerLoss:
        """Construct Stage 9C heavy surgical Pass-2 loss with hysteresis-aware focal gap spine,
        stricter clean false-gate margin guard, and authorial 1px recovery weighting."""
        return cls(
            false_edit_weight=5.0,
            miss_edit_weight=2.5,
            gap_proposal_weight=1.75,
            coarse_proposal_weight=0.85,
            right_proposal_weight=0.35,
            gap_gate_weight=1.25,
            gap_focal_boost=3.0,
            opening_protect_weight=1.35,
            false_gate_margin=0.12,
            false_gate_margin_weight=50.0,
            auth1px_proposal_weight=1.25,
            auth1px_gate_weight=1.0,
        )

    @classmethod
    def v4(cls) -> SelectiveRefinerLoss:
        """Construct Stage 9D loss adding explicit arc-chord and free-line-tip gate protection."""
        return cls(
            false_edit_weight=5.0,
            miss_edit_weight=2.5,
            gap_proposal_weight=1.75,
            coarse_proposal_weight=0.85,
            right_proposal_weight=0.35,
            gap_gate_weight=1.25,
            gap_focal_boost=3.0,
            opening_protect_weight=1.35,
            false_gate_margin=0.12,
            false_gate_margin_weight=50.0,
            auth1px_proposal_weight=1.25,
            auth1px_gate_weight=1.0,
            chord_protect_weight=1.75,
            tip_protect_weight=1.35,
        )

    @classmethod
    def v5(cls) -> SelectiveRefinerLoss:
        """Construct Stage 9E Ultra loss with dedicated arc supervision & non-saturating logit barrier."""
        return cls(
            false_edit_weight=6.0,
            miss_edit_weight=2.25,
            false_edit_rgb_weight=5.0,
            harmful_flip_weight=5.0,
            gap_proposal_weight=1.75,
            coarse_proposal_weight=0.90,
            right_proposal_weight=0.40,
            gap_gate_weight=1.30,
            gap_focal_boost=3.0,
            opening_protect_weight=1.60,
            false_gate_margin=0.10,
            false_gate_margin_weight=55.0,
            auth1px_proposal_weight=1.25,
            auth1px_gate_weight=1.0,
            chord_protect_weight=2.0,
            tip_protect_weight=1.75,
            arc_proposal_weight=2.35,
            arc_gate_weight=1.95,
            arc_focal_boost=4.0,
            helpful_seed_logit_target=5.0,
            helpful_seed_logit_weight=0.18,
            logit_false_margin=-2.0,
            logit_false_margin_weight=0.35,
            f_defect_proposal_weight=1.35,
            f_defect_gate_weight=1.15,
        )

    @classmethod
    def v6(cls) -> SelectiveRefinerLoss:
        """Construct Stage 11 loss adding pocket-bleed & false-bridge split supervision + seed boost."""
        return cls(
            false_edit_weight=6.0,
            miss_edit_weight=2.25,
            false_edit_rgb_weight=5.0,
            harmful_flip_weight=5.0,
            gap_proposal_weight=1.75,
            coarse_proposal_weight=0.90,
            right_proposal_weight=0.40,
            gap_gate_weight=1.30,
            gap_focal_boost=3.0,
            opening_protect_weight=1.60,
            false_gate_margin=0.10,
            false_gate_margin_weight=55.0,
            auth1px_proposal_weight=1.25,
            auth1px_gate_weight=1.0,
            chord_protect_weight=2.0,
            tip_protect_weight=1.75,
            arc_proposal_weight=2.35,
            arc_gate_weight=1.95,
            arc_focal_boost=4.0,
            helpful_seed_logit_target=5.0,
            helpful_seed_logit_weight=0.18,
            logit_false_margin=-2.0,
            logit_false_margin_weight=0.35,
            f_defect_proposal_weight=1.35,
            f_defect_gate_weight=1.15,
            bleed_proposal_weight=2.10,
            bleed_gate_weight=1.80,
            bleed_focal_boost=3.5,
            split_proposal_weight=2.25,
            split_gate_weight=1.95,
            split_focal_boost=3.5,
            exterior_bg_aux_weight=0.35,
        )

    @classmethod
    def v7(cls) -> SelectiveRefinerLoss:
        """Construct Stage 12 loss adding thin-silhouette isthmus protection & bold 2x2 dither supervision."""
        return cls(
            false_edit_weight=6.0,
            miss_edit_weight=2.25,
            false_edit_rgb_weight=5.0,
            harmful_flip_weight=5.0,
            gap_proposal_weight=1.75,
            coarse_proposal_weight=0.90,
            right_proposal_weight=0.40,
            gap_gate_weight=1.30,
            gap_focal_boost=3.0,
            opening_protect_weight=1.60,
            false_gate_margin=0.10,
            false_gate_margin_weight=55.0,
            auth1px_proposal_weight=1.25,
            auth1px_gate_weight=1.0,
            chord_protect_weight=2.0,
            tip_protect_weight=1.75,
            arc_proposal_weight=2.35,
            arc_gate_weight=1.95,
            arc_focal_boost=4.0,
            helpful_seed_logit_target=5.0,
            helpful_seed_logit_weight=0.18,
            logit_false_margin=-2.0,
            logit_false_margin_weight=0.35,
            f_defect_proposal_weight=1.35,
            f_defect_gate_weight=1.15,
            bleed_proposal_weight=2.10,
            bleed_gate_weight=1.80,
            bleed_focal_boost=3.5,
            split_proposal_weight=2.25,
            split_gate_weight=1.65,
            split_focal_boost=3.5,
            exterior_bg_aux_weight=0.35,
            isthmus_protect_weight=2.40,
            dither_proposal_weight=1.85,
            dither_gate_weight=1.60,
            dither_focal_boost=3.0,
            dither_checker_weight=0.80,
        )

    @staticmethod
    def _checkerboard_2x2_loss(
        proposed_rgb: torch.Tensor,
        target: torch.Tensor,
        dither_mask: torch.Tensor,
    ) -> torch.Tensor:
        """2x2 checkerboard contrast L1 loss rewarding sharp Bayer alternation over muddy ramps."""
        if proposed_rgb.shape[-2] < 2 or proposed_rgb.shape[-1] < 2:
            return torch.zeros((), device=proposed_rgb.device, dtype=torch.float32)
        p = proposed_rgb.float()
        t = target.float()
        p_chk = 0.25 * (p[:, :, :-1, :-1] - p[:, :, :-1, 1:] - p[:, :, 1:, :-1] + p[:, :, 1:, 1:])
        t_chk = 0.25 * (t[:, :, :-1, :-1] - t[:, :, :-1, 1:] - t[:, :, 1:, :-1] + t[:, :, 1:, 1:])
        block_mask = (
            (dither_mask[:, :, :-1, :-1]
             + dither_mask[:, :, :-1, 1:]
             + dither_mask[:, :, 1:, :-1]
             + dither_mask[:, :, 1:, 1:]) > 0.5
        ).float()
        denom = block_mask.sum()
        if denom.item() <= 0.0:
            return torch.zeros((), device=proposed_rgb.device, dtype=torch.float32)
        diff = (p_chk - t_chk).abs().mean(dim=1, keepdim=True)
        return (diff * block_mask).sum() / denom.clamp_min(1.0)

    def _compute_dither_head_loss(
        self,
        dither_logits: torch.Tensor,
        dither_err: torch.Tensor,
        is_f_right: torch.Tensor,
        isthmus_right: torch.Tensor | None,
    ) -> torch.Tensor:
        logits_f = dither_logits.float()
        bce_map = F.binary_cross_entropy_with_logits(logits_f, dither_err, reduction="none")
        non_dither_right = is_f_right * (1.0 - dither_err)
        weights = self.false_edit_weight * non_dither_right + self.miss_edit_weight * dither_err
        base = (bce_map * weights).sum() / weights.sum().clamp_min(1.0)
        p_detach = torch.sigmoid(logits_f).detach()
        if dither_err.sum().item() > 0.0:
            pos = self._focal_masked_bce(
                bce_map, p_detach, dither_err, self.dither_focal_boost, 1.25
            )
            base = base + pos
        probs_f = torch.sigmoid(logits_f)
        if non_dither_right.sum().item() > 0.0 and self.false_gate_margin_weight > 0.0:
            excess = (F.relu(probs_f - self.false_gate_margin) ** 2) * non_dither_right
            base = base + 0.5 * self.false_gate_margin_weight * (
                excess.sum() / non_dither_right.sum().clamp_min(1.0)
            )
        if (
            self.isthmus_protect_weight > 0.0
            and isthmus_right is not None
            and isthmus_right.sum().item() > 0.0
        ):
            base = base + 0.5 * self.isthmus_protect_weight * self._masked_protect_term(
                bce_map, probs_f, None, isthmus_right
            )
        return base

    def _rgb_oklab_error_map(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1 = (pred.float() - target.float()).abs().mean(dim=1, keepdim=True)
        if self.oklab_weight <= 0.0:
            return l1
        pred_lab = rgb_to_oklab(pred.float().clamp(0.0, 1.0))
        targ_lab = rgb_to_oklab(target.float().clamp(0.0, 1.0))
        lab_l1 = (pred_lab - targ_lab).abs().mean(dim=1, keepdim=True)
        return l1 + self.oklab_weight * lab_l1

    @staticmethod
    def _validate_spatial_mask(
        mask: torch.Tensor | None,
        shape: tuple[int, int, int, int],
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        b, _, h, w = shape
        if mask is None:
            return torch.zeros((b, 1, h, w), device=device, dtype=torch.float32)
        m = mask.to(device=device)
        if m.ndim == 3:
            m = m.unsqueeze(1)
        if m.ndim != 4 or m.shape != (b, 1, h, w):
            raise ValueError(
                f"{name} must have shape {(b, h, w)} or {(b, 1, h, w)}, got {tuple(mask.shape)}"
            )
        return (m > 0.5).float()

    @staticmethod
    def _resolve_sample_weights(
        refine_mode: torch.Tensor | float | None,
        is_clean_source: torch.Tensor | float | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return `(B, 1, 1, 1)` multiplier strengthening false-gate logit guard on clean/surgical inputs."""
        mult = torch.ones((batch_size, 1, 1, 1), device=device, dtype=torch.float32)
        if refine_mode is not None:
            if isinstance(refine_mode, torch.Tensor):
                rm = refine_mode.to(device=device, dtype=torch.float32).reshape(-1)
                if rm.numel() == 1:
                    rm = rm.expand(batch_size)
            else:
                rm = torch.full(
                    (batch_size,), float(refine_mode), device=device, dtype=torch.float32
                )
            surgical = (rm < 0.5).float().view(batch_size, 1, 1, 1)
            mult = mult + 0.50 * surgical
        if is_clean_source is not None:
            if isinstance(is_clean_source, torch.Tensor):
                cs = is_clean_source.to(device=device, dtype=torch.float32).reshape(-1)
                if cs.numel() == 1:
                    cs = cs.expand(batch_size)
            else:
                cs = torch.full(
                    (batch_size,), float(is_clean_source), device=device, dtype=torch.float32
                )
            clean_flag = (cs > 0.5).float().view(batch_size, 1, 1, 1)
            mult = mult + 0.75 * clean_flag
        return mult

    @staticmethod
    def _focal_masked_bce(
        bce_map: torch.Tensor,
        p_detach: torch.Tensor,
        mask: torch.Tensor,
        boost: float,
        gamma: float,
    ) -> torch.Tensor:
        denom = mask.sum().clamp_min(1.0)
        if boost > 0.0:
            w = 1.0 + boost * (1.0 - p_detach).clamp(0.0, 1.0).pow(gamma)
            return (bce_map * w * mask).sum() / denom
        return (bce_map * mask).sum() / denom

    def _compute_helpful_seed_hinge(
        self,
        logits_f: torch.Tensor,
        gap_err: torch.Tensor,
        arc_err: torch.Tensor | None,
        f_defect_err: torch.Tensor | None,
        bleed_err: torch.Tensor | None,
        split_err: torch.Tensor | None,
        prop_helpful: torch.Tensor | None,
    ) -> torch.Tensor:
        zero = torch.zeros((), device=logits_f.device, dtype=torch.float32)
        if self.helpful_seed_logit_weight <= 0.0 or prop_helpful is None:
            return zero
        seed_mask = gap_err * prop_helpful
        for err_m, weight, active in (
            (arc_err, 1.5, True),
            (f_defect_err, 0.75, self.f_defect_gate_weight > 0.0),
            (bleed_err, 1.35, self.bleed_gate_weight > 0.0),
            (split_err, 1.50, self.split_gate_weight > 0.0),
        ):
            if active and err_m is not None:
                seed_mask = (seed_mask + weight * (err_m * prop_helpful)).clamp_max(2.5)
        if seed_mask.sum().item() <= 0.0:
            return zero
        seed_hinge = F.relu(self.helpful_seed_logit_target - logits_f) ** 2
        return self.helpful_seed_logit_weight * (
            (seed_hinge * seed_mask).sum() / seed_mask.sum().clamp_min(1.0)
        )

    def _compute_positive_gate_terms(
        self,
        logits_f: torch.Tensor,
        bce_map: torch.Tensor,
        gap_err: torch.Tensor,
        auth1px_err: torch.Tensor | None,
        arc_err: torch.Tensor | None,
        f_defect_err: torch.Tensor | None,
        prop_helpful: torch.Tensor | None,
        bleed_err: torch.Tensor | None = None,
        split_err: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zero = torch.zeros((), device=logits_f.device, dtype=torch.float32)
        p_detach = torch.sigmoid(logits_f).detach()
        total_pos = zero
        loss_gate_gap = zero
        if self.gap_gate_weight > 0.0 and gap_err.sum().item() > 0.0:
            loss_gate_gap = self._focal_masked_bce(
                bce_map, p_detach, gap_err, self.gap_focal_boost, 1.5
            )
            total_pos = total_pos + self.gap_gate_weight * loss_gate_gap

        loss_gate_arc = zero
        if self.arc_gate_weight > 0.0 and arc_err is not None and arc_err.sum().item() > 0.0:
            loss_gate_arc = self._focal_masked_bce(
                bce_map, p_detach, arc_err, self.arc_focal_boost, 1.25
            )
            total_pos = total_pos + self.arc_gate_weight * loss_gate_arc

        if self.bleed_gate_weight > 0.0 and bleed_err is not None and bleed_err.sum().item() > 0.0:
            loss_gate_bleed = self._focal_masked_bce(
                bce_map, p_detach, bleed_err, self.bleed_focal_boost, 1.25
            )
            total_pos = total_pos + self.bleed_gate_weight * loss_gate_bleed

        if self.split_gate_weight > 0.0 and split_err is not None and split_err.sum().item() > 0.0:
            loss_gate_split = self._focal_masked_bce(
                bce_map, p_detach, split_err, self.split_focal_boost, 1.25
            )
            total_pos = total_pos + self.split_gate_weight * loss_gate_split

        total_pos = total_pos + self._compute_helpful_seed_hinge(
            logits_f, gap_err, arc_err, f_defect_err, bleed_err, split_err, prop_helpful
        )

        for weight, err_m in (
            (self.f_defect_gate_weight, f_defect_err),
            (self.auth1px_gate_weight, auth1px_err),
        ):
            if weight > 0.0 and err_m is not None and err_m.sum().item() > 0.0:
                total_pos = total_pos + weight * (
                    (bce_map * err_m).sum() / err_m.sum().clamp_min(1.0)
                )
        return total_pos, loss_gate_gap, loss_gate_arc

    def _masked_protect_term(
        self,
        bce_map: torch.Tensor,
        probs_f: torch.Tensor,
        logit_excess_map: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        denom = mask.sum().clamp_min(1.0)
        term = (bce_map * mask).sum() / denom + 10.0 * (
            ((F.relu(probs_f - self.false_gate_margin) ** 2) * mask).sum() / denom
        )
        if logit_excess_map is not None:
            term = term + 0.25 * (logit_excess_map * mask).sum() / denom
        return term

    def _compute_protected_gate_terms(
        self,
        logits_f: torch.Tensor,
        bce_map: torch.Tensor,
        is_f_right: torch.Tensor,
        prot_right: torch.Tensor,
        chord_right: torch.Tensor | None,
        tip_right: torch.Tensor | None,
        false_logit_sample_mult: torch.Tensor | None,
        isthmus_right: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zero = torch.zeros((), device=logits_f.device, dtype=torch.float32)
        total_neg = zero
        loss_gate_prot = zero
        if self.opening_protect_weight > 0.0 and prot_right.sum().item() > 0.0:
            loss_gate_prot = (bce_map * prot_right).sum() / prot_right.sum().clamp_min(1.0)
            total_neg = total_neg + self.opening_protect_weight * loss_gate_prot

        probs_f = torch.sigmoid(logits_f)
        logit_excess_map = (
            F.relu(logits_f - self.logit_false_margin) ** 2
            if self.logit_false_margin_weight > 0.0
            else None
        )
        loss_gate_chord = zero
        if (
            self.chord_protect_weight > 0.0
            and chord_right is not None
            and chord_right.sum().item() > 0.0
        ):
            loss_gate_chord = self._masked_protect_term(
                bce_map, probs_f, logit_excess_map, chord_right
            )
            total_neg = total_neg + self.chord_protect_weight * loss_gate_chord

        loss_gate_tip = zero
        if self.tip_protect_weight > 0.0 and tip_right is not None and tip_right.sum().item() > 0.0:
            loss_gate_tip = self._masked_protect_term(bce_map, probs_f, logit_excess_map, tip_right)
            total_neg = total_neg + self.tip_protect_weight * loss_gate_tip

        loss_gate_isthmus = zero
        if (
            self.isthmus_protect_weight > 0.0
            and isthmus_right is not None
            and isthmus_right.sum().item() > 0.0
        ):
            loss_gate_isthmus = self._masked_protect_term(
                bce_map, probs_f, logit_excess_map, isthmus_right
            )
            total_neg = total_neg + self.isthmus_protect_weight * loss_gate_isthmus

        if self.false_gate_margin_weight > 0.0 and is_f_right.sum().item() > 0.0:
            right_denom = is_f_right.sum().clamp_min(1.0)
            excess = (F.relu(probs_f - self.false_gate_margin) ** 2) * is_f_right
            total_neg = total_neg + self.false_gate_margin_weight * (excess.sum() / right_denom)
            if logit_excess_map is not None:
                mult = 1.0 if false_logit_sample_mult is None else false_logit_sample_mult
                total_neg = total_neg + self.logit_false_margin_weight * (
                    (logit_excess_map * mult * is_f_right).sum() / right_denom
                )
        return total_neg, loss_gate_prot, loss_gate_chord, loss_gate_tip, loss_gate_isthmus

    def _compute_gate_loss(
        self,
        edit_logits: torch.Tensor,
        is_f_wrong: torch.Tensor,
        is_f_right: torch.Tensor,
        gap_err: torch.Tensor,
        prot_right: torch.Tensor,
        auth1px_err: torch.Tensor | None = None,
        chord_right: torch.Tensor | None = None,
        tip_right: torch.Tensor | None = None,
        arc_err: torch.Tensor | None = None,
        f_defect_err: torch.Tensor | None = None,
        prop_helpful: torch.Tensor | None = None,
        false_logit_sample_mult: torch.Tensor | None = None,
        bleed_err: torch.Tensor | None = None,
        split_err: torch.Tensor | None = None,
        isthmus_right: torch.Tensor | None = None,
        dither_err: torch.Tensor | None = None,
        has_separate_dither_head: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        logits_f = edit_logits.float()
        bce_map = F.binary_cross_entropy_with_logits(logits_f, is_f_wrong, reduction="none")
        gate_weights = self.false_edit_weight * is_f_right + self.miss_edit_weight * is_f_wrong
        base_gate = (bce_map * gate_weights).sum() / gate_weights.sum().clamp_min(1.0)
        pos_gate, loss_gate_gap, loss_gate_arc = self._compute_positive_gate_terms(
            logits_f,
            bce_map,
            gap_err,
            auth1px_err,
            arc_err,
            f_defect_err,
            prop_helpful,
            bleed_err=bleed_err,
            split_err=split_err,
        )
        if self.dither_gate_weight > 0.0 and dither_err is not None and dither_err.sum().item() > 0.0:
            p_detach = torch.sigmoid(logits_f).detach()
            dither_scale = 0.35 if has_separate_dither_head else 0.50
            pos_gate = pos_gate + (dither_scale * self.dither_gate_weight) * self._focal_masked_bce(
                bce_map, p_detach, dither_err, self.dither_focal_boost, 1.25
            )
        neg_gate, loss_gate_prot, loss_gate_chord, loss_gate_tip, loss_gate_isthmus = (
            self._compute_protected_gate_terms(
                logits_f,
                bce_map,
                is_f_right,
                prot_right,
                chord_right,
                tip_right,
                false_logit_sample_mult,
                isthmus_right=isthmus_right,
            )
        )
        return (
            base_gate + pos_gate + neg_gate,
            loss_gate_gap,
            loss_gate_prot,
            loss_gate_chord,
            loss_gate_tip,
            loss_gate_arc,
            loss_gate_isthmus,
        )

    def _compute_proposal_loss(
        self,
        proposed_rgb: torch.Tensor,
        coarse_rgb: torch.Tensor | None,
        target: torch.Tensor,
        vis: torch.Tensor,
        vis_denom: torch.Tensor,
        is_f_wrong: torch.Tensor,
        is_f_right: torch.Tensor,
        gap_err: torch.Tensor,
        other_err: torch.Tensor,
        auth1px_err: torch.Tensor | None = None,
        arc_err: torch.Tensor | None = None,
        f_defect_err: torch.Tensor | None = None,
        bleed_err: torch.Tensor | None = None,
        split_err: torch.Tensor | None = None,
        dither_err: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prop_err = self._rgb_oklab_error_map(proposed_rgb, target)
        if coarse_rgb is not None and self.coarse_proposal_weight > 0.0:
            prop_err = prop_err + self.coarse_proposal_weight * self._rgb_oklab_error_map(
                coarse_rgb, target
            )
        zero = torch.zeros((), device=proposed_rgb.device, dtype=torch.float32)
        loss_arc = zero
        if self.gap_proposal_weight > 0.0:
            other_cnt = other_err.sum()
            loss_other = (
                (prop_err * other_err).sum() / other_cnt.clamp_min(1.0)
                if other_cnt.item() > 0.0
                else zero
            )
            gap_cnt = gap_err.sum()
            loss_gap = (
                (prop_err * gap_err).sum() / gap_cnt.clamp_min(1.0)
                if gap_cnt.item() > 0.0
                else zero
            )
            right_cnt = is_f_right.sum()
            loss_right = (
                (prop_err * is_f_right).sum() / right_cnt.clamp_min(1.0)
                if right_cnt.item() > 0.0
                else zero
            )
            total_prop = (
                loss_other
                + self.gap_proposal_weight * loss_gap
                + self.right_proposal_weight * loss_right
            )
            if (
                self.arc_proposal_weight > 0.0
                and arc_err is not None
                and arc_err.sum().item() > 0.0
            ):
                loss_arc = (prop_err * arc_err).sum() / arc_err.sum().clamp_min(1.0)
                total_prop = total_prop + self.arc_proposal_weight * loss_arc
            if (
                self.f_defect_proposal_weight > 0.0
                and f_defect_err is not None
                and f_defect_err.sum().item() > 0.0
            ):
                loss_f_def_prop = (prop_err * f_defect_err).sum() / f_defect_err.sum().clamp_min(
                    1.0
                )
                total_prop = total_prop + self.f_defect_proposal_weight * loss_f_def_prop
            if (
                self.auth1px_proposal_weight > 0.0
                and auth1px_err is not None
                and auth1px_err.sum().item() > 0.0
            ):
                loss_auth1px = (prop_err * auth1px_err).sum() / auth1px_err.sum().clamp_min(1.0)
                total_prop = total_prop + self.auth1px_proposal_weight * loss_auth1px
            if (
                self.bleed_proposal_weight > 0.0
                and bleed_err is not None
                and bleed_err.sum().item() > 0.0
            ):
                loss_bleed_prop = (prop_err * bleed_err).sum() / bleed_err.sum().clamp_min(1.0)
                total_prop = total_prop + self.bleed_proposal_weight * loss_bleed_prop
            if (
                self.split_proposal_weight > 0.0
                and split_err is not None
                and split_err.sum().item() > 0.0
            ):
                loss_split_prop = (prop_err * split_err).sum() / split_err.sum().clamp_min(1.0)
                total_prop = total_prop + self.split_proposal_weight * loss_split_prop
            if (
                self.dither_proposal_weight > 0.0
                and dither_err is not None
                and dither_err.sum().item() > 0.0
            ):
                loss_dither_prop = (prop_err * dither_err).sum() / dither_err.sum().clamp_min(1.0)
                total_prop = total_prop + self.dither_proposal_weight * loss_dither_prop
            return total_prop, loss_gap, loss_arc
        err_cnt = is_f_wrong.sum()
        loss_err = (
            (prop_err * is_f_wrong).sum() / err_cnt.clamp_min(1.0) if err_cnt.item() > 0.0 else zero
        )
        return (
            loss_err + self.right_proposal_weight * ((prop_err * vis).sum() / vis_denom),
            zero,
            zero,
        )

    def _optional_vis_mask(
        self,
        mask: torch.Tensor | None,
        shape: tuple[int, int, int, int],
        vis: torch.Tensor,
        name: str,
    ) -> torch.Tensor | None:
        if mask is None:
            return None
        return self._validate_spatial_mask(mask, shape, vis.device, name) * vis

    def _prepare_v5_aux_targets(
        self,
        is_f_wrong: torch.Tensor,
        gap_m: torch.Tensor,
        tip_m: torch.Tensor | None,
        chord_m: torch.Tensor | None,
        clean_arc_m: torch.Tensor | None,
        proposed_rgb: torch.Tensor,
        target: torch.Tensor,
        target_q: torch.Tensor,
        target_palette: torch.Tensor | None,
        vis: torch.Tensor,
        refine_mode: torch.Tensor | float | None,
        is_clean_source: torch.Tensor | float | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        f_defect_err: torch.Tensor | None = None
        if self.f_defect_proposal_weight > 0.0 or self.f_defect_gate_weight > 0.0:
            def_union = torch.zeros_like(is_f_wrong)
            for m_part in (tip_m, chord_m, clean_arc_m):
                if m_part is not None:
                    def_union = torch.maximum(def_union, m_part)
            f_defect_err = is_f_wrong * (def_union > 0.5).float() * (1.0 - gap_m)

        prop_helpful: torch.Tensor | None = None
        if self.helpful_seed_logit_weight > 0.0:
            prop_detached = proposed_rgb.detach().float().clamp(0.0, 1.0)
            ref_rgb = (
                _project_to_palette_batch(prop_detached, target, target_palette=target_palette)[0]
                if self.use_palette_projection
                else prop_detached
            )
            ref_targ = target_q if self.use_palette_projection else target.float()
            prop_helpful = (
                (ref_rgb - ref_targ).abs().amax(dim=1, keepdim=True) <= self.residual_error_eps
            ).float() * vis

        false_logit_mult = (
            self._resolve_sample_weights(
                refine_mode, is_clean_source, is_f_wrong.shape[0], is_f_wrong.device
            )
            if self.logit_false_margin_weight > 0.0
            else None
        )
        return f_defect_err, prop_helpful, false_logit_mult

    def forward(
        self,
        composed_rgb: torch.Tensor,
        edit_logits: torch.Tensor,
        proposed_rgb: torch.Tensor,
        f_raw: torch.Tensor,
        target: torch.Tensor,
        visible_mask: torch.Tensor | None = None,
        target_palette: torch.Tensor | None = None,
        *,
        coarse_rgb: torch.Tensor | None = None,
        gap_mask: torch.Tensor | None = None,
        opening_mask: torch.Tensor | None = None,
        chord_mask: torch.Tensor | None = None,
        tip_mask: torch.Tensor | None = None,
        arc_gap_mask: torch.Tensor | None = None,
        clean_arc_mask: torch.Tensor | None = None,
        refine_mode: torch.Tensor | float | None = None,
        is_clean_source: torch.Tensor | float | None = None,
        bleed_mask: torch.Tensor | None = None,
        bridge_split_mask: torch.Tensor | None = None,
        exterior_bg_logits: torch.Tensor | None = None,
        exterior_bg_mask: torch.Tensor | None = None,
        dither_mask: torch.Tensor | None = None,
        isthmus_mask: torch.Tensor | None = None,
        dither_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        b, _, h, w = edit_logits.shape
        if visible_mask is None:
            vis = torch.ones_like(edit_logits, dtype=torch.float32)
        else:
            vis = self._validate_spatial_mask(
                visible_mask, (b, 1, h, w), edit_logits.device, "visible_mask"
            )

        gap_m = (
            self._validate_spatial_mask(gap_mask, (b, 1, h, w), edit_logits.device, "gap_mask")
            * vis
        )
        open_m = (
            self._validate_spatial_mask(
                opening_mask, (b, 1, h, w), edit_logits.device, "opening_mask"
            )
            * vis
        )
        chord_m = self._optional_vis_mask(chord_mask, (b, 1, h, w), vis, "chord_mask")
        tip_m = self._optional_vis_mask(tip_mask, (b, 1, h, w), vis, "tip_mask")
        arc_gap_m = self._optional_vis_mask(arc_gap_mask, (b, 1, h, w), vis, "arc_gap_mask")
        clean_arc_m = self._optional_vis_mask(clean_arc_mask, (b, 1, h, w), vis, "clean_arc_mask")
        bleed_m = self._optional_vis_mask(bleed_mask, (b, 1, h, w), vis, "bleed_mask")
        split_m = self._optional_vis_mask(
            bridge_split_mask, (b, 1, h, w), vis, "bridge_split_mask"
        )
        dither_m = self._optional_vis_mask(dither_mask, (b, 1, h, w), vis, "dither_mask")
        isthmus_m = self._optional_vis_mask(isthmus_mask, (b, 1, h, w), vis, "isthmus_mask")

        vis_denom = vis.sum().clamp_min(1.0)
        uses_v5_extras = (
            self.arc_proposal_weight > 0.0
            or self.arc_gate_weight > 0.0
            or self.helpful_seed_logit_weight > 0.0
            or self.logit_false_margin_weight > 0.0
            or self.f_defect_proposal_weight > 0.0
            or self.f_defect_gate_weight > 0.0
        )
        with torch.no_grad():
            target_q = (target.float().clamp(0.0, 1.0) * 255.0).round() / 255.0
            if self.use_palette_projection:
                f_proj, _ = _project_to_palette_batch(f_raw, target, target_palette=target_palette)
                f_err_linf = (f_proj - target_q).abs().amax(dim=1, keepdim=True)
            else:
                f_err_linf = (f_raw.float() - target.float()).abs().amax(dim=1, keepdim=True)
            is_f_wrong = (f_err_linf > self.residual_error_eps).float() * vis
            is_f_right = (1.0 - is_f_wrong) * vis
            gap_err = is_f_wrong * gap_m
            other_err = is_f_wrong * (1.0 - gap_m)
            arc_err = is_f_wrong * arc_gap_m if arc_gap_m is not None else None
            bleed_err = is_f_wrong * bleed_m if bleed_m is not None else None
            split_err = is_f_wrong * split_m if split_m is not None else None
            dither_err = is_f_wrong * dither_m if dither_m is not None else None
            if gap_m.sum().item() > 0.0:
                gap_ring = (
                    F.max_pool2d(gap_m, kernel_size=3, stride=1, padding=1) > 0.5
                ).float() * is_f_right
            else:
                gap_ring = torch.zeros_like(is_f_right)
            prot_right = ((open_m + gap_ring) > 0.5).float() * is_f_right
            if self.auth1px_proposal_weight > 0.0 or self.auth1px_gate_weight > 0.0:
                target_iso = _isolated_single_pixel_mask_torch(
                    target_q, vis, eps=self.residual_error_eps
                )
                auth1px_err = is_f_wrong * target_iso
            else:
                auth1px_err = None

            f_defect_err, prop_helpful, false_logit_mult = self._prepare_v5_aux_targets(
                is_f_wrong,
                gap_m,
                tip_m,
                chord_m,
                clean_arc_m,
                proposed_rgb,
                target,
                target_q,
                target_palette,
                vis,
                refine_mode,
                is_clean_source,
            )

        chord_right = chord_m * is_f_right if chord_m is not None else None
        tip_right = tip_m * is_f_right if tip_m is not None else None
        isthmus_right = isthmus_m * is_f_right if isthmus_m is not None else None
        (
            loss_gate,
            loss_gate_gap,
            loss_gate_prot,
            loss_gate_chord,
            loss_gate_tip,
            loss_gate_arc,
            loss_gate_isthmus,
        ) = self._compute_gate_loss(
            edit_logits,
            is_f_wrong,
            is_f_right,
            gap_err,
            prot_right,
            auth1px_err=auth1px_err,
            chord_right=chord_right,
            tip_right=tip_right,
            arc_err=arc_err,
            f_defect_err=f_defect_err,
            prop_helpful=prop_helpful,
            false_logit_sample_mult=false_logit_mult,
            bleed_err=bleed_err,
            split_err=split_err,
            isthmus_right=isthmus_right,
            dither_err=dither_err,
            has_separate_dither_head=dither_logits is not None,
        )
        loss_proposal, loss_prop_gap, loss_prop_arc = self._compute_proposal_loss(
            proposed_rgb,
            coarse_rgb,
            target,
            vis,
            vis_denom,
            is_f_wrong,
            is_f_right,
            gap_err,
            other_err,
            auth1px_err=auth1px_err,
            arc_err=arc_err,
            f_defect_err=f_defect_err,
            bleed_err=bleed_err,
            split_err=split_err,
            dither_err=dither_err,
        )

        # 3. Composed output loss + explicit asymmetric penalty for damaging already-correct F_raw.
        comp_err = self._rgb_oklab_error_map(composed_rgb, target)
        loss_composed = (comp_err * vis).sum() / vis_denom

        false_drift = (composed_rgb.float() - f_raw.float()).abs().mean(dim=1, keepdim=True)
        loss_false_edit = (false_drift * is_f_right).sum() / is_f_right.sum().clamp_min(1.0)

        # 4. Harmful-flip margin penalty: on already-correct F_raw pixels, penalize moving
        #    composed_rgb closer to a wrong palette color than to target.
        if self.use_palette_projection and self.harmful_flip_weight > 0.0:
            _, nearest_wrong_d2 = _project_to_palette_batch(
                composed_rgb.detach(), target, target_palette=target_palette
            )
            dist2_target = ((composed_rgb.float() - target.float()) ** 2).sum(dim=1, keepdim=True)
            flip_violation = F.relu(dist2_target - nearest_wrong_d2 + 1e-4)
            loss_harmful_flip = (flip_violation * is_f_right).sum() / is_f_right.sum().clamp_min(
                1.0
            )
        else:
            loss_harmful_flip = torch.zeros((), device=composed_rgb.device, dtype=torch.float32)

        loss_exterior_bg: torch.Tensor | None = None
        if (
            self.exterior_bg_aux_weight > 0.0
            and exterior_bg_logits is not None
            and exterior_bg_mask is not None
        ):
            ext_bg_m = self._optional_vis_mask(
                exterior_bg_mask, (b, 1, h, w), vis, "exterior_bg_mask"
            )
            assert ext_bg_m is not None
            ext_bce = F.binary_cross_entropy_with_logits(
                exterior_bg_logits.float(), ext_bg_m, reduction="none"
            )
            loss_exterior_bg = (ext_bce * vis).sum() / vis_denom

        loss_dither_head: torch.Tensor | None = None
        if (
            self.dither_gate_weight > 0.0
            and dither_logits is not None
            and dither_err is not None
        ):
            loss_dither_head = self._compute_dither_head_loss(
                dither_logits, dither_err, is_f_right, isthmus_right
            )

        loss_dither_checker: torch.Tensor | None = None
        if (
            self.dither_checker_weight > 0.0
            and dither_m is not None
            and dither_m.sum().item() > 0.0
        ):
            loss_dither_checker = self._checkerboard_2x2_loss(proposed_rgb, target, dither_m)

        total = (
            self.gate_loss_weight * loss_gate
            + self.proposal_loss_weight * loss_proposal
            + self.composed_loss_weight * loss_composed
            + self.false_edit_rgb_weight * loss_false_edit
            + self.harmful_flip_weight * loss_harmful_flip
            + (
                self.exterior_bg_aux_weight * loss_exterior_bg
                if loss_exterior_bg is not None
                else 0.0
            )
            + (
                self.dither_gate_weight * loss_dither_head
                if loss_dither_head is not None
                else 0.0
            )
            + (
                self.dither_checker_weight * loss_dither_checker
                if loss_dither_checker is not None
                else 0.0
            )
        )

        with torch.no_grad():
            probs_eval = torch.sigmoid(edit_logits.float())
            accepted = (probs_eval >= 0.5) & (vis > 0)
            seeded99 = (probs_eval >= 0.99) & (vis > 0)
            base = f_raw.float()
            proposal = (base + (proposed_rgb.float() - base)).clamp(0, 1)
            decision_rgb = torch.where(accepted, proposal, base)
            if self.use_palette_projection:
                out_proj, _ = _project_to_palette_batch(
                    decision_rgb, target, target_palette=target_palette
                )
                prop_proj, _ = _project_to_palette_batch(
                    proposal, target, target_palette=target_palette
                )
                out_wrong = (
                    (out_proj - target_q).abs().amax(dim=1, keepdim=True) > self.residual_error_eps
                ).float() * vis
                prop_wrong = (
                    (prop_proj - target_q).abs().amax(dim=1, keepdim=True) > self.residual_error_eps
                ).float() * vis
            else:
                out_wrong = (
                    (decision_rgb - target.float()).abs().amax(dim=1, keepdim=True)
                    > self.residual_error_eps
                ).float() * vis
                prop_wrong = (
                    (proposal - target.float()).abs().amax(dim=1, keepdim=True)
                    > self.residual_error_eps
                ).float() * vis
            helpful = (is_f_wrong * (1.0 - out_wrong)).sum()
            harmful = (is_f_right * out_wrong).sum()
            gap_err_sum = float(gap_err.sum().item())
            open_right_sum = float((is_f_right * open_m).sum().item())
            gap_prop_hits = float((gap_err * (1.0 - prop_wrong)).sum().item())
            gap_comm_hits = float((gap_err * (1.0 - out_wrong)).sum().item())
            open_false = float((is_f_right * open_m * accepted.float()).sum().item())
            arc_err_sum = float(arc_err.sum().item()) if arc_err is not None else 0.0
            arc_prop_hits = (
                float((arc_err * (1.0 - prop_wrong)).sum().item()) if arc_err is not None else 0.0
            )
            arc_comm_hits = (
                float((arc_err * (1.0 - out_wrong)).sum().item()) if arc_err is not None else 0.0
            )
            arc_seed99_hits = (
                float((arc_err * (1.0 - prop_wrong) * seeded99.float()).sum().item())
                if arc_err is not None
                else 0.0
            )
            metrics = {
                "loss_total": float(total.item()),
                "loss_gate": float(loss_gate.item()),
                "loss_proposal": float(loss_proposal.item()),
                "loss_composed": float(loss_composed.item()),
                "loss_false_edit": float(loss_false_edit.item()),
                "loss_harmful_flip": float(loss_harmful_flip.item()),
                **(
                    {"loss_exterior_bg": float(loss_exterior_bg.item())}
                    if loss_exterior_bg is not None
                    else {}
                ),
                "loss_prop_gap": float(loss_prop_gap.item()),
                "loss_gate_gap": float(loss_gate_gap.item()),
                "loss_gate_prot": float(loss_gate_prot.item()),
                "f_error_rate": float((is_f_wrong.sum() / vis_denom).item()),
                "pred_edit_rate": float((accepted.sum() / vis_denom).item()),
                "helpful_edit_rate": float((helpful / vis_denom).item()),
                "harmful_edit_rate": float((harmful / vis_denom).item()),
                "gap_f_error_pixels": gap_err_sum,
                "gap_proposed_hit_rate": gap_prop_hits / gap_err_sum if gap_err_sum > 0 else 0.0,
                "gap_committed_hit_rate": gap_comm_hits / gap_err_sum if gap_err_sum > 0 else 0.0,
                "opening_false_edit_rate": (
                    open_false / open_right_sum if open_right_sum > 0 else 0.0
                ),
                **(
                    {
                        "auth1px_f_error_pixels": float(auth1px_err.sum().item()),
                        "auth1px_committed_hit_rate": (
                            float((auth1px_err * (1.0 - out_wrong)).sum().item())
                            / float(auth1px_err.sum().item())
                            if auth1px_err.sum().item() > 0
                            else 0.0
                        ),
                    }
                    if auth1px_err is not None
                    else {}
                ),
                **(
                    {
                        "bleed_f_error_pixels": float(bleed_err.sum().item()),
                        "bleed_seed99_hit_rate": (
                            float((bleed_err * (1.0 - prop_wrong) * seeded99.float()).sum().item())
                            / float(bleed_err.sum().item())
                            if bleed_err.sum().item() > 0
                            else 0.0
                        ),
                    }
                    if bleed_err is not None and self.bleed_gate_weight > 0.0
                    else {}
                ),
                **(
                    {
                        "split_f_error_pixels": float(split_err.sum().item()),
                        "split_seed99_hit_rate": (
                            float((split_err * (1.0 - prop_wrong) * seeded99.float()).sum().item())
                            / float(split_err.sum().item())
                            if split_err.sum().item() > 0
                            else 0.0
                        ),
                    }
                    if split_err is not None and self.split_gate_weight > 0.0
                    else {}
                ),
                **(
                    {
                        "loss_gate_chord": float(loss_gate_chord.item()),
                        "chord_false_edit_rate": (
                            float((chord_right * accepted.float()).sum().item())
                            / float(chord_right.sum().item())
                            if chord_right is not None and chord_right.sum().item() > 0
                            else 0.0
                        ),
                    }
                    if self.chord_protect_weight > 0.0
                    else {}
                ),
                **(
                    {
                        "loss_gate_tip": float(loss_gate_tip.item()),
                        "tip_false_edit_rate": (
                            float((tip_right * accepted.float()).sum().item())
                            / float(tip_right.sum().item())
                            if tip_right is not None and tip_right.sum().item() > 0
                            else 0.0
                        ),
                    }
                    if self.tip_protect_weight > 0.0
                    else {}
                ),
                **(
                    {
                        "loss_gate_isthmus": float(loss_gate_isthmus.item()),
                        "isthmus_false_edit_rate": (
                            float((isthmus_right * accepted.float()).sum().item())
                            / float(isthmus_right.sum().item())
                            if isthmus_right is not None and isthmus_right.sum().item() > 0
                            else 0.0
                        ),
                    }
                    if self.isthmus_protect_weight > 0.0
                    else {}
                ),
                **(
                    {
                        "dither_f_error_pixels": float(dither_err.sum().item()),
                        **(
                            {"loss_dither_head": float(loss_dither_head.item())}
                            if loss_dither_head is not None
                            else {}
                        ),
                        **(
                            {"loss_dither_checker": float(loss_dither_checker.item())}
                            if loss_dither_checker is not None
                            else {}
                        ),
                    }
                    if dither_err is not None
                    and (self.dither_gate_weight > 0.0 or self.dither_checker_weight > 0.0)
                    else {}
                ),
                **(
                    {
                        "loss_prop_arc": float(loss_prop_arc.item()),
                        "loss_gate_arc": float(loss_gate_arc.item()),
                        "arc_f_error_pixels": arc_err_sum,
                        "arc_proposed_hit_rate": (
                            arc_prop_hits / arc_err_sum if arc_err_sum > 0 else 0.0
                        ),
                        "arc_committed_hit_rate": (
                            arc_comm_hits / arc_err_sum if arc_err_sum > 0 else 0.0
                        ),
                        "arc_seed99_hit_rate": (
                            arc_seed99_hits / arc_err_sum if arc_err_sum > 0 else 0.0
                        ),
                        "clean_false_seed99_pixels": float(
                            (is_f_right * seeded99.float()).sum().item()
                        ),
                    }
                    if uses_v5_extras
                    else {}
                ),
            }
        return total, metrics
