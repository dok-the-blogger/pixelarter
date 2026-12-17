"""Stage 9 Pass-2 selective multi-scale pixel-art refiner (`selective_multiscale_refiner_cnn`).

Takes Pass-1 raw restoration output `F_raw` (from a frozen Pass-1 model such as
`stage87-v5-fonts05` in `eval()`) together with the original corrupted canvas `x_corrupt`
and optional `visible_mask` — never ground truth or target palette — and applies:

1. A multi-scale backbone (`1x` sharp residual trunk + anisotropic `1x7`/`7x1` axial
   stroke-context + `1/2x` and `1/4x` context branches fused back into `1x`), preserving
   exact 1px edges and `2x2` dither phase alignment.
2. A dedicated **decision / selective gate head** (`edit_logits`) trained on the residual
   error of `F_raw` vs target with an asymmetric penalty for modifying already-correct
   `F_raw` pixels. During inference, rejected pixels (`edit_prob < gate_threshold`) pass
   through `F_raw` bit-for-bit without float round-trip drift.
3. A dedicated **color proposal head** combining a zero-initialized unconstrained coarse
   color-jump anchor (`coarse_proj`) with the Stage 8.2 `K=64` `PalettePointerHead`
   conditioned on `GlobalCanvasPalette` extracted from the full `F_raw` canvas, overcoming
   the exponential OKLab distance barrier when jumping from background color to stroke ink
   across broken gaps while retaining bit-exact legacy v1 checkpoint compatibility.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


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


class SelectiveMultiScaleRefinerCNN(nn.Module):
    """Stage 9 Pass-2 selective multi-scale refiner (`128 -> 64` default window/target)."""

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
        init_gate_bias: float = -3.5,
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

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.head_type = head_type
        self.palette_size = palette_size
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
        # Keep the pointer head's internal snap gate open by default so selective gating is
        # governed cleanly by `decision_head`, while keeping sharp OKLab snapping around coarse_rgb.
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

        self._register_load_state_dict_pre_hook(self._upgrade_legacy_state_dict)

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
            state_dict[f"{prefix}coarse_proj.2.weight"] = torch.zeros_like(self.coarse_proj[2].weight)
            state_dict[f"{prefix}coarse_proj.2.bias"] = torch.zeros_like(self.coarse_proj[2].bias)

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

    def _extract_features(self, inp: torch.Tensor) -> torch.Tensor:
        feat = self.stem(inp)
        for block in self.pre_blocks:
            feat = block(feat)
        feat = self.axial_ctx(feat)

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

        feat = (
            feat
            + self.scale_half.to(feat.dtype) * half_up
            + self.scale_quarter.to(feat.dtype) * quarter_up
        )
        for block in self.post_blocks:
            feat = block(feat)
        return self.fuse(feat)

    def forward_train_aux(
        self,
        f_raw: torch.Tensor,
        source_rgb: torch.Tensor | None = None,
        visible_mask: torch.Tensor | None = None,
        *,
        polish_strength: float | torch.Tensor | None = None,
        palette: torch.Tensor | None = None,
        global_palette: GlobalCanvasPalette | list[GlobalCanvasPalette | None] | None = None,
        hard_gate: bool = False,
        gate_threshold: float | None = None,
        return_coarse: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Return `(composed_rgb, edit_logits, proposed_rgb[, coarse_rgb])` for Stage 9."""
        inp, vis = self._build_input_tensor(f_raw, source_rgb, visible_mask)
        feat = self._extract_features(inp)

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
        if return_coarse:
            return out.to(f_raw.dtype), edit_logits, proposed_rgb, coarse_ste
        return out.to(f_raw.dtype), edit_logits, proposed_rgb

    def forward(
        self,
        f_raw: torch.Tensor,
        source_rgb: torch.Tensor | None = None,
        visible_mask: torch.Tensor | None = None,
        polish_strength: float | torch.Tensor | None = None,
        palette: torch.Tensor | None = None,
        global_palette: GlobalCanvasPalette | list[GlobalCanvasPalette | None] | None = None,
    ) -> torch.Tensor:
        out, _, _ = self.forward_train_aux(
            f_raw,
            source_rgb=source_rgb,
            visible_mask=visible_mask,
            polish_strength=polish_strength,
            palette=palette,
            global_palette=global_palette,
            hard_gate=not self.training,
        )
        return out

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
        gate_threshold: float | None = None,
        gate_high_threshold: float | None = None,
        gate_max_component_pixels: int | None = None,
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
        thresh = (
            self.default_gate_threshold if gate_threshold is None else float(gate_threshold)
        )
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
        global_pal = extract_global_canvas_palette(f_raw_u8)

        before = (window - target) // 2
        after = window - target - before
        pad_bottom = after + (-height) % target
        pad_right = after + (-width) % target

        f_pad = np.pad(f_raw_u8, ((before, pad_bottom), (before, pad_right), (0, 0)), mode="reflect")
        s_pad = np.pad(src_u8, ((before, pad_bottom), (before, pad_right), (0, 0)), mode="reflect")
        v_pad = np.pad(vis_u8, ((before, pad_bottom), (before, pad_right)), mode="reflect")

        f_tensor = torch.from_numpy(f_pad).permute(2, 0, 1).contiguous().float().div_(255.0)
        s_tensor = torch.from_numpy(s_pad).permute(2, 0, 1).contiguous().float().div_(255.0)
        v_tensor = torch.from_numpy(v_pad).unsqueeze(0).contiguous().float()

        coords = [(y, x) for y in range(0, height, target) for x in range(0, width, target)]
        # Start from an exact copy of F_raw_u8 so every rejected pixel stays bit-for-bit identical.
        out_canvas = f_raw_u8.copy()
        edit_prob_canvas = np.zeros((height, width), dtype=np.float32)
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

            _, edit_logits, proposed_rgb = self.forward_train_aux(
                f_tiles,
                source_rgb=s_tiles,
                visible_mask=v_tiles,
                polish_strength=strength,
                global_palette=global_pal,
                hard_gate=False,
            )
            edit_prob = torch.sigmoid(edit_logits)
            blended = (
                f_tiles.float() + strength * (proposed_rgb.float() - f_tiles.float())
            ).clamp_(0.0, 1.0)

            prob_center = edit_prob[:, 0, before : before + target, before : before + target].cpu().numpy()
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
            for idx, (y, x) in enumerate(batch):
                h_cur = min(target, height - y)
                w_cur = min(target, width - x)
                edit_prob_canvas[y : y + h_cur, x : x + w_cur] = prob_center[idx, :h_cur, :w_cur]
                proposed_canvas[y : y + h_cur, x : x + w_cur] = blended_u8[idx, :h_cur, :w_cur]

        active_full = hysteresis_gate_mask(
            edit_prob_canvas,
            vis_u8 > 0,
            thresh,
            high_thresh,
            max_component_pixels=max_comp,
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
        gate_threshold: float | None = None,
        gate_high_threshold: float | None = None,
        gate_max_component_pixels: int | None = None,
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
            gate_threshold=gate_threshold,
            gate_high_threshold=gate_high_threshold,
            gate_max_component_pixels=gate_max_component_pixels,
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
        # The trainer supplies full, ordered work palettes. This fallback is for callers
        # that only have a target tensor and preserves packed-RGB ordering.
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
    # Keep padded slots in place, without boolean indexing or per-sample CUDA sync.
    valid = (pal >= 0).all(-1).unsqueeze(1)
    pal8 = (pal.clamp(0, 1) * 255).round().int()
    pixels = rgb.float().flatten(2).transpose(1, 2)
    pix8 = (pixels.clamp(0, 1) * 255).round().int()
    targ8 = (target.float().clamp(0, 1) * 255).round().int().flatten(2).transpose(1, 2)
    proj = torch.empty_like(pixels)
    wrong = torch.empty((b, h * w), device=rgb.device, dtype=torch.float32)
    # Bound the total number of comparisons across the batch, including padded slots.
    chunk = max(1, 1_048_576 // (b * pal.shape[1]))
    for start in range(0, h * w, chunk):
        sl = slice(start, start + chunk)
        delta = pix8[:, sl, None, :] - pal8[:, None, :, :]
        d2 = (delta * delta).sum(-1, dtype=torch.int32)
        # Max valid squared RGB8 distance is 195075. First index wins all ties.
        nearest = d2.masked_fill(~valid, 195076).argmin(-1)
        proj[:, sl] = pal8.gather(1, nearest[..., None].expand(-1, -1, 3)).float() / 255
        # The margin, unlike the edit decision, uses unrounded distances.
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

    - `selective_refiner_v1` (defaults): original Stage 9A decision-space loss.
    - `selective_refiner_v2` (`SelectiveRefinerLoss.v2()`): decouples stroke-gap color proposal
      from JPEG error volume (supervising both `proposed_rgb` and `coarse_rgb` directly on gap
      errors without gate attenuation) and calibrates `edit_logits` explicitly on missed stroke
      gaps vs protected natural openings / stroke anchors / side rings with a batch-size-invariant
      excess false-gate margin penalty.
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
        mask: torch.Tensor | None, shape: tuple[int, int, int, int], device: torch.device, name: str
    ) -> torch.Tensor:
        b, _, h, w = shape
        if mask is None:
            return torch.zeros((b, 1, h, w), device=device, dtype=torch.float32)
        m = mask.to(device=device)
        if m.ndim == 3:
            m = m.unsqueeze(1)
        if m.ndim != 4 or m.shape != (b, 1, h, w):
            raise ValueError(f"{name} must have shape {(b, h, w)} or {(b, 1, h, w)}, got {tuple(mask.shape)}")
        return (m > 0.5).float()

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_f = edit_logits.float()
        bce_map = F.binary_cross_entropy_with_logits(logits_f, is_f_wrong, reduction="none")
        gate_weights = self.false_edit_weight * is_f_right + self.miss_edit_weight * is_f_wrong
        loss_gate = (bce_map * gate_weights).sum() / gate_weights.sum().clamp_min(1.0)
        zero = torch.zeros((), device=edit_logits.device, dtype=torch.float32)
        loss_gate_gap = zero
        if self.gap_gate_weight > 0.0 and gap_err.sum().item() > 0.0:
            if self.gap_focal_boost > 0.0:
                p_detach = torch.sigmoid(logits_f).detach()
                focal_w = 1.0 + self.gap_focal_boost * (1.0 - p_detach).clamp(0.0, 1.0).pow(1.5)
                loss_gate_gap = (bce_map * focal_w * gap_err).sum() / gap_err.sum().clamp_min(1.0)
            else:
                loss_gate_gap = (bce_map * gap_err).sum() / gap_err.sum().clamp_min(1.0)
            loss_gate = loss_gate + self.gap_gate_weight * loss_gate_gap
        if (
            self.auth1px_gate_weight > 0.0
            and auth1px_err is not None
            and auth1px_err.sum().item() > 0.0
        ):
            loss_gate_auth1px = (bce_map * auth1px_err).sum() / auth1px_err.sum().clamp_min(1.0)
            loss_gate = loss_gate + self.auth1px_gate_weight * loss_gate_auth1px
        loss_gate_prot = zero
        if self.opening_protect_weight > 0.0 and prot_right.sum().item() > 0.0:
            loss_gate_prot = (bce_map * prot_right).sum() / prot_right.sum().clamp_min(1.0)
            loss_gate = loss_gate + self.opening_protect_weight * loss_gate_prot
        loss_gate_chord = zero
        loss_gate_tip = zero
        probs_f = torch.sigmoid(logits_f)
        if (
            self.chord_protect_weight > 0.0
            and chord_right is not None
            and chord_right.sum().item() > 0.0
        ):
            chord_denom = chord_right.sum().clamp_min(1.0)
            chord_bce = (bce_map * chord_right).sum() / chord_denom
            chord_excess = (
                (F.relu(probs_f - self.false_gate_margin) ** 2) * chord_right
            ).sum() / chord_denom
            loss_gate_chord = chord_bce + 10.0 * chord_excess
            loss_gate = loss_gate + self.chord_protect_weight * loss_gate_chord
        if (
            self.tip_protect_weight > 0.0
            and tip_right is not None
            and tip_right.sum().item() > 0.0
        ):
            tip_denom = tip_right.sum().clamp_min(1.0)
            tip_bce = (bce_map * tip_right).sum() / tip_denom
            tip_excess = (
                (F.relu(probs_f - self.false_gate_margin) ** 2) * tip_right
            ).sum() / tip_denom
            loss_gate_tip = tip_bce + 10.0 * tip_excess
            loss_gate = loss_gate + self.tip_protect_weight * loss_gate_tip
        if self.false_gate_margin_weight > 0.0 and is_f_right.sum().item() > 0.0:
            excess = (F.relu(probs_f - self.false_gate_margin) ** 2) * is_f_right
            loss_gate = loss_gate + self.false_gate_margin_weight * (
                excess.sum() / is_f_right.sum().clamp_min(1.0)
            )
        return loss_gate, loss_gate_gap, loss_gate_prot, loss_gate_chord, loss_gate_tip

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prop_err = self._rgb_oklab_error_map(proposed_rgb, target)
        if coarse_rgb is not None and self.coarse_proposal_weight > 0.0:
            prop_err = prop_err + self.coarse_proposal_weight * self._rgb_oklab_error_map(
                coarse_rgb, target
            )
        zero = torch.zeros((), device=proposed_rgb.device, dtype=torch.float32)
        if self.gap_proposal_weight > 0.0:
            other_cnt = other_err.sum()
            loss_other = (prop_err * other_err).sum() / other_cnt.clamp_min(1.0) if other_cnt.item() > 0.0 else zero
            gap_cnt = gap_err.sum()
            loss_gap = (prop_err * gap_err).sum() / gap_cnt.clamp_min(1.0) if gap_cnt.item() > 0.0 else zero
            right_cnt = is_f_right.sum()
            loss_right = (prop_err * is_f_right).sum() / right_cnt.clamp_min(1.0) if right_cnt.item() > 0.0 else zero
            total_prop = (
                loss_other + self.gap_proposal_weight * loss_gap + self.right_proposal_weight * loss_right
            )
            if (
                self.auth1px_proposal_weight > 0.0
                and auth1px_err is not None
                and auth1px_err.sum().item() > 0.0
            ):
                loss_auth1px = (prop_err * auth1px_err).sum() / auth1px_err.sum().clamp_min(1.0)
                total_prop = total_prop + self.auth1px_proposal_weight * loss_auth1px
            return total_prop, loss_gap
        err_cnt = is_f_wrong.sum()
        loss_err = (prop_err * is_f_wrong).sum() / err_cnt.clamp_min(1.0) if err_cnt.item() > 0.0 else zero
        return loss_err + self.right_proposal_weight * ((prop_err * vis).sum() / vis_denom), zero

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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        b, _, h, w = edit_logits.shape
        if visible_mask is None:
            vis = torch.ones_like(edit_logits, dtype=torch.float32)
        else:
            vis = self._validate_spatial_mask(visible_mask, (b, 1, h, w), edit_logits.device, "visible_mask")

        gap_m = self._validate_spatial_mask(gap_mask, (b, 1, h, w), edit_logits.device, "gap_mask") * vis
        open_m = self._validate_spatial_mask(opening_mask, (b, 1, h, w), edit_logits.device, "opening_mask") * vis
        chord_m = (
            self._validate_spatial_mask(chord_mask, (b, 1, h, w), edit_logits.device, "chord_mask")
            * vis
            if chord_mask is not None
            else None
        )
        tip_m = (
            self._validate_spatial_mask(tip_mask, (b, 1, h, w), edit_logits.device, "tip_mask")
            * vis
            if tip_mask is not None
            else None
        )

        vis_denom = vis.sum().clamp_min(1.0)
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
            if gap_m.sum().item() > 0.0:
                gap_ring = (F.max_pool2d(gap_m, kernel_size=3, stride=1, padding=1) > 0.5).float() * is_f_right
            else:
                gap_ring = torch.zeros_like(is_f_right)
            prot_right = ((open_m + gap_ring) > 0.5).float() * is_f_right
            if self.auth1px_proposal_weight > 0.0 or self.auth1px_gate_weight > 0.0:
                target_iso = _isolated_single_pixel_mask_torch(target_q, vis, eps=self.residual_error_eps)
                auth1px_err = is_f_wrong * target_iso
            else:
                auth1px_err = None

        chord_right = chord_m * is_f_right if chord_m is not None else None
        tip_right = tip_m * is_f_right if tip_m is not None else None
        (
            loss_gate,
            loss_gate_gap,
            loss_gate_prot,
            loss_gate_chord,
            loss_gate_tip,
        ) = self._compute_gate_loss(
            edit_logits,
            is_f_wrong,
            is_f_right,
            gap_err,
            prot_right,
            auth1px_err=auth1px_err,
            chord_right=chord_right,
            tip_right=tip_right,
        )
        loss_proposal, loss_prop_gap = self._compute_proposal_loss(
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

        total = (
            self.gate_loss_weight * loss_gate
            + self.proposal_loss_weight * loss_proposal
            + self.composed_loss_weight * loss_composed
            + self.false_edit_rgb_weight * loss_false_edit
            + self.harmful_flip_weight * loss_harmful_flip
        )

        with torch.no_grad():
            accepted = (torch.sigmoid(edit_logits.float()) >= 0.5) & (vis > 0)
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
                    (out_proj - target_q).abs().amax(dim=1, keepdim=True)
                    > self.residual_error_eps
                ).float() * vis
                prop_wrong = (
                    (prop_proj - target_q).abs().amax(dim=1, keepdim=True)
                    > self.residual_error_eps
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
            metrics = {
                "loss_total": float(total.item()),
                "loss_gate": float(loss_gate.item()),
                "loss_proposal": float(loss_proposal.item()),
                "loss_composed": float(loss_composed.item()),
                "loss_false_edit": float(loss_false_edit.item()),
                "loss_harmful_flip": float(loss_harmful_flip.item()),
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
            }
        return total, metrics
