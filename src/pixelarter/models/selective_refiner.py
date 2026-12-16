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
3. A dedicated **color proposal head** reusing the Stage 8.2 `K=64` `PalettePointerHead`
   conditioned on `GlobalCanvasPalette` extracted from the full `F_raw` canvas.
"""

from __future__ import annotations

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


class AxialStrokeContextBlock(nn.Module):
    """Anisotropic 1x7 and 7x1 depthwise-separable stroke context on the 1x trunk.

    Extends directional reach across 3..5 px horizontal/vertical gaps without smearing
    perpendicular 1px edges.
    """

    def __init__(self, channels: int, residual_scale: float = 0.1):
        super().__init__()
        self.dw_h = nn.Conv2d(channels, channels, kernel_size=(1, 7), padding=(0, 3), groups=channels)
        self.dw_v = nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels)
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

        # Head 2: Fixed K=64 OKLab palette pointer head anchored on F_raw + GlobalCanvasPalette.
        self.pointer_head = PalettePointerHead(
            in_channels=base_channels,
            pointer_dim=pointer_dim,
            residual_cap=residual_cap,
        )
        # Keep the pointer head's internal snap gate open by default so selective gating is
        # governed cleanly by `decision_head`.
        nn.init.constant_(self.pointer_head.snap_gate_proj.bias, 2.0)
        nn.init.normal_(self.pointer_head.query_proj.weight, mean=0.0, std=0.01)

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
        x_corrupt = f_raw if source_rgb is None else source_rgb.to(device=f_raw.device, dtype=f_raw.dtype)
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

        feat = feat + self.scale_half.to(feat.dtype) * half_up + self.scale_quarter.to(feat.dtype) * quarter_up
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(composed_rgb, edit_logits, proposed_rgb)` for Stage 9 training & inference."""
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

        edit_logits = self.decision_head(feat).float()
        proposed_rgb = self.pointer_head(feat, f_raw, cand_palette)

        s = self._resolve_strength(polish_strength, f_raw)
        edit_prob = torch.sigmoid(edit_logits)
        if hard_gate:
            thresh = self.default_gate_threshold if gate_threshold is None else float(gate_threshold)
            gate = (edit_prob >= thresh).float() * (vis.float() > 0.5).float()
        else:
            gate = edit_prob * vis.float()

        out = f_raw.float() + (s * gate) * (proposed_rgb.float() - f_raw.float())
        if not self.training:
            out = out.clamp(0.0, 1.0)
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Full-canvas tiled Pass-2 inference returning `(out_canvas_u8, edit_prob_f32, proposed_u8)`."""
        """Full-canvas tiled Pass-2 inference with exact bitwise pass-through on rejected pixels.

        Args:
            image: Pass-1 raw uint8 RGB canvas `F_raw` of shape `(H, W, 3)`.
            source_rgb: Original corrupted uint8 RGB canvas `x_corrupt` of shape `(H, W, 3)`.
                Defaults to `image` when omitted.
            visible_mask: Optional boolean/uint8 mask `(H, W)` of visible pixels.
            window: Tile input size (default 128).
            target: Tile central output stride (default 64).
            device: Torch device.
            batch_size: Tile batch size.
            polish_strength: Optional blend factor for accepted edits in `[0, 1]`.
            gate_threshold: Optional decision threshold in `(0, 1)`.
        """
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
            active = (edit_prob >= thresh) & (v_tiles > 0.5)
            blended = (
                f_tiles.float() + strength * (proposed_rgb.float() - f_tiles.float())
            ).clamp_(0.0, 1.0)

            prob_center = edit_prob[:, 0, before : before + target, before : before + target].cpu().numpy()
            active_center = active[:, 0, before : before + target, before : before + target].cpu().numpy()
            blended_u8 = (
                (blended[:, :, before : before + target, before : before + target].cpu().permute(0, 2, 3, 1).numpy() * 255.0)
                .round()
                .astype(np.uint8)
            )
            for idx, (y, x) in enumerate(batch):
                h_cur = min(target, height - y)
                w_cur = min(target, width - x)
                edit_prob_canvas[y : y + h_cur, x : x + w_cur] = prob_center[idx, :h_cur, :w_cur]
                proposed_canvas[y : y + h_cur, x : x + w_cur] = blended_u8[idx, :h_cur, :w_cur]
                mask_cur = active_center[idx, :h_cur, :w_cur]
                if np.any(mask_cur):
                    tile_dst = out_canvas[y : y + h_cur, x : x + w_cur]
                    tile_dst[mask_cur] = blended_u8[idx, :h_cur, :w_cur][mask_cur]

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
            palettes.append(torch.stack((keys >> 16, (keys >> 8) & 255, keys & 255), -1).float() / 255)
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



class SelectiveRefinerLoss(nn.Module):
    """Stage 9 selective refiner loss supervising decision-space errors of F_raw.

    - Gate head is supervised on **projected** residual error `project(F_raw, target_palette) != target`
      (training/loss-only; target palette is NEVER fed to the model), preventing sub-1-code RGB
      jitter in `F_raw` from triggering edits on already-correct projected pixels.
    - Pixels where projected `F_raw == target` receive a higher `false_edit_weight` plus an
      explicit harmful-flip penalty if the refiner moves them closer to a wrong palette color.
    - Color proposal head is supervised on `target` (L1 + OKLab), focused on true error pixels.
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

    def _rgb_oklab_error_map(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1 = (pred.float() - target.float()).abs().mean(dim=1, keepdim=True)
        if self.oklab_weight <= 0.0:
            return l1
        pred_lab = rgb_to_oklab(pred.float().clamp(0.0, 1.0))
        targ_lab = rgb_to_oklab(target.float().clamp(0.0, 1.0))
        lab_l1 = (pred_lab - targ_lab).abs().mean(dim=1, keepdim=True)
        return l1 + self.oklab_weight * lab_l1

    def forward(
        self,
        composed_rgb: torch.Tensor,
        edit_logits: torch.Tensor,
        proposed_rgb: torch.Tensor,
        f_raw: torch.Tensor,
        target: torch.Tensor,
        visible_mask: torch.Tensor | None = None,
        target_palette: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        b, _, h, w = edit_logits.shape
        if visible_mask is None:
            vis = torch.ones_like(edit_logits, dtype=torch.float32)
        else:
            vm = visible_mask.to(device=edit_logits.device)
            if vm.ndim == 3:
                vm = vm.unsqueeze(1)
            if vm.ndim != 4 or vm.shape != (b, 1, h, w):
                raise ValueError(
                    f"visible_mask must have shape {(b, h, w)} or {(b, 1, h, w)}, got {tuple(visible_mask.shape)}"
                )
            vis = (vm > 0).float()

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

        # 1. Asymmetric BCE loss on decision head (in projected decision space).
        bce_map = F.binary_cross_entropy_with_logits(
            edit_logits.float(), is_f_wrong, reduction="none"
        )
        gate_weights = self.false_edit_weight * is_f_right + self.miss_edit_weight * is_f_wrong
        loss_gate = (bce_map * gate_weights).sum() / gate_weights.sum().clamp_min(1.0)

        # 2. Color proposal loss focused on true F_raw error pixels (+ light stabilizer on all visible).
        prop_err = self._rgb_oklab_error_map(proposed_rgb, target)
        err_count = is_f_wrong.sum()
        if err_count.item() > 0.0:
            loss_prop_err = (prop_err * is_f_wrong).sum() / err_count.clamp_min(1.0)
        else:
            loss_prop_err = torch.zeros((), device=composed_rgb.device, dtype=torch.float32)
        loss_prop_all = (prop_err * vis).sum() / vis_denom
        loss_proposal = loss_prop_err + 0.1 * loss_prop_all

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
            loss_harmful_flip = (flip_violation * is_f_right).sum() / is_f_right.sum().clamp_min(1.0)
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
            # The loss uses a soft mixture for gradients. Report edits only when the
            # deployed 0.5 gate would commit them at Stage 9A's full polish strength.
            accepted = (torch.sigmoid(edit_logits.float()) >= 0.5) & (vis > 0)
            base = f_raw.float()
            proposal = (base + (proposed_rgb.float() - base)).clamp(0, 1)
            decision_rgb = torch.where(accepted, proposal, base)
            if self.use_palette_projection:
                out_proj, _ = _project_to_palette_batch(
                    decision_rgb, target, target_palette=target_palette
                )
                out_wrong = (
                    (out_proj - target_q).abs().amax(dim=1, keepdim=True)
                    > self.residual_error_eps
                ).float() * vis
            else:
                out_wrong = (
                    (decision_rgb - target.float()).abs().amax(dim=1, keepdim=True)
                    > self.residual_error_eps
                ).float() * vis
            helpful = (is_f_wrong * (1.0 - out_wrong)).sum()
            harmful = (is_f_right * out_wrong).sum()
            metrics = {
                "loss_total": float(total.item()),
                "loss_gate": float(loss_gate.item()),
                "loss_proposal": float(loss_proposal.item()),
                "loss_composed": float(loss_composed.item()),
                "loss_false_edit": float(loss_false_edit.item()),
                "loss_harmful_flip": float(loss_harmful_flip.item()),
                "f_error_rate": float((is_f_wrong.sum() / vis_denom).item()),
                "pred_edit_rate": float((accepted.sum() / vis_denom).item()),
                "helpful_edit_rate": float((helpful / vis_denom).item()),
                "harmful_edit_rate": float((harmful / vis_denom).item()),
            }
        return total, metrics
