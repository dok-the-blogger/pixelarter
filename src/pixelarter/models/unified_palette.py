"""Stage 8.3 UnifiedPaletteCNN: single-pass fused Stage 7 stem + Zero-Init Latent Contour Bridge + Stage 8.2 tail."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .palette_refiner import (
    GlobalCanvasPalette,
    PaletteRefinerCNN,
    extract_global_canvas_palette,
    extract_stage82_candidate_palette,
)
from .polished_gated import PolishedGatedCNN

STEM_PHASE1_END_EPOCH = 8
STEM_PHASE1_LR_MULT = 0.10
STEM_PHASE2_LR_MULT = 0.25


class UnifiedPaletteCNN(nn.Module):
    """Single-model end-to-end restoration & palette-pointer refinement network.

    Fuses a Stage 7 `PolishedGatedCNN` stem (`base_channels x num_blocks`, default `128x16`)
    with a Stage 8.2 `PaletteRefinerCNN` tail (`tail_channels x tail_blocks`, default `64x8`,
    `K=64` exact-24-bit `L_inf <= 1` Peak NMS + `GlobalCanvasPalette`) through:
      1. A Zero-Init Latent Contour Bridge (`bridge_alpha = 0` at step 0) projecting 128-ch
         stem features directly into the 64-ch tail.
      2. A learned Contour-Barrier map `B in [0, 1]` with zero-init `barrier_scale = 0` at
         step 0, gating tail residual updates by `clamp(1 - tanh(barrier_scale) * B, 0, 1.5)`
         (smooth nonzero derivative at 0) to block cross-contour chromatic bleed while
         preserving 1px strokes and manual anti-aliasing.

    At step 0 (`bridge_alpha == 0`, `barrier_scale == 0`), `UnifiedPaletteCNN` reproduces the
    two-pass `Stage 7 -> Stage 8.2` cascade identically.
    """

    supports_polish_strength: bool = True
    uses_global_canvas_palette: bool = False  # Palette extracted dynamically from stem rgb_mid

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        out_channels: int = 3,
        num_blocks: int = 16,
        head_type: str = "rgb",
        palette_size: int = 64,
        pointer_dim: int = 32,
        residual_cap: float = 0.08,
        default_polish_strength: float = 1.0,
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks!r}")
        if head_type != "rgb" or in_channels != 3 or out_channels != 3:
            raise ValueError("unified_palette_cnn currently supports 3-channel RGB head_type='rgb'")

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.head_type = head_type
        self.palette_size = int(palette_size)
        self.default_polish_strength = float(default_polish_strength)

        self.tail_channels = max(16, base_channels // 2)
        self.tail_blocks = max(1, num_blocks // 2)
        contour_mid = max(16, base_channels // 4)

        self.stem_net = PolishedGatedCNN(
            in_channels=in_channels,
            base_channels=base_channels,
            out_channels=out_channels,
            num_blocks=num_blocks,
            head_type=head_type,
            default_polish_strength=default_polish_strength,
        )

        # Zero-Init Latent Contour Bridge (step 0: bridge_alpha == 0 -> exact cascade parity)
        self.bridge_proj = nn.Sequential(
            nn.Conv2d(base_channels, self.tail_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(self.tail_channels, self.tail_channels, kernel_size=1),
        )
        self.bridge_alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # Contour-Barrier map B in [0, 1] (step 0: barrier_scale == 0 -> barrier_gate == 1)
        self.contour_head = nn.Sequential(
            nn.Conv2d(base_channels, contour_mid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(contour_mid, 1, kernel_size=1),
        )
        self.barrier_scale = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        self.tail_net = PaletteRefinerCNN(
            in_channels=in_channels,
            base_channels=self.tail_channels,
            out_channels=out_channels,
            num_blocks=self.tail_blocks,
            head_type=head_type,
            palette_size=self.palette_size,
            pointer_dim=pointer_dim,
            residual_cap=residual_cap,
            default_polish_strength=default_polish_strength,
        )

    def load_stem_weights(self, stem_state: dict[str, torch.Tensor]) -> None:
        """Warm-start stem_net from a Stage 7 PolishedGatedCNN (or Stage 5 GatedResidualCNN) state."""
        self.stem_net.load_base_state_dict(stem_state, freeze=False)
        for param in self.stem_net.parameters():
            param.requires_grad_(True)

    def load_tail_weights(self, tail_state: dict[str, torch.Tensor]) -> None:
        """Warm-start tail_net from a Stage 8.2 PaletteRefinerCNN state."""
        self.tail_net.load_state_dict(tail_state, strict=True)
        for param in self.tail_net.parameters():
            param.requires_grad_(True)

    def load_base_state_dict(
        self,
        base_state: dict[str, torch.Tensor],
        *,
        freeze: bool = False,
    ) -> None:
        """Load either full UnifiedPaletteCNN weights or Stage 7 stem weights without freezing."""
        del freeze  # Unified Stage 8.3 trains stem with two-phase lr_mult rather than freezing
        if any(k.startswith("stem_net.") for k in base_state):
            self.load_state_dict(base_state, strict=True)
        else:
            self.load_stem_weights(base_state)

    @staticmethod
    def stem_lr_mult_for_epoch(epoch_1b: int, override: float | None = None) -> float:
        if override is not None:
            return float(override)
        return STEM_PHASE1_LR_MULT if epoch_1b <= STEM_PHASE1_END_EPOCH else STEM_PHASE2_LR_MULT

    def build_optimizer_param_groups(
        self,
        base_lr: float,
        epoch_1b: int = 1,
        *,
        stem_lr_mult: float | None = None,
    ) -> list[dict]:
        """Build 2-group Adam params: group 0 = bridge+tail (lr_mult=1.0), group 1 = stem."""
        stem_params: list[nn.Parameter] = []
        bridge_tail_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("stem_net."):
                stem_params.append(param)
            else:
                bridge_tail_params.append(param)
        stem_mult = self.stem_lr_mult_for_epoch(epoch_1b, override=stem_lr_mult)
        groups: list[dict] = [
            {
                "params": bridge_tail_params,
                "lr": float(base_lr),
                "lr_mult": 1.0,
                "group_name": "bridge_tail",
            }
        ]
        if stem_params:
            groups.append(
                {
                    "params": stem_params,
                    "lr": float(base_lr) * stem_mult,
                    "lr_mult": stem_mult,
                    "group_name": "stem",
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
        """Update per-group learning rates according to override or two-phase stem schedule."""
        stem_mult = self.stem_lr_mult_for_epoch(epoch_1b, override=stem_lr_mult)
        for group in optimizer.param_groups:
            if group.get("group_name") == "stem":
                group["lr_mult"] = stem_mult
            mult = float(group.get("lr_mult", 1.0))
            group["lr"] = float(base_lr) * mult

    def _run_tail(
        self,
        rgb_mid: torch.Tensor,
        stem_feat: torch.Tensor,
        polish_strength: float | torch.Tensor | None = None,
        palette: torch.Tensor | None = None,
        global_palette: GlobalCanvasPalette | list[GlobalCanvasPalette | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_mid_in = rgb_mid.clamp(0.0, 1.0)
        resolved_strength = (
            self.default_polish_strength if polish_strength is None else polish_strength
        )
        s = self.tail_net._resolve_strength(resolved_strength, rgb_mid_in)

        if palette is None:
            cand_palette = extract_stage82_candidate_palette(
                rgb_mid_in.detach(),
                palette_size=self.tail_net.palette_size,
                global_palette=global_palette,
            )
        else:
            cand_palette = palette.to(device=rgb_mid_in.device, dtype=torch.float32).clamp(0.0, 1.0)
            if cand_palette.ndim == 2:
                cand_palette = cand_palette.unsqueeze(0).expand(rgb_mid_in.shape[0], -1, -1)

        barrier_map = torch.sigmoid(self.contour_head(stem_feat))
        barrier_strength = torch.tanh(self.barrier_scale)
        barrier_gate = (1.0 - barrier_strength * barrier_map).clamp(0.0, 1.5)

        feat = self.tail_net.stem(rgb_mid_in) + self.bridge_alpha * self.bridge_proj(stem_feat)
        for block in self.tail_net.blocks:
            block_out = block(feat)
            feat = feat + barrier_gate * (block_out - feat)
        feat = self.tail_net.fuse(feat)

        refined = self.tail_net.pointer_head(feat, rgb_mid_in, cand_palette)
        out = rgb_mid_in + s * (refined - rgb_mid_in)
        if not self.training:
            out = out.clamp(0.0, 1.0)
        return out, barrier_map

    def forward_train_aux(
        self,
        x: torch.Tensor,
        polish_strength: float | torch.Tensor | None = None,
        palette: torch.Tensor | None = None,
        global_palette: GlobalCanvasPalette | list[GlobalCanvasPalette | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning `(final_rgb, rgb_mid, barrier_map)` for joint Stage 8.3 training."""
        resolved_strength = (
            self.default_polish_strength if polish_strength is None else polish_strength
        )
        rgb_mid, stem_feat = self.stem_net.forward_with_features(
            x, polish_strength=resolved_strength
        )
        out, barrier_map = self._run_tail(
            rgb_mid,
            stem_feat,
            polish_strength=resolved_strength,
            palette=palette,
            global_palette=global_palette,
        )
        return out, rgb_mid, barrier_map

    def forward(
        self,
        x: torch.Tensor,
        polish_strength: float | torch.Tensor | None = None,
        palette: torch.Tensor | None = None,
        global_palette: GlobalCanvasPalette | list[GlobalCanvasPalette | None] | None = None,
    ) -> torch.Tensor:
        out, _, _ = self.forward_train_aux(
            x,
            polish_strength=polish_strength,
            palette=palette,
            global_palette=global_palette,
        )
        return out

    @torch.inference_mode()
    def infer_full_canvas(
        self,
        image: np.ndarray,
        *,
        window: int = 64,
        target: int = 16,
        device: str | torch.device = "cpu",
        batch_size: int = 16,
        polish_strength: float | None = None,
        stem_cache_mib: int | None = None,
    ) -> np.ndarray:
        """Reuse an exact, bounded subset of first-pass batches for this canvas only.

        Zero disables reuse. Auto spends at most a quarter of available CUDA memory
        (up to 2 GiB), or 128 MiB on CPU. Uncached batches use the original forward.
        """
        if batch_size < 1 or not 0 < target <= window:
            raise ValueError("Expected a positive batch size and 0 < target <= window")
        if stem_cache_mib is not None and stem_cache_mib < 0:
            raise ValueError("stem_cache_mib must be non-negative")
        device = torch.device(device)
        if stem_cache_mib is not None:
            budget = stem_cache_mib << 20
        elif device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            budget = min(free // 4, 2 << 30)
        else:
            budget = 128 << 20

        strength = (
            self.default_polish_strength if polish_strength is None else float(polish_strength)
        )
        try:
            return self._infer_canvas(image, window, target, device, batch_size, strength, budget)
        except torch.cuda.OutOfMemoryError:
            if not budget or device.type != "cuda":
                raise
        # Leave the exception scope before retrying so no traceback pins the cache.
        return self._infer_canvas(image, window, target, device, batch_size, strength, 0)

    def _infer_canvas(
        self,
        image: np.ndarray,
        window: int,
        target: int,
        device: torch.device,
        batch_size: int,
        strength: float,
        budget: int,
    ) -> np.ndarray:
        height, width = image.shape[:2]
        before = (window - target) // 2
        after = window - target - before
        padded = np.pad(
            image,
            ((before, after + (-height) % target), (before, after + (-width) % target), (0, 0)),
            mode="reflect",
        )
        tensor = torch.from_numpy(padded).permute(2, 0, 1).contiguous().float().div_(255.0)
        coords = [(y, x) for y in range(0, height, target) for x in range(0, width, target)]
        starts = range(0, len(coords), batch_size)
        centers = torch.empty(len(coords), 3, target, target, device="cpu")

        def tiles(start: int) -> torch.Tensor:
            batch = coords[start : start + batch_size]
            return torch.stack([tensor[:, y : y + window, x : x + window] for y, x in batch]).to(
                device
            )

        def write(start: int, rgb: torch.Tensor) -> None:
            # Transfer only the central pixels, never the 64x64 halo.
            center = rgb[:, :, before : before + target, before : before + target]
            centers[start : start + len(rgb)].copy_(center.contiguous())

        def assemble() -> np.ndarray:
            rows, cols = (height + target - 1) // target, (width + target - 1) // target
            canvas = (
                centers.view(rows, cols, 3, target, target)
                .permute(0, 3, 1, 4, 2)
                .reshape(rows * target, cols * target, 3)
            )
            return (canvas[:height, :width].clamp(0, 1).numpy() * 255).astype(np.uint8)

        # The tail needs the palette of the *entire* intermediate image. Keep
        # features in their native dtype and never change batch boundaries.
        cached: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for start in starts:
            mids, features = self.stem_net.forward_with_features(tiles(start), strength)
            write(start, mids)
            size = mids.nbytes + features.nbytes
            if size <= budget:
                cached[start] = (mids, features)
                budget -= size
            del mids, features

        global_pal = extract_global_canvas_palette(assemble())
        for start in starts:
            if start in cached:
                preds, _ = self._run_tail(
                    *cached.pop(start), polish_strength=strength, global_palette=global_pal
                )
            else:
                preds = self.forward(
                    tiles(start), polish_strength=strength, global_palette=global_pal
                )
            write(start, preds)
        return assemble()
