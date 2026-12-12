"""Stage 6/7 PolishedGatedCNN: frozen Stage 5 base + controllable s in [0, 1] craft polish branch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def is_polish_param_name(name: str) -> bool:
    """Return True if a state_dict key belongs to the trainable Stage 6/7 polish pathway."""
    return "polish_" in name


def _validate_param_group(
    provided_keys: set[str],
    expected_keys: set[str],
    src_state: dict[str, torch.Tensor],
    dst_state: dict[str, torch.Tensor],
    *,
    kind: str,
    header: str,
) -> None:
    missing = sorted(expected_keys - provided_keys)
    unexpected = sorted(provided_keys - expected_keys)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append(f"missing {kind} keys ({len(missing)}): {missing[:5]}")
        if unexpected:
            details.append(f"unexpected {kind} keys ({len(unexpected)}): {unexpected[:5]}")
        raise ValueError(f"{header}: " + "; ".join(details))

    for key in expected_keys:
        src = src_state[key]
        dst = dst_state[key]
        if tuple(src.shape) != tuple(dst.shape):
            raise ValueError(
                f"Shape mismatch on {kind} parameter {key!r}: "
                f"checkpoint {tuple(src.shape)} != model {tuple(dst.shape)}"
            )


class PolishedGatedResidualBlock(nn.Module):
    """GatedResidualBlock augmented with a zero-initialized structural polish adapter.

    Keeps identical attribute names for the Stage 5 base layers (`conv1`, `conv2`, `dw_block`,
    `dw_mcu`, `gate_reduce`, `gate_expand`) so Stage 5 weights load 1-to-1, while adding a
    parallel multi-scale polish bottleneck (`polish_conv1`, `polish_ctx`, `polish_conv2`) scaled
    by `s in [0, 1]`. At `s = 0` (or at epoch 0 before step 1 due to zero-init `polish_conv2`),
    the block output matches Stage 5 verbatim.
    """

    def __init__(
        self,
        channels: int,
        polish_channels: int | None = None,
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        mid_gate = max(8, channels // 4)
        p_ch = polish_channels if polish_channels is not None else max(16, channels // 2)

        # Stage 5 base trunk & multi-scale context gate (exact key parity with GatedResidualBlock)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        self.dw_block = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.dw_mcu = nn.Conv2d(
            channels, channels, kernel_size=5, padding=6, dilation=3, groups=channels
        )
        self.gate_reduce = nn.Conv2d(channels, mid_gate, kernel_size=1)
        self.gate_expand = nn.Conv2d(mid_gate, channels, kernel_size=1)
        nn.init.zeros_(self.gate_expand.weight)
        nn.init.zeros_(self.gate_expand.bias)

        # Stage 6/7 parallel craft-polishing adapter (zero-initialized output projection)
        self.polish_conv1 = nn.Conv2d(channels, p_ch, kernel_size=3, padding=1)
        self.polish_ctx = nn.Conv2d(channels, p_ch, kernel_size=1)
        self.polish_conv2 = nn.Conv2d(p_ch, channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.polish_conv2.weight)
        nn.init.zeros_(self.polish_conv2.bias)

        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor, s: float | torch.Tensor = 1.0) -> torch.Tensor:
        h = self.act(self.conv1(x))
        trunk = self.conv2(h)
        ctx = F.gelu(self.dw_block(h) + self.dw_mcu(h))
        gate = 2.0 * torch.sigmoid(self.gate_expand(F.gelu(self.gate_reduce(ctx))))
        base_update = trunk * gate
        if isinstance(s, (int, float)) and s == 0.0:
            return x + self.residual_scale * base_update
        p = F.gelu(self.polish_conv1(x) + self.polish_ctx(ctx))
        polish_update = self.polish_conv2(p)
        return x + self.residual_scale * (base_update + s * polish_update)


class PolishedGatedCNN(nn.Module):
    """Controllable pseudo-pixel-art polisher built over frozen Stage 5 weights.

    At `polish_strength = 0.0`, all `polish_*` terms vanish and the model reproduces Stage 5
    (`GatedResidualCNN`) bit-for-bit. At `polish_strength = 1.0`, the parallel `polish_stem`,
    16 context-coupled `PolishedGatedResidualBlock` adapters, `polish_body_conv`, and
    `polish_head` actively repair sharp discrete pseudo-pixel-art flaws (anisotropic contour
    attractors, near-tone flat dust, L-doubles, jaggies, cluster encroachments, muddy banding,
    broken dithering) while preserving 0 Concat nodes for native WebGPU execution.
    """

    supports_polish_strength: bool = True

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        out_channels: int = 3,
        num_blocks: int = 6,
        head_type: str = "rgb",
        default_polish_strength: float = 1.0,
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        if head_type not in ("rgb", "palette_classification"):
            raise ValueError(f"Unknown head_type: {head_type}")
        if head_type == "rgb" and in_channels < out_channels:
            raise ValueError(
                f"RGB residual mode requires in_channels >= out_channels, "
                f"got {in_channels} < {out_channels}"
            )

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.head_type = head_type
        self.default_polish_strength = float(default_polish_strength)
        polish_channels = max(16, base_channels // 2)

        # Stage 5 base architecture (identical parameter keys to GatedResidualCNN)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [PolishedGatedResidualBlock(base_channels, polish_channels) for _ in range(num_blocks)]
        )
        self.body_conv = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

        if head_type == "rgb":
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        # Stage 6/7 parallel polish stem, body projection, and residual RGB head (zero-init outputs)
        polish_stem_out = nn.Conv2d(polish_channels, base_channels, kernel_size=1)
        nn.init.zeros_(polish_stem_out.weight)
        nn.init.zeros_(polish_stem_out.bias)
        self.polish_stem = nn.Sequential(
            nn.Conv2d(in_channels, polish_channels, kernel_size=3, padding=1),
            nn.GELU(),
            polish_stem_out,
        )

        self.polish_body_conv = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.polish_body_conv.weight)
        nn.init.zeros_(self.polish_body_conv.bias)

        self.polish_head = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.polish_head.weight)
        nn.init.zeros_(self.polish_head.bias)

    def freeze_base(self) -> None:
        """Freeze all Stage 5 base parameters and enable gradients solely on polish_* adapters."""
        for name, param in self.named_parameters():
            param.requires_grad_(is_polish_param_name(name))

    def load_base_state_dict(
        self,
        base_state: dict[str, torch.Tensor],
        *,
        freeze: bool = True,
    ) -> None:
        """Load Stage 5 GatedResidualCNN or Stage 6 PolishedGatedCNN weights and freeze base."""
        own_state = self.state_dict()
        expected_base = {k for k in own_state if not is_polish_param_name(k)}
        expected_polish = {k for k in own_state if is_polish_param_name(k)}
        provided_base = {k for k in base_state if not is_polish_param_name(k)}
        provided_polish = {k for k in base_state if is_polish_param_name(k)}

        _validate_param_group(
            provided_base,
            expected_base,
            base_state,
            own_state,
            kind="base",
            header="Incompatible Stage 5 base checkpoint for PolishedGatedCNN",
        )
        carry_polish = bool(provided_polish)
        if carry_polish:
            _validate_param_group(
                provided_polish,
                expected_polish,
                base_state,
                own_state,
                kind="polish",
                header="Incompatible PolishedGatedCNN checkpoint for warm-start",
            )

        merged = {
            k: base_state[k] if (k in expected_base or carry_polish) else v
            for k, v in own_state.items()
        }
        self.load_state_dict(merged, strict=True)
        if freeze:
            self.freeze_base()

    def _format_strength(
        self,
        x: torch.Tensor,
        polish_strength: float | torch.Tensor | None,
    ) -> tuple[float | torch.Tensor, float | torch.Tensor]:
        if polish_strength is None:
            s_val = float(self.default_polish_strength)
            return s_val, s_val
        if isinstance(polish_strength, (int, float)):
            s_val = float(polish_strength)
            return s_val, s_val
        s_tensor = polish_strength.to(device=x.device)
        if s_tensor.ndim == 0:
            s_tensor = s_tensor.reshape(1, 1, 1, 1)
        elif s_tensor.ndim == 1:
            s_tensor = s_tensor.reshape(-1, 1, 1, 1)
        elif s_tensor.ndim != 4:
            s_tensor = s_tensor.reshape(-1, 1, 1, 1)
        return s_tensor.to(dtype=x.dtype), s_tensor.to(dtype=torch.float32)

    def forward_with_features(
        self,
        x: torch.Tensor,
        polish_strength: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_feat, s_f32 = self._format_strength(x, polish_strength)
        zero_fast = isinstance(s_feat, float) and s_feat == 0.0

        base_shallow = self.stem(x)
        shallow = base_shallow if zero_fast else base_shallow + s_feat * self.polish_stem(x)

        h = shallow
        for block in self.blocks:
            h = block(h, s_feat)

        features = shallow + self.body_conv(h)
        if not zero_fast:
            features = features + s_feat * self.polish_body_conv(h)

        if self.head_type == "rgb":
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                feat_f32 = features.float()
                delta = self.head(feat_f32)
                if not zero_fast:
                    delta = delta + s_f32 * self.polish_head(feat_f32)
                out = x[:, : self.out_channels].float() + delta
            if not self.training:
                out = out.clamp(0.0, 1.0)
            return out, features
        out = self.head(features)
        if not zero_fast:
            out = out + s_feat * self.polish_head(features)
        return out, features

    def forward(
        self,
        x: torch.Tensor,
        polish_strength: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        out, _ = self.forward_with_features(x, polish_strength=polish_strength)
        return out
