import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextResidualBlock(nn.Module):
    """
    Multi-scale spatial & channel-gated residual block without variance-dividing normalization.

    Combines 1px-sharp (3x3), 8x8-DCT-block (7x7), and cross-MCU (dilated 5x5, 13x13 span)
    depthwise context with translation-equivariant 17x17 local channel calibration and a
    bounded multiplicative sigmoid (GLU) spatial gate to suppress JPEG ringing/chroma bleed
    without quadratic depth blow-up while preserving exact discrete palette levels.
    """

    def __init__(self, channels: int, layer_scale_init: float = 0.2):
        super().__init__()
        mid_ca = max(8, channels // 4)
        self.pw_in = nn.Conv2d(channels, channels, kernel_size=1)
        self.dw_local = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.dw_block = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.dw_mcu = nn.Conv2d(
            channels, channels, kernel_size=5, padding=6, dilation=3, groups=channels
        )
        self.ca_reduce = nn.Conv2d(channels, mid_ca, kernel_size=1)
        self.ca_expand = nn.Conv2d(mid_ca, channels, kernel_size=1)
        nn.init.zeros_(self.ca_expand.weight)
        nn.init.zeros_(self.ca_expand.bias)
        self.pw_ctx = nn.Conv2d(channels, channels, kernel_size=1)
        self.gamma_ctx = nn.Parameter(torch.full((1, channels, 1, 1), layer_scale_init))

        self.conv_gate = nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1)
        self.pw_ffn = nn.Conv2d(channels, channels, kernel_size=1)
        self.gamma_ffn = nn.Parameter(torch.full((1, channels, 1, 1), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = F.gelu(self.pw_in(x))
        ms = F.gelu(self.dw_local(u) + self.dw_block(u) + self.dw_mcu(u))
        pooled = F.avg_pool2d(ms, kernel_size=17, stride=1, padding=8, count_include_pad=False)
        ca = 2.0 * torch.sigmoid(self.ca_expand(F.gelu(self.ca_reduce(pooled))))
        h = x + self.gamma_ctx * self.pw_ctx(ms * ca)

        val, gate = self.conv_gate(h).chunk(2, dim=1)
        y = self.pw_ffn(val * torch.sigmoid(gate))
        return h + self.gamma_ffn * y


class ContextResidualCNN(nn.Module):
    """
    Full-resolution block-context gated residual network for 1x pixel-art restoration.

    Fuses features from all intermediate depths via 1x1 global feature fusion so early
    1px-localization layers and deep 8x8/16x16 JPEG-deblocking layers jointly feed the
    zero-initialized full-float32 RGB residual head.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        out_channels: int = 3,
        num_blocks: int = 6,
        head_type: str = "rgb",
    ):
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

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [ContextResidualBlock(base_channels) for _ in range(num_blocks)]
        )
        self.fusion = nn.Conv2d(base_channels * num_blocks, base_channels, kernel_size=1)
        self.body_conv = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

        if head_type == "rgb":
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow = self.stem(x)
        h = shallow
        taps: list[torch.Tensor] = []
        for block in self.blocks:
            h = block(h)
            taps.append(h)
        fused = self.fusion(torch.cat(taps, dim=1))
        features = shallow + self.body_conv(fused)
        if self.head_type == "rgb":
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                delta = self.head(features.float())
                out = x[:, : self.out_channels].float() + delta
            if not self.training:
                out = out.clamp(0.0, 1.0)
            return out
        return self.head(features)
