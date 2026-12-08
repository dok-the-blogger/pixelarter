import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedResidualBlock(nn.Module):
    """
    Dense 3x3 full-resolution residual block with a centered multi-scale context gate.

    Preserves the full cross-channel 3x3 spatial precision of ResidualBlock on the main
    signal trunk while modulating it with a bounded 2*sigmoid gate driven by 7x7 (DCT) and
    dilated 13x13 (cross-MCU) depthwise context. Zero-initializing gate_expand ensures the
    gate starts at 1.0 everywhere so early training behaves identically to ResidualCNN
    without wide-kernel additive smear on clean 1px details.
    """

    def __init__(self, channels: int, residual_scale: float = 0.1):
        super().__init__()
        mid_gate = max(8, channels // 4)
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
        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv1(x))
        trunk = self.conv2(h)
        ctx = F.gelu(self.dw_block(h) + self.dw_mcu(h))
        gate = 2.0 * torch.sigmoid(self.gate_expand(F.gelu(self.gate_reduce(ctx))))
        return x + self.residual_scale * (trunk * gate)


class GatedResidualCNN(nn.Module):
    """
    Stage 5 full-resolution gated residual network for 1x and quasi-pixel-art restoration.

    Combines a sharp hierarchical 3x3 trunk (no raw early-block bypass into the head) with
    bounded multi-scale spatial gating so flat surfaces settle cleanly while coherent
    low-contrast 1px shading strokes survive palette quantization.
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
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*(GatedResidualBlock(base_channels) for _ in range(num_blocks)))
        self.body_conv = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

        if head_type == "rgb":
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow = self.stem(x)
        features = shallow + self.body_conv(self.blocks(shallow))
        if self.head_type == "rgb":
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                delta = self.head(features.float())
                out = x[:, : self.out_channels].float() + delta
            if not self.training:
                out = out.clamp(0.0, 1.0)
            return out
        return self.head(features)
