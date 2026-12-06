import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Full-resolution residual block without batch normalization to preserve exact pixel colors."""

    def __init__(self, channels: int, residual_scale: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.conv2(self.act(self.conv1(x)))
        return x + self.residual_scale * delta


class ResidualCNN(nn.Module):
    """
    Full-resolution residual restoration network for pixel art.

    Operates at 1x logical resolution (no stride-2 bottleneck or transposed convolutions)
    and predicts an additive correction `x + delta` without Sigmoid saturation.
    The RGB output head is zero-initialized so the model starts as an exact identity map.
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
        self.blocks = nn.Sequential(*(ResidualBlock(base_channels) for _ in range(num_blocks)))
        self.body_conv = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

        if head_type == "rgb":
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow = self.stem(x)
        features = shallow + self.body_conv(self.blocks(shallow))
        if self.head_type == "rgb":
            # Run the heavy conv trunk under AMP Tensor Cores when enabled, while keeping
            # the 3-channel residual head and skip sum in full float32 for sub-1/255 precision.
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                delta = self.head(features.float())
                out = x[:, : self.out_channels].float() + delta
            if not self.training:
                out = out.clamp(0.0, 1.0)
            return out
        return self.head(features)
