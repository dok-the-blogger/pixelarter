import pytest
import torch

from pixelarter.config import ModelConfig
from pixelarter.models import BaselineCNN, ResidualCNN, build_model


def test_baseline_cnn_rgb_forward():
    model = BaselineCNN(in_channels=3, base_channels=16, out_channels=3, head_type='rgb')
    x = torch.randn(2, 3, 32, 32)
    out = model(x)

    assert out.shape == (2, 3, 32, 32)
    # Since head_type is rgb, outputs should be mapped to [0, 1] through sigmoid
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_baseline_cnn_palette_classification_forward():
    model = BaselineCNN(in_channels=3, base_channels=16, out_channels=16, head_type='palette_classification')
    x = torch.randn(2, 3, 32, 32)
    out = model(x)

    # Check shape
    assert out.shape == (2, 16, 32, 32)


def test_baseline_cnn_invalid_head():
    with pytest.raises(ValueError):
        BaselineCNN(in_channels=3, base_channels=16, out_channels=3, head_type='unknown_head')


def test_residual_cnn_starts_as_exact_identity_on_clean_inputs():
    model = ResidualCNN(in_channels=3, base_channels=16, out_channels=3, num_blocks=4, head_type='rgb')
    model.eval()
    # Includes pure black, pure white, and 1px checkerboard dithering.
    x = torch.zeros(1, 3, 32, 32)
    x[:, :, 0::2, 0::2] = 1.0
    x[:, 0, 16, 16] = 0.72
    out = model(x)
    assert out.shape == x.shape
    torch.testing.assert_close(out, x, atol=0.0, rtol=0.0)


def test_residual_cnn_palette_and_factory():
    pal_model = ResidualCNN(in_channels=3, base_channels=16, out_channels=12, num_blocks=2, head_type='palette_classification')
    x = torch.randn(2, 3, 32, 32)
    assert pal_model(x).shape == (2, 12, 32, 32)

    assert isinstance(build_model(ModelConfig(name='baseline_cnn')), BaselineCNN)
    assert isinstance(build_model(ModelConfig(name='baseline_unet')), BaselineCNN)
    res = build_model(ModelConfig(name='residual_cnn', base_channels=16, num_blocks=3))
    assert isinstance(res, ResidualCNN)
    assert res.num_blocks == 3

    with pytest.raises(ValueError, match='Unknown model name'):
        ModelConfig(name='nonexistent_net')
