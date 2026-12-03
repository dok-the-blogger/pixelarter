import io
import random

import pytest
from PIL import Image, ImageFilter

from pixelarter.config import DatasetConfig, DegradationConfig
from pixelarter.data.dataset import PixelartDataset
from pixelarter.data.degradations import DegradationPipeline


def test_degradation_pipeline():
    cfg = DegradationConfig(
        enabled=True,
        scale_range=(1.5, 2.5),
        blur_prob=1.0, # force blur
        jpeg_prob=1.0, # force jpeg
        shift_prob=1.0, # force shift
        noise_var_range=(0.01, 0.02)
    )

    pipeline = DegradationPipeline(cfg)

    img = Image.new("RGB", (64, 64), color="blue")
    degraded = pipeline.apply(img)

    assert degraded.size == (64, 64)
    assert degraded.mode == "RGB"

def test_dataset(tmp_path):
    img_dir = tmp_path / "data"
    img_dir.mkdir()

    # Create a mock image
    img = Image.new("RGB", (128, 128), color="red")
    img.save(img_dir / "test.png")

    config = type('obj', (object,), {
        'dataset': DatasetConfig(
            data_dir=str(img_dir),
            input_size=32,
            target_size=16,
            epoch_length=5
        ),
        'degradation': DegradationConfig(enabled=False)
    })

    dataset = PixelartDataset(config.dataset, config.degradation)

    assert len(dataset) == 5

    input_patch, target_patch = dataset[0]

    assert input_patch.shape == (3, 32, 32)
    assert target_patch.shape == (3, 16, 16)


@pytest.mark.parametrize(
    ("draw", "kind"),
    [(0.0, "clean"), (0.2499, "clean"), (0.25, "blur"), (0.3749, "blur"),
     (0.375, "jpeg"), (0.4999, "jpeg"), (0.5, "baseline"), (0.9999, "baseline")],
)
def test_clean_weak_mix_selects_one_branch(monkeypatch, draw, kind):
    image = Image.new("RGB", (32, 32))
    image.putdata([((i * 55) % 256, (i * 31) % 256, (i * 79) % 256) for i in range(1024)])
    pipe = DegradationPipeline(DegradationConfig(profile="clean_weak_mix"))
    monkeypatch.setattr(random, "random", lambda: draw)
    original_pipeline_output = Image.new("RGB", image.size, "red")
    monkeypatch.setattr(pipe, "_baseline", lambda _: original_pipeline_output)
    output = pipe.apply(image)
    if kind == "clean":
        assert output is image
    elif kind == "blur":
        assert output.tobytes() == image.filter(ImageFilter.GaussianBlur(0.5)).tobytes()
    elif kind == "jpeg":
        with io.BytesIO() as data:
            image.save(data, format="JPEG", quality=95, subsampling=0)
            data.seek(0)
            assert output.tobytes() == Image.open(data).convert("RGB").tobytes()
    else:
        assert output is original_pipeline_output


def test_baseline_and_disabled_mix_do_not_draw_a_profile(monkeypatch):
    image = Image.new("RGB", (8, 8))
    monkeypatch.setattr(random, "random", lambda: pytest.fail("unexpected profile draw"))
    baseline = DegradationPipeline(DegradationConfig())
    monkeypatch.setattr(baseline, "_baseline", lambda img: img)
    assert baseline.apply(image) is image
    assert DegradationPipeline(DegradationConfig(profile="clean_weak_mix", enabled=False)).apply(image) is image
    with pytest.raises(ValueError, match="degradation profile"):
        DegradationConfig(profile="typo")


@pytest.mark.parametrize(
    ("draw", "branch"),
    [(0.0, "clean"), (0.1999, "clean"), (0.20, "blur"), (0.4499, "blur"),
     (0.45, "rescale"), (0.6999, "rescale"), (0.70, "jpeg"), (0.8999, "jpeg"),
     (0.90, "compound"), (0.9999, "compound")],
)
def test_restoration_v1_selects_expected_branch(monkeypatch, draw, branch):
    image = Image.new("RGB", (32, 32))
    image.putdata([((i * 55) % 256, (i * 31) % 256, (i * 79) % 256) for i in range(1024)])
    pipe = DegradationPipeline(DegradationConfig(profile="restoration_v1"))
    draws = iter([draw, 0.25, 0.25, 0.25])
    monkeypatch.setattr(random, "random", lambda: next(draws, 0.25))
    output = pipe.apply(image)
    assert output.size == image.size
    assert output.mode == "RGB"
    if branch == "clean":
        assert output is image
    else:
        assert output.tobytes() != image.tobytes()


def test_restoration_v1_preserves_flat_color_without_hue_shift():
    # Solid patch under blur/rescale/jpeg branches must not suffer hue rotation.
    solid = Image.new("RGB", (32, 32), (136, 112, 216))
    pipe = DegradationPipeline(DegradationConfig(profile="restoration_v1"))
    random.seed(7)
    for _ in range(25):
        out = pipe.apply(solid.copy())
        r, g, b = out.getpixel((16, 16))
        assert abs(r - 136) <= 12
        assert abs(g - 112) <= 12
        assert abs(b - 216) <= 12
