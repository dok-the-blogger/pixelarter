import sys

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from pixelarter import cli
from pixelarter.formats.pixelart import load_pixelart
from pixelarter.inference.grid import sample_grid
from pixelarter.inference.pipeline import run_tiled_inference
from pixelarter.inference.restoration import restore_image, save_restoration
from pixelarter.models.residual import ResidualCNN
from pixelarter.view.render import render_preview


def test_default_is_observed_euclidean_medoid_and_mean_is_explicit():
    # The per-channel median is (100,100,0). The observed pixel nearest the
    # arithmetic mean is (100,50,0). Neither minimizes summed RGB distances.
    pairs = [(150, 150), (0, 100), (200, 100), (50, 100), (150, 100),
             (100, 0), (50, 100), (100, 50), (0, 0)]
    image = Image.fromarray(np.uint8([(*pair, 0) for pair in pairs]).reshape(3, 3, 3))
    sampled, palette_source = sample_grid(image, 3)
    assert sampled.getpixel((0, 0)) == (50, 100, 0, 255)
    assert palette_source.getpixel((0, 0)) == (89, 78, 0, 255)
    mean, same_source = sample_grid(image, 3, "mean")
    assert mean.tobytes() == same_source.tobytes() == palette_source.tobytes()


def test_tie_prefers_center_then_raster_order_on_a_partial_cell():
    data = np.array([[10, 200, 10, 200, 30]], dtype=np.uint8)
    image = Image.fromarray(data).convert("RGB")
    reduced, _ = sample_grid(image, 4)
    assert reduced.size == (2, 1)
    assert reduced.getpixel((0, 0)) == (200, 200, 200, 255)
    assert reduced.getpixel((1, 0)) == (30, 30, 30, 255)


@pytest.mark.parametrize("method", ["medoid", "mean"])
def test_alpha_coverage_excludes_hidden_rgb_and_uses_real_edge_cells(method):
    rgba = np.zeros((3, 5, 4), dtype=np.uint8)
    rgba[:] = (0, 255, 0, 0)
    rgba[:2, 0] = (240, 4, 2, 255)
    rgba[2, 4] = (5, 8, 120, 128)
    image = Image.fromarray(rgba)
    art = restore_image(image, lambda rgb: rgb, cell_size=2, cell_method=method)
    assert art.transparent_index is not None
    assert "#00ff00" not in art.palette
    expected = np.zeros((2, 3, 4), dtype=np.uint8)
    expected[0, 0] = (240, 4, 2, 255)
    expected[1, 2] = (5, 8, 120, 255)
    np.testing.assert_array_equal(render_preview(art, scale=1), expected)


def test_transparent_canvas_and_native_grid():
    transparent = Image.new("RGBA", (2, 3), (123, 32, 40, 0))
    art = restore_image(transparent, lambda _: pytest.fail("no visible cells"), colors=1)
    assert art.transparent_index == 0
    assert art.indices.shape == (3, 2)
    assert not np.asarray(render_preview(art, scale=1)).any()
    with pytest.raises(ValueError, match="positive integer"):
        sample_grid(transparent, 0)
    with pytest.raises(ValueError, match="Unknown cell method"):
        sample_grid(transparent, 1, "median")


def test_adaptive_palette_is_shared_by_both_methods():
    rng = np.random.default_rng(997)
    image = Image.fromarray(rng.integers(0, 256, (15, 18, 3), dtype=np.uint8))
    default = restore_image(image, lambda rgb: rgb, cell_size=3, colors=4)
    mean = restore_image(image, lambda rgb: rgb, cell_size=3, colors=4, cell_method="mean")
    assert len(default.palette) == 4
    assert default.palette == mean.palette


def test_raw_inference_can_use_the_same_default_grid_sampler(tmp_path):
    values = np.array([[0, 255, 255, 0, 0, 0]] * 3, dtype=np.uint8)
    source, output = tmp_path / "input.png", tmp_path / "output.png"
    Image.fromarray(values).convert("RGB").save(source)
    run_tiled_inference(torch.nn.Identity(), str(source), str(output), 8, 4, cell_size=3)
    with Image.open(output) as result:
        assert result.size == (2, 1)
        assert result.getpixel((0, 0)) == (255, 255, 255)


def test_cli_default_and_override_with_real_checkpoint(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "dataset": {"data_dir": ".", "input_size": 8, "target_size": 4},
        "model": {"name": "residual_cnn", "base_channels": 2, "num_blocks": 1},
    }))
    checkpoint = tmp_path / "weights.pth"
    # The zero-initialized residual head gives a real identity RGB checkpoint.
    model = ResidualCNN(base_channels=2, num_blocks=1)
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    source = tmp_path / "input.png"
    data = np.array([[0, 255, 255, 0, 0, 0, 255, 255, 255, 170, 170, 170]] * 3, dtype=np.uint8)
    Image.fromarray(data).convert("RGB").save(source)

    def run(output, *options):
        monkeypatch.setattr(sys, "argv", [
            "pixelarter", "restore", str(source), "-o", str(output), "--config", str(config),
            "--checkpoint", str(checkpoint), "--device", "cpu", "--cell-size", "3", *options,
        ])
        cli.main()

    output = tmp_path / "default.png"
    run(output)
    with Image.open(output) as png:
        assert png.mode == "P" and png.size == (4, 1)
        default = np.array(png.convert("RGBA"))
    assert default[0, 0].tolist() == [255, 255, 255, 255]
    native = tmp_path / "explicit.pixelart"
    run(native, "--cell-method", "medoid")
    explicit = load_pixelart(str(native))
    assert explicit.metadata["cell_method"] == "medoid"
    np.testing.assert_array_equal(render_preview(explicit, scale=1), default)
    save_restoration(explicit, output)
    with Image.open(output) as reencoded:
        np.testing.assert_array_equal(reencoded.convert("RGBA"), default)
    run(native, "--cell-method", "mean")
    mean = load_pixelart(str(native))
    assert mean.palette == explicit.palette
    assert render_preview(mean).getpixel((0, 0)) == (170, 170, 170, 255)
