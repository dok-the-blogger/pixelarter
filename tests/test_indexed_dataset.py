import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader

from pixelarter.config import DatasetConfig, DegradationConfig
from pixelarter.data.dataset import IndexedPixelartDataset, PixelartDataset, collate_indexed_patches
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.palette.registry import get_builtin_palette

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def write_work(directory, rows, colors, transparent=None):
    work = PixelArtImage(rows.shape[1], rows.shape[0], "embedded", None, colors, transparent, rows)
    save_pixelart(work, str(directory / "work.pixelart"))


def dataset(directory, **sizes):
    return IndexedPixelartDataset(
        DatasetConfig(str(directory), epoch_length=1, **sizes), DegradationConfig(enabled=False)
    )


def test_center_uses_original_indices_and_full_palette(tmp_path, monkeypatch):
    rows = np.arange(37 * 41).reshape(37, 41) % 4
    # Entries 0 and 2 look identical. Entry 1 is transparent despite its nonblack RGB.
    colors = ["#112233", "#ff00ff", "#112233", "#000000", "#abcdef"]
    write_work(tmp_path, rows, colors, transparent=1)
    monkeypatch.setattr("pixelarter.data.indexed.randint", lambda low, high: high)
    data = dataset(tmp_path)
    sample = data[0]
    with pytest.raises(IndexError):
        data[len(data)]

    palette = (
        torch.tensor(
            [[17, 34, 51], [255, 0, 255], [17, 34, 51], [0, 0, 0], [171, 205, 239]]
        ).float()
        / 255
    )
    labels = torch.from_numpy(rows[-16:, -16:])
    torch.testing.assert_close(sample["palette"], palette)
    torch.testing.assert_close(sample["target_indices"], labels)
    torch.testing.assert_close(sample["transparent_mask"], labels == 1)
    assert sample["transparent_index"].item() == 1
    assert sample["valid_mask"].all()
    rgb = palette[labels]
    rgb[labels == 1] = 0
    torch.testing.assert_close(sample["target_rgb"], rgb.permute(2, 0, 1))
    assert sample["input_rgb"].shape == (3, 32, 32)
    torch.testing.assert_close(sample["input_rgb"][:, 8:24, 8:24], sample["target_rgb"])
    torch.testing.assert_close(sample["input_rgb"][:, 0, 0], palette[rows[-24, -24]])
    assert not sample["input_rgb"][:, 24:, :].any()


@pytest.mark.parametrize("transparent", [None, 0])
def test_tiny_works_keep_their_logical_scale(tmp_path, transparent):
    rows = np.array([[0, 1, 0]])
    write_work(tmp_path, rows, ["#123456", "#ff00ff"], transparent)
    sample = dataset(tmp_path, input_size=8, target_size=5)[0]
    valid = torch.zeros(5, 5, dtype=torch.bool)
    valid[2, 1:4] = True
    torch.testing.assert_close(sample["valid_mask"], valid)
    assert sample["target_indices"][valid].tolist() == [0, 1, 0]
    expected = torch.zeros(5, 5, dtype=torch.long)
    if transparent is None:
        expected[:, 2] = 1  # Padding repeats the nearest opaque edge.
    else:
        expected[2, 2] = 1
    torch.testing.assert_close(sample["target_indices"], expected)
    assert sample["transparent_index"].item() == (-1 if transparent is None else transparent)
    mask = sample["target_indices"] == (0 if transparent == 0 else -1)
    torch.testing.assert_close(sample["transparent_mask"], mask)
    torch.testing.assert_close(sample["input_rgb"][:, 1:6, 1:6], sample["target_rgb"])


def test_batch_keeps_independent_palettes(tmp_path):
    short_dir = tmp_path / "short"
    short_dir.mkdir()
    shutil.copy(EXAMPLES / "small_embedded.pixelart", short_dir / "image.PIXELART")
    builtin_dir = tmp_path / "builtin"
    builtin_dir.mkdir()
    shutil.copy(EXAMPLES / "small_builtin.pixelart", builtin_dir / "image.pixelart")
    data = ConcatDataset([dataset(short_dir), dataset(builtin_dir)])
    batch = next(iter(DataLoader(data, batch_size=2, collate_fn=collate_indexed_patches)))

    assert batch["input_rgb"].shape == (2, 3, 32, 32)
    assert batch["target_rgb"].shape == (2, 3, 16, 16)
    assert batch["target_indices"].dtype == torch.int64
    assert batch["transparent_mask"].dtype == batch["valid_mask"].dtype == torch.bool
    assert batch["transparent_index"].tolist() == [0, -1]
    assert batch["palette"].shape == (2, 16, 3)
    assert batch["palette_mask"].tolist() == [[True] * 3 + [False] * 13, [True] * 16]
    torch.testing.assert_close(batch["palette"][0, 1], torch.tensor([1.0, 0.0, 0.0]))
    palette = (
        torch.tensor([list(bytes.fromhex(c[1:])) for c in get_builtin_palette("pxa-16-v1")]).float()
        / 255
    )
    torch.testing.assert_close(batch["palette"][1], palette)
    for i in range(2):
        labels = batch["target_indices"][i]
        assert batch["palette_mask"][i][labels].all()
        rgb = batch["palette"][i][labels]
        rgb[batch["transparent_mask"][i]] = 0
        torch.testing.assert_close(batch["target_rgb"][i], rgb.permute(2, 0, 1))


def test_degradation_only_changes_context(tmp_path):
    rows = np.indices((16, 16)).sum(0) % 2
    write_work(tmp_path, rows, ["#eeeeee", "#001122"], transparent=1)
    clean = dataset(tmp_path)[0]
    noisy = IndexedPixelartDataset(
        DatasetConfig(str(tmp_path)),
        DegradationConfig(
            scale_range=(2, 2),
            noise_var_range=(0, 0),
            color_jitter_strength=0,
            jpeg_prob=0,
            shift_prob=0,
            blur_prob=0,
        ),
    )[0]
    assert not torch.equal(noisy["input_rgb"], clean["input_rgb"])
    assert noisy["input_rgb"].dtype == torch.float32
    assert 0 <= noisy["input_rgb"].min() <= noisy["input_rgb"].max() <= 1
    for key in clean.keys() - {"input_rgb"}:
        torch.testing.assert_close(noisy[key], clean[key])


def test_baseline_reads_canonical_work_even_with_png_preview(tmp_path):
    nested = tmp_path / "works"
    nested.mkdir()
    write_work(nested, np.zeros((16, 16), dtype=int), ["#00ff00"])
    Image.new("RGB", (32, 32), "red").save(nested / "work.preview.png")
    for source_format in ("auto", "pixelart", "raster"):
        data = PixelartDataset(
            DatasetConfig(str(tmp_path), source_format=source_format),
            DegradationConfig(enabled=False),
        )
        x, y = data[0]
        color = [1.0, 0.0, 0.0] if source_format == "raster" else [0.0, 1.0, 0.0]
        torch.testing.assert_close(y, torch.tensor(color)[:, None, None].expand(3, 16, 16))
        torch.testing.assert_close(x[:, 8:24, 8:24], y)


def test_missing_or_invalid_canonical_work_fails(tmp_path):
    with pytest.raises(ValueError, match="No .pixelart works"):
        PixelartDataset(DatasetConfig(str(tmp_path), source_format="pixelart"), DegradationConfig())
    with pytest.raises(ValueError, match="target_size"):
        dataset(tmp_path, input_size=8, target_size=16)
    base = json.loads((EXAMPLES / "small_builtin.pixelart").read_text())
    for field, value in [
        ("rows", [[-1] * 3] * 3),
        ("rows", [[16] * 3] * 3),
        ("transparent_index", 16),
    ]:
        (tmp_path / "bad.pixelart").write_text(json.dumps({**base, field: value}))
        with pytest.raises(ValueError, match="bad.pixelart"):
            dataset(tmp_path)[0]
