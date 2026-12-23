import json
import os
import pickle
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader

from pixelarter.config import DatasetConfig, DegradationConfig
from pixelarter.data.dataset import IndexedPixelartDataset, PixelartDataset, collate_indexed_patches
from pixelarter.formats.pixelart import load_pixelart, save_pixelart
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


@pytest.mark.parametrize(("cache_mib", "decodes"), [(0, 3), (1, 1)])
def test_cache_reuses_work_and_keeps_draws_independent(tmp_path, monkeypatch, cache_mib, decodes):
    rows = np.indices((24, 24)).sum(axis=0) % 3
    write_work(tmp_path, rows, ["#002040", "#ffaa11", "#000000"], transparent=2)
    data = dataset(tmp_path, pixelart_cache_mib=cache_mib)
    origins = iter([0, 0, 4, 0, 0, 0])
    monkeypatch.setattr("pixelarter.data.indexed.randint", lambda low, high: next(origins))
    with patch("pixelarter.data.indexed.load_pixelart", wraps=load_pixelart) as decode:
        first = data[0]
        expected = {key: tensor.clone() for key, tensor in first.items()}
        for tensor in first.values():
            tensor.zero_()
        second = data[0]
        third = data[0]
    assert not torch.equal(second["target_indices"], expected["target_indices"])
    for key in expected:
        assert torch.equal(third[key], expected[key])
    assert decode.call_count == decodes


def test_cache_evicts_by_bytes_and_recency_and_skips_oversized_works(tmp_path, monkeypatch):
    for name, side in [("a", 600), ("b", 600), ("c", 600), ("large", 1024)]:
        write_work(tmp_path, np.zeros((side, side), dtype=np.int32), ["#123456"])
        (tmp_path / "work.pixelart").rename(tmp_path / f"{name}.pixelart")
    data = dataset(tmp_path, pixelart_cache_mib=1)
    # Two 600x600 uint8 grids fit together (720 KB < 1 MiB). The 1024x1024 grid exceeds 1 MiB.
    names = ["a", "b", "a", "large", "large", "c", "a", "b", "a"]
    paths = iter(tmp_path / f"{name}.pixelart" for name in names)
    monkeypatch.setattr("pixelarter.data.indexed.choice", lambda choices: next(paths))
    with patch("pixelarter.data.indexed.load_pixelart", wraps=load_pixelart) as decode:
        for _ in names:
            data[0]
    assert [Path(call.args[0]).stem for call in decode.call_args_list] == [
        "a", "b", "large", "large", "c", "b"
    ]


def test_cache_detects_replaced_invalid_and_removed_files(tmp_path):
    write_work(tmp_path, np.zeros((16, 16), dtype=int), ["#000000"])
    path = tmp_path / "work.pixelart"
    data = dataset(tmp_path)
    assert not data[0]["palette"].any()
    stat = path.stat()
    work = load_pixelart(path)
    work.palette = ["#ffffff"]
    replacement = tmp_path / "replacement"
    save_pixelart(work, replacement)
    updated = replacement.read_bytes()
    assert len(updated) == stat.st_size
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(path)
    assert data[0]["palette"].eq(1).all()
    path.write_bytes(b"{")
    with pytest.raises(ValueError, match="work.pixelart"):
        data[0]
    path.write_bytes(updated)
    assert data[0]["palette"].eq(1).all()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        data[0]


def test_warm_cache_is_local_to_each_worker_copy(tmp_path):
    shutil.copy(EXAMPLES / "small_builtin.pixelart", tmp_path)
    data = dataset(tmp_path)
    with patch("pixelarter.data.indexed.load_pixelart", wraps=load_pixelart) as decode:
        reference = data[0]
        worker_copy = pickle.loads(pickle.dumps(data))
        for owner in [worker_copy, data, worker_copy]:
            assert torch.equal(owner[0]["palette"], reference["palette"])
        assert decode.call_count == 2


def test_concurrent_reads_of_one_work_decode_once(tmp_path):
    shutil.copy(EXAMPLES / "small_embedded.pixelart", tmp_path)
    data = dataset(tmp_path)
    with patch("pixelarter.data.indexed.load_pixelart", wraps=load_pixelart) as decode:
        with ThreadPoolExecutor(max_workers=4) as pool:
            samples = list(pool.map(data.__getitem__, [0] * 12))
        assert decode.call_count == 1
    assert all(torch.equal(s["target_indices"], samples[0]["target_indices"]) for s in samples)


@pytest.mark.parametrize("budget", [-1, 0.5, True])
def test_invalid_cache_budget(tmp_path, budget):
    with pytest.raises(ValueError, match="pixelart_cache_mib"):
        dataset(tmp_path, pixelart_cache_mib=budget)


def test_exterior_bg_mask_respects_cache_budget_eviction_and_worker_pickle(
    tmp_path, monkeypatch
):
    from pixelarter.data.indexed import detect_exterior_background_mask

    for name in ("a", "b", "c"):
        rows = np.zeros((600, 600), dtype=np.int32)
        rows[200:400, 200:400] = 1
        write_work(tmp_path, rows, ["#000000", "#ff8800"])
        (tmp_path / "work.pixelart").rename(tmp_path / f"{name}.pixelart")

    # 1. Zero cache budget must not retain exterior_bg_u8 across calls.
    no_cache = dataset(tmp_path, pixelart_cache_mib=0)
    no_cache.enable_selective_refiner(emit_v6_masks=True)
    path_a = tmp_path / "a.pixelart"
    monkeypatch.setattr("pixelarter.data.indexed.choice", lambda _choices: path_a)
    with patch(
        "pixelarter.data.indexed.detect_exterior_background_mask",
        wraps=detect_exterior_background_mask,
    ) as detect_zero:
        work1 = no_cache._cache.load(path_a)
        no_cache._get_exterior_bg_u8(path_a, work1)
        work2 = no_cache._cache.load(path_a)
        no_cache._get_exterior_bg_u8(path_a, work2)
    assert detect_zero.call_count == 2
    assert no_cache._cache._used_bytes == 0

    # 2. Tight 1 MiB budget accounts for exterior_bg_u8 (~360 KB) + indices (~360 KB) = ~720 KB
    # per 600x600 work, so attaching mask to 'b' must evict 'a' and keep used_bytes <= limit_bytes.
    bounded = dataset(tmp_path, pixelart_cache_mib=1)
    bounded.enable_selective_refiner(emit_v6_masks=True)
    path_b = tmp_path / "b.pixelart"
    with patch(
        "pixelarter.data.indexed.detect_exterior_background_mask",
        wraps=detect_exterior_background_mask,
    ) as detect_bounded:
        wa = bounded._cache.load(path_a)
        bounded._get_exterior_bg_u8(path_a, wa)
        bounded._get_exterior_bg_u8(path_a, wa)
        assert detect_bounded.call_count == 1
        assert bounded._cache._used_bytes <= bounded._cache.limit_bytes

        wb = bounded._cache.load(path_b)
        bounded._get_exterior_bg_u8(path_b, wb)
        assert detect_bounded.call_count == 2
        assert bounded._cache._used_bytes <= bounded._cache.limit_bytes
        assert path_a not in bounded._cache._entries
        assert path_b in bounded._cache._entries

    # 3. Pickling for DataLoader worker starts with an empty cache and no separate mask dict.
    assert not hasattr(bounded, "_exterior_bg_cache")
    worker_copy = pickle.loads(pickle.dumps(bounded))
    assert worker_copy._cache._used_bytes == 0
    assert len(worker_copy._cache._entries) == 0
