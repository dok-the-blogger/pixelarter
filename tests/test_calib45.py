import json
from types import SimpleNamespace

import pytest


def test_frozen_control_index_covers_both_models_for_each_case():
    from importlib.resources import files

    golden = json.loads(files("pixelarter.calib45").joinpath("calib45-controls.json").read_text())
    assert len(golden) == 45 and sum(len(v) for v in golden.values()) == 405
    assert all(
        set(pair) == {"64-const-80", "64-cos-100"}
        for cases in golden.values()
        for pair in cases.values()
    )


def test_only_complete_matching_work_can_be_reused(tmp_path):
    from pixelarter.calib45.cache import (
        model_directory,
        read_work,
        save_work,
    )

    request = {"cache": str(tmp_path), "evaluator": ["worker", "source"], "benchmark_sha256": "a"}
    model = {"key": "64-cos-100", "sha256": "weights"}
    runtime = ["gpu", "torch", "cuda"]
    path = model_directory(request, model, runtime) / "1.rgb"
    data = bytes(range(27))
    assert read_work(path, len(data), 9) is None
    save_work(path, 1, data)
    assert read_work(path, len(data), 9) == (1, data)
    assert read_work(path, len(data) - 1, 9) is None
    for changed_request, changed_model, changed_runtime in (
        (request | {"benchmark_sha256": "b"}, model, runtime),
        (request | {"evaluator": ["other", "source"]}, model, runtime),
        (request, model | {"sha256": "new"}, runtime),
        (request, model, ["other", "torch", "cuda"]),
    ):
        assert model_directory(changed_request, changed_model, changed_runtime) != path.parent
    other = path.with_name("2.rgb")
    other.write_bytes(path.read_bytes())
    assert read_work(other, len(data), 9) is None
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    assert read_work(path, len(data), 9) is None


def test_interrupted_measure_reuses_only_finished_artworks(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    from pixelarter.calib45 import evaluator as worker
    from pixelarter.calib45.gallery import make_cards

    works = []
    for index in range(3):
        rgb = np.full((2, 1, 3), index, dtype=np.uint8)
        rgba = np.dstack((rgb, np.full((2, 1), 255, np.uint8)))
        info = {"id": str(index), "title": "", "artist": "", "visible": 2}
        works.append((info, rgba, rgba[:, :, 3] != 0, None, dict.fromkeys(worker.CASES, rgb)))
    spec = {"key": "test", "control": False}
    model = SimpleNamespace(to=lambda device: None)
    monkeypatch.setattr(worker, "load_model", lambda spec, work: (model, {}))
    calculated = []

    def infer(spec, model, canonical, info, visible, palette, inputs, golden):
        calculated.append(info["id"])
        return 0, np.stack([pixels[visible] for pixels in inputs.values()])

    monkeypatch.setattr(worker, "infer_work", infer)

    def run(directory, notify):
        directory.mkdir(exist_ok=True)
        cards = make_cards(works)
        result = worker.measure(tmp_path, spec, works, cards, {}, directory, notify)
        return cards, result

    def interrupt(completed, reused):
        if completed == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        run(tmp_path / "resumed", interrupt)
    assert calculated == ["0", "1"]
    calculated.clear()
    cards, (meta, metrics, reused) = run(tmp_path / "resumed", lambda *_: None)
    assert calculated == ["2"] and reused == 2
    assert run(tmp_path / "continuous", lambda *_: None) == (cards, (meta, metrics, 0))


def test_eval_worker_covers_partial_tiles_and_projects_visible_pixels():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    from pixelarter.calib45.evaluator import project, restore

    rng = np.random.default_rng(42)
    for shape in ((1, 5, 3), (19, 27, 3)):
        rgb = rng.integers(0, 256, shape, dtype=np.uint8)
        for window in (32, 48, 64):
            restored = restore(torch.nn.Identity(), rgb, window, 16, "cpu", 2)
            np.testing.assert_array_equal(restored, rgb)
    colors = np.array([[0, 0, 0], [2, 0, 0]], dtype=np.int32)
    input_rgb = np.array([[[1, 0, 0], [0, 0, 0], [2, 0, 0]]], dtype=np.uint8)
    visible = np.array([[True, False, True]])
    np.testing.assert_array_equal(project(input_rgb, visible, colors), colors)


def test_legacy_cache_requires_matching_inputs_and_an_intact_artwork(tmp_path):
    from pixelarter.calib45.cache import model_directory, read_work, save_work

    request = {"benchmark_sha256": "benchmark", "evaluator": ["old", "model"], "cache": tmp_path}
    spec, runtime = {"key": "control"}, ["gpu", "torch", "cuda"]
    directory = model_directory(request, spec, runtime)
    save_work(directory / "1.rgb", 1, b"pixels")
    migrated = {
        **request,
        "evaluator": ["v1", "model"],
        "compatible_evaluators": [["old", "model"]],
    }
    assert model_directory(migrated, spec, runtime) == directory
    assert read_work(directory / "1.rgb", 6, 9) == (1, b"pixels")
    assert model_directory(migrated, spec, ["other", *runtime[1:]]) != directory
    assert model_directory({**migrated, "compatible_evaluators": []}, spec, runtime) != directory


def test_checkpoint_time_falls_back_to_the_supplied_receipt():
    from pixelarter.calib45.timing import evaluation_duration

    receipt = {"training_time_source": "checkpoint_and_queue_wall", "cumulative_train_seconds": 125}
    partial = {"cumulative_train_seconds": 95, "epoch_history": [{"epoch": 3}, {"epoch": 4}]}
    assert evaluation_duration(partial, 4, receipt) == receipt
    assert evaluation_duration(None, 4, None) == {
        "training_time_source": "unavailable",
        "cumulative_train_seconds": None,
    }
    complete = {"cumulative_train_seconds": 70, "epoch_history": [{"epoch": 1}, {"epoch": 2}]}
    assert evaluation_duration(complete, 2, receipt) == {
        "training_time_source": "checkpoint_timing",
        "cumulative_train_seconds": 70,
    }


def test_gallery_embeds_work_and_model_data(tmp_path):
    from pixelarter.calib45.gallery import write_gallery

    cards = [{"id": "</script>", "title": "Имя работы"}]
    rows = [{"model": "model"}]
    path = tmp_path / "comparison.html"
    write_gallery(path, cards, rows)
    page = path.read_text(encoding="utf-8")
    escaped = json.dumps(
        {"works": cards, "models": rows}, ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    assert escaped in page and "__PIXELARTER_DATA__" not in page


def test_load_model_uses_saved_weights_geometry_and_training_time(tmp_path):
    import torch

    from pixelarter.calib45.evaluator import load_model
    from pixelarter.config import ModelConfig
    from pixelarter.models.factory import build_model

    spec = {
        "key": "tiny",
        "model_name": "residual_cnn",
        "base_channels": 4,
        "num_blocks": 1,
        "input_size": 32,
        "target_size": 16,
        "epochs_completed": 2,
        "loss_function": "mse",
    }
    model = build_model(ModelConfig(name="residual_cnn", base_channels=4, num_blocks=1)).eval()
    torch.save(
        {
            "config": {"model": {"name": "residual_cnn", "base_channels": 4, "num_blocks": 1}},
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "timing": {"cumulative_train_seconds": 6},
        },
        tmp_path / "tiny.pth",
    )
    loaded, metadata = load_model(spec, tmp_path)
    sample = torch.zeros(1, 3, 32, 32)
    assert torch.equal(loaded(sample), model(sample))
    assert metadata == {
        "loss_function": "mse",
        "cumulative_train_seconds": 6,
        "training_time_source": "checkpoint_timing",
    }
    with pytest.raises(ValueError, match="ai_eval_geometry_mismatch"):
        load_model({**spec, "num_blocks": 2}, tmp_path)


def test_calib43_selects_original_goldens_in_frozen_order():
    import hashlib
    from importlib.resources import files

    from pixelarter.calib43.evaluator import select_works

    raw = files("pixelarter.calib43").joinpath("benchmark.json").read_bytes()
    subset = json.loads(raw)
    golden = json.loads(files("pixelarter.calib45").joinpath("calib45-controls.json").read_bytes())
    excluded = {"cavestory-nx__startup", "cavestory-nx__bg"}
    assert set(subset["works"]) == set(golden) - excluded
    assert sum(len(golden[key]) * 2 for key in subset["works"]) == 774
    assert (
        hashlib.sha256(raw).hexdigest()
        == "6c4a9e3888df2ae7fe9517d92eccd05bc4542630d99f1d1760060532ba43d742"
    )
    original = [({"id": key, "visible": 1},) for key in sorted(golden, reverse=True)]
    selected = select_works(original, {**subset, "visible_pixels_per_case": 43})
    assert [work[0]["id"] for work in selected] == subset["works"]
