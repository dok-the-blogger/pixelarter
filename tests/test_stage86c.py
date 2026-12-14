"""Safety and reproducibility tests for the Stage 8.6c experiment."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
import yaml

from pixelarter.config import load_config
from pixelarter.data.strokes import candidates
from pixelarter.formats.pixelart import PixelArtImage, save_pixelart
from pixelarter.lab.registry import ModelEntry, ModelRegistry, sha256_file
from pixelarter.lab.runner import LabRunner
from pixelarter.lab.train_strokes import train_stroke_report
from pixelarter.models.factory import build_model
from pixelarter.training import loop
from pixelarter.training.stroke_audit import (
    ARMS,
    RECIPE,
    _loader,
    probe_gradients,
    replay,
    verified_corpus,
)
from pixelarter.training.stroke_geometry import batch_candidates, local_masks, protection_sources
from pixelarter.training.stroke_sampling import Quota, _fractions, _plan, _redistribute
from pixelarter.training.strokes import StrokeTrial


@pytest.mark.parametrize(
    "rows,key",
    [
        (["101", "111", "101"], "crossbar"),
        (["101", "101", "111"], "pocket"),
        (["010", "111", "000"], "junction"),
        (["101", "010", "101"], "diagonal"),
        (["000", "111", "000"], None),
        (["000", "111", "222"], None),
        (["111", "111", "111"], None),
        (["010", "011", "000"], None),
    ],
)
def test_topology(rows, key):
    cells = np.array([[int(x) for x in row] for row in rows], dtype=np.uint8)
    for k in range(4):
        for polarity in [0, 255]:
            rgb = np.repeat((np.rot90(cells, k) ^ polarity)[None, :, :, None], 3, -1)
            visible = np.ones((1, 3, 3), bool)
            rule = local_masks(rgb, visible)
            assert [name for name, m in rule.items() if m[0, 1, 1]] == ([key] if key else [])
            visible[0, 0, 0] = False
            assert not any(v.any() for v in local_masks(rgb, visible).values())


def _batch(n=16):
    x = torch.ones(n, 3, 16, 16)
    x[:, :, 6, 1:15] = 0
    x[:, :, 11, 2:14:2] = 0
    v = torch.ones(n, 16, 16, dtype=torch.bool)
    return x.clone(), x, v, torch.tensor([[i, i % 2, 1, 2] for i in range(n)])


@pytest.mark.parametrize("bridge", [True, False])
def test_vectorized_detector_matches_reference(bridge):
    x, _, v, _ = _batch()
    arr = x.permute(0, 2, 3, 1).byte().numpy()
    arr[1::2] = np.random.default_rng(0).integers(0, 2, size=arr[1::2].shape)
    v[4, :, 3] = False
    expected = [
        list(candidates(im, valid, bridge=bridge)) for im, valid in zip(arr, v.numpy(), strict=True)
    ]
    assert batch_candidates(arr, v.numpy(), bridge=bridge) == expected
    assert protection_sources(arr, v.numpy())["dotted"][0, 11, 2:5].all()


def test_symmetric_fade_and_clean_filter():
    settings = load_config(RECIPE).training.stroke_sampling
    for n in (3, 4, 5):
        q = _fractions(n, np.random.default_rng(12), settings)
        assert q == q[::-1] and 0.45 <= q[0] <= 0.7 <= q[n // 2] <= 0.9
    with pytest.raises(ValueError):
        replace(settings, edge=(0, 0.5))
    with pytest.raises(ValueError):
        replace(settings, quota_steps=False)
    x, y, v, m = _batch()
    _, stats = _plan(
        (x, y, v, m), 0, 1, 0, settings, {"geometry": set(), "rgb8": set(), "representable": set()}
    )
    assert stats["geometry_windows"] == stats["rgb8_windows"] == 16
    x[:, :, 6, :] += 1 / 255
    _, stats = _plan((x, y, v, m), 0, 1, 0, settings, {"geometry": set()})
    assert (
        stats["dirty_path_rgb8"] and stats["geometry_windows"] == 16 and not stats["rgb8_windows"]
    )


def test_quota_swap_preserves_pool_and_step_budgets():
    a, b, c, d = (
        Quota([], 2, 0, 2, 0),
        Quota([], 1, 1, 0, 1),
        Quota([], 3, 2, 0, 2),
        Quota([], 2, 1, 0, 1),
    )
    counts = Counter()
    _redistribute({(0, False): [a, b], (1, False): [c], (0, True): [d]}, counts)
    assert (a.long, b.long, c.long, d.long) == (1, 0, 2, 1)
    assert counts["length_swaps"] == 1


@pytest.mark.parametrize("arm", ["protected", "balanced"])
def test_only_exact_visible_untouched_get_protected(arm):
    cfg = load_config(RECIPE)
    tr = StrokeTrial(arm, 8603, 0, cfg.training.stroke_sampling)
    x, y, v, meta = _batch(64)
    x[0, :, 11, 3] = 0
    v[1, 11, 3] = False
    data = next(iter(tr.batches([(x, y, v, meta)], 4)))
    before = x.clone()
    tr.apply(*data)
    assert torch.equal(tr.last_mask.bool(), (before != x).any(1, keepdim=True))
    assert tr.last_protect.sum() > 0
    assert not tr.last_protect[:2, 0, 11, 3].any()
    assert not torch.any(tr.last_mask * tr.last_protect)
    assert not ((x[2:] != y[2:]) & ((x[2:] == 0) | (x[2:] == 1))).any()
    tr.finish_step(applied=False, self_refine=True, active=True, protecting=True)
    assert tr.last_mask is tr.last_protect is None
    assert tr.report()["protection"]["skipped_self_refine_pixels"] > 0


def test_resume_guard():
    cfg = load_config(RECIPE).with_stroke_arm("protected").with_stroke_protect_weight(0.03)
    with pytest.raises(ValueError, match="stroke_protect_weight"):
        loop._validate_resume_schedule(
            asdict(cfg.training), replace(cfg.training, stroke_protect_weight=0.01), 2
        )
    with pytest.raises(ValueError, match="stroke_sampling"):
        loop._validate_resume_schedule(
            asdict(cfg.training), replace(cfg.training, stroke_sampling=None), 2
        )
    with pytest.raises(ValueError):
        load_config(RECIPE).with_stroke_arm("gaps").with_stroke_protect_weight(0.03)
    with pytest.raises(ValueError):
        cfg.with_stroke_protect_weight(float("nan"))


@pytest.fixture
def setup(tmp_path):
    folder = tmp_path / "datasets" / "merged"
    folder.mkdir(parents=True)
    indices = np.zeros((64, 64), np.uint8)
    indices[4::8, 2:62] = 1
    indices[7::8, 4:60:2] = 1
    art = folder / "work.pixelart"
    save_pixelart(
        PixelArtImage(64, 64, "embedded", None, ["#eeeeee", "#111111"], None, indices), art
    )
    manifest = folder / "test.jsonl"
    manifest.write_text(json.dumps({"path": art.name}) + "\n")
    cfg = load_config(RECIPE)
    cfg.dataset.data_dir = str(manifest)
    cfg.dataset.epoch_length = 32
    cfg.dataloader.num_workers = 0
    cfg.dataloader.batch_size = 4
    cfg.training.epochs = 1
    cfg.training.lr_decay_end_epoch = 2
    cfg.training.device = "cpu"
    cfg.training.amp = "off"
    cfg.model.base_channels = 8
    cfg.model.num_blocks = 1
    cfg.training.save_dir = str(tmp_path / "run")
    return cfg, manifest, art


def test_train_and_replay(setup, tmp_path):
    cfg, manifest, _ = setup
    initial = tmp_path / "parent.pth"
    model = build_model(cfg.model)
    torch.save({"model_state_dict": model.state_dict()}, initial)
    reports = replay(cfg, _loader(cfg))
    for name, (arm, edit, protect) in ARMS.items():
        out = tmp_path / name
        trial = (
            cfg.with_stroke_loss_weight(edit)
            .with_stroke_arm(arm)
            .with_stroke_protect_weight(protect)
            .with_save_dir(str(out))
        )
        loop.train_loop(trial, init_from=initial)
        data = json.loads((out / "training_metrics.json").read_text())
        assert data["stroke_protect_weight"] == protect
        assert data["last_gradients"]["skipped_updates"] == 0
        row = data["epoch_history"][0]["strokes"]
        assert row == reports["epochs"][0][name]
        assert ("stroke_protect" in data["last_loss_components"]) == bool(protect)
        if protect:
            assert row["protection"]["weighted_steps"] == 6
            assert (
                row["protection"]["weighted_pixels"]
                + row["protection"]["skipped_self_refine_pixels"]
                == row["protection"]["union_pixels"]
            )
    small = tmp_path / "small.yaml"
    small.write_text(yaml.safe_dump(asdict(cfg)))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = probe_gradients(model.eval(), manifest, config_path=small)
    assert result["bal_gaps03"]["samples"] == 6
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_lab_audit_is_train_only_and_hashed(setup, tmp_path, monkeypatch):
    cfg, manifest, art = setup
    corpus = hashlib.sha256(
        b"merged/work.pixelart" + bytes(1) + bytes.fromhex(sha256_file(art))
    ).hexdigest()
    assert verified_corpus(manifest, sha256_file(manifest), corpus) == [art]
    with pytest.raises(ValueError):
        verified_corpus(manifest, sha256_file(manifest), "0" * 64)
    lab = LabRunner(tmp_path / "isolated", device="cpu")
    registry = ModelRegistry()
    for alias in ["zero", "eight"]:
        model = build_model(cfg.model)
        weights = tmp_path / (alias + ".pth")
        torch.save(model.state_dict(), weights)
        registry.upsert(
            ModelEntry(
                alias,
                alias,
                "candidate",
                "unified_palette_cnn",
                8,
                1,
                weights_path=str(weights),
                weights_sha256=sha256_file(weights),
                polish_strength=1.0,
            )
        )
    spec = {
        "version": 1,
        "train_only": True,
        "manifest": manifest.name,
        "manifest_sha256": sha256_file(manifest),
        "corpus_sha256": corpus,
        "control": "zero",
        "challenger": "eight",
    }
    path = lab.lab_dir / "train_strokes.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(spec))
    lab.publish(registry, auto_quasi=False)
    report = json.loads((lab.lab_dir / "ai_digest.json").read_bytes())["train_strokes"]
    assert report["works"] == 1
    assert (
        sha256_file(lab.lab_dir / "train_diagnostics" / (report["map_sha256"] + ".json"))
        == report["map_sha256"]
    )
    from pixelarter.lab import train_strokes

    # The isolated desktop worker contains only src/pixelarter/.
    monkeypatch.setattr(train_strokes, "RECIPE", tmp_path / "absent" / RECIPE.name)
    path.write_text(json.dumps({**spec, "gradient_parent": "zero"}))
    local = lab.lab_dir / RECIPE.name
    with pytest.raises(ValueError, match="recipe"):
        train_stroke_report(lab, registry, path)
    local.write_bytes(RECIPE.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="recipe"):
        train_stroke_report(lab, registry, path)
    local.write_bytes(RECIPE.read_bytes())
    cached = lab._get_model(registry.get("zero"))

    def probe(probe_model, data, *, config_path):
        assert probe_model.training and probe_model is not cached
        assert config_path == local and data == manifest
        return {}

    monkeypatch.setattr(train_strokes, "probe_gradients", probe)
    verified = train_stroke_report(lab, registry, path)
    assert not cached.training
    assert verified["recipe_sha256"] == sha256_file(RECIPE)
    assert verified["map_sha256"] == report["map_sha256"]
    assert verified["gradient_sha256"] == sha256_file(
        lab.lab_dir / "train_diagnostics" / "gradients.json"
    )
    path.write_text(json.dumps({**spec, "train_only": False}))
    with pytest.raises(ValueError):
        train_stroke_report(lab, registry, path)
