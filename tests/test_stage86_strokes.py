"""Stage 8.6 input interventions, preservation controls and diagnostics."""

import json
import random
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pixelarter.config import LEGACY_STROKE_ARMS, load_config
from pixelarter.data.pseudo_pixelart import _pack_rgb
from pixelarter.data.strokes import candidates, corrupt_strokes
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.lab.cache import hash_rgb_bytes
from pixelarter.lab.cli import cmd_lab_build
from pixelarter.lab.paired import write_paired_dir_suite_manifest
from pixelarter.lab.registry import ModelEntry, ModelRegistry
from pixelarter.lab.runner import LabRunner
from pixelarter.lab.strokes import _joins, _score_events, _summary, stroke_report
from pixelarter.models.factory import build_model
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.training import loop
from pixelarter.training.strokes import StrokeTrial
from pixelarter.training.structural_loss import stroke_edit_loss

CFG = "configs/unified_palette_stage86_train.yaml"
CFG_86B = "configs/unified_palette_stage86b_train.yaml"


def draw(kind="lines"):
    img = np.full((24, 24, 3), 220, dtype=np.uint8)
    if kind == "lines":
        img[4, 2:22] = 10
        img[8, 2:22:2] = 10
        img[13, 2:10] = img[13, 12:22] = 10
        img[18, 2:22] = 20
    elif kind == "checker":
        img[np.indices((24, 24)).sum(0) % 2 == 0] = 10
    return img


@pytest.mark.parametrize("dy,dx", [(0, 1), (1, 0), (1, 1), (1, -1)])
@pytest.mark.parametrize("length", [1, 2, 3, 4, 5])
def test_gap_directions_and_lengths(dy, dx, length):
    image = draw("empty")
    for i in range(16):
        image[3 + dy * i, (20 if dx < 0 else 3) + dx * i] = 0
    before = image.copy()
    result, events = corrupt_strokes(
        image,
        np.ones((24, 24), bool),
        bridge=False,
        rng=np.random.default_rng(3),
        lengths=(length,),
        limit=1,
    )
    assert len(events) == 1
    e = events[0]
    assert (e.dy, e.dx, e.length) == (dy, dx, length)
    assert np.array_equal(image, before)
    assert np.any(result != image, axis=-1).sum() == length
    for pt in e.path()[1:-1]:
        assert e.kind == "interior"
        if length <= 2:
            assert np.all(result[pt] == 220)
        else:
            assert np.all((143 <= result[pt]) & (result[pt] <= 187))
    assert all(np.array_equal(result[pt], image[pt]) for pt in (e.at(0), e.at(length + 1)))


def test_untouched_checker_crossings_invalid_edges_and_thick_lines():
    for image in [draw("checker"), draw("empty"), draw("empty")[:1]]:
        for bridge in (False, True):
            assert not list(candidates(image, np.ones(image.shape[:2], bool), bridge=bridge))
    img = draw("empty")
    img[3:5, 3:21] = 0
    img[9, 3:21] = 0
    img[15, :3] = img[15, -3:] = 0
    img[20, 3] = img[20, 5] = 0
    valid = np.ones(img.shape[:2], bool)
    valid[8] = False
    for bridge in (False, True):
        assert not list(candidates(img, valid, bridge=bridge))
    img[9:14, 10] = 0
    for e in candidates(img, np.ones_like(valid), bridge=False):
        assert (9, 10) not in e.path()


def test_masked_damage_and_bridge_rhythm():
    img = draw()
    visible = np.ones(img.shape[:2], bool)
    bridge, events = corrupt_strokes(
        img, visible, bridge=True, rng=np.random.default_rng(8), limit=96
    )
    assert any(e.dotted for e in events) and any(not e.dotted for e in events)
    truth = _pack_rgb(img)
    obs = _pack_rgb(bridge)
    perfect = _joins(truth, truth, events)
    bad = _joins(truth, obs, events) + _score_events(truth, obs, events, True)
    assert _summary(perfect)["dot_rhythm"]["pct"] == 100
    assert _summary(perfect)["false_join"]["pct"] == 0
    assert _summary(bad)["false_join"]["pct"] == 100
    assert _summary(bad)["void_changed"]["pct"] == 100
    tint = truth.copy()
    tint[events[0].at(1)] = 255
    partial = _summary(_joins(truth, tint, events[:1]))
    assert partial["void_changed"]["pct"] == 100 and partial["false_join"]["pct"] == 0
    assert _summary(bad)["bridge_removed"]["pct"] == 0
    assert _summary(bad)["gap_short"]["pct"] is None
    damaged = np.full_like(img, 125)
    unchanged, none = corrupt_strokes(
        img, visible, bridge=False, rng=np.random.default_rng(4), limit=2, source=damaged
    )
    assert not none and np.array_equal(unchanged, damaged)


def test_gap_requires_both_anchors_and_rejects_thickening():
    img = draw()
    src, events = corrupt_strokes(
        img,
        np.ones(img.shape[:2], bool),
        bridge=False,
        rng=np.random.default_rng(4),
        limit=1,
        lengths=(2,),
    )
    e = events[0]
    gt = _pack_rgb(img)
    actual = gt.copy()
    actual[e.sides(1)[0]] = gt[e.at(0)]
    actual[e.at(0)] = 0
    bad = _summary(_score_events(gt, actual, events, False))
    assert bad["gap_short"]["pct"] == 0 and bad["thickening"]["pct"] == 25
    assert _summary(_score_events(gt, gt, events, False))["gap_short"]["pct"] == 100
    assert _summary(_score_events(gt, _pack_rgb(src), events, False))["gap_short"]["pct"] == 0


def test_three_arms_match_before_corruption_and_share_exact_gaps():
    x = torch.from_numpy(draw()).permute(2, 0, 1).float().div(255).repeat(96, 1, 1, 1)
    y = x[:, :, 4:-4, 4:-4].clone()
    valid = torch.ones((96, 16, 16), dtype=torch.bool)
    state = random.getstate(), torch.get_rng_state()
    stats = []
    outputs = []
    for arm in LEGACY_STROKE_ARMS:
        trial = StrokeTrial(arm, 42, 1)
        batch, target = trial.apply(x.clone(), y, valid)
        stats.append(trial.report())
        outputs.append(batch)
        assert torch.equal(target, x[:, :, 4:-4, 4:-4])
        assert torch.equal(batch[:, :, :4], x[:, :, :4])
    assert state[0] == random.getstate() and torch.equal(state[1], torch.get_rng_state())
    assert len({r["base_sha256"] for r in stats}) == 1
    assert len({r["actual_sha256"] for r in stats}) == 3
    assert stats[1]["gaps_sha256"] == stats[2]["gaps_sha256"]
    assert stats[0]["events"] == {}
    assert stats[1]["events"]["gap_pixels"] > 0 and "bridge_pixels" not in stats[1]["events"]
    assert stats[2]["events"]["bridge_pixels"] > 0
    changed = outputs[0] != outputs[1]
    assert torch.equal(outputs[1][changed], outputs[2][changed])


def test_config_resume_guard_and_fixed_strength_draws():
    base = load_config(CFG)
    with pytest.raises(ValueError, match="stroke-arm"):
        loop.train_loop(base)
    with pytest.raises(ValueError, match="full 8.5"):
        loop.train_loop(base.with_stroke_arm("control"))
    with pytest.raises(ValueError):
        base.with_preservation_arm("control")
    old = load_config("configs/unified_palette_stage85_train.yaml")
    with pytest.raises(ValueError):
        old.with_stroke_arm("gaps")
    for arm in LEGACY_STROKE_ARMS:
        cfg = base.with_stroke_arm(arm)
        assert cfg.training.preservation_ring_mult == 2 and cfg.training.preservation_weight == 0.15
        assert cfg.training.save_dir.endswith("_" + arm)
        with pytest.raises(ValueError, match="stroke_arm"):
            loop._validate_resume_schedule({}, cfg.training, 2)
    y = torch.zeros(4, 3, 4, 4)
    x = y.clone()
    torch.manual_seed(125)
    clean = loop._sample_batch_polish_strength(x, y, 0, 0, 4, 4, True)
    state = torch.get_rng_state()
    torch.manual_seed(125)
    x[1] = 1
    other = loop._sample_batch_polish_strength(x, y, 0, 0, 4, 4, True)
    assert (
        torch.equal(state, torch.get_rng_state())
        and other[1].item() == 1
        and torch.equal(clean[2:], other[2:])
    )


@pytest.fixture
def stroke_lab(tmp_path: Path):
    art = tmp_path / "art"
    art.mkdir()
    indices = (draw()[:, :, 0] < 200).astype(np.uint8)
    save_pixelart(
        PixelArtImage(24, 24, "embedded", None, ["#dddddd", "#090909"], None, indices),
        art / "sample.pixelart",
    )
    write_paired_dir_suite_manifest(art, tmp_path / "paired_suite.json", cases=["clean"])
    model = load_config(CFG).model
    model.base_channels = 8
    model.num_blocks = 1
    ck = tmp_path / "net.pth"
    torch.save(build_model(model).state_dict(), ck)
    e = ModelEntry("test", "test", "candidate", "unified_palette_cnn", 8, 1, weights_path=str(ck))
    ModelRegistry(models=[e]).save(tmp_path / "models.json")
    return tmp_path


def test_stroke_report_deterministic_reuses_cache_and_keeps_lab(stroke_lab: Path):
    tmp_path = stroke_lab
    a = stroke_report(tmp_path, ["test"], device="cpu")
    b = stroke_report(tmp_path, ["test"], device="cpu")
    assert a["models"] == b["models"]
    assert a["suite_sha256"] == b["suite_sha256"] and b["cache"]["raw_hits"] == 3
    assert a["models"]["test"]["dot_rhythm"]["total"] > 0
    _wild_fixture(tmp_path)
    wild = tmp_path / "wild.png"
    report = stroke_report(tmp_path, ["test"], device="cpu", wild=True)
    scores = report["wild"]["modes"]["medoid"]["test"]
    assert scores["observed_join"]["total"] > 0 and "false_join" not in scores
    Image.fromarray(draw("empty")).save(wild)
    with pytest.raises(ValueError, match="Changed Wild"):
        stroke_report(tmp_path, ["test"], device="cpu", wild=True)
    assert not (tmp_path / "lab-data.js").exists()


def _wild_fixture(tmp_path):
    wild = tmp_path / "wild.png"
    Image.fromarray(draw()).save(wild)
    (tmp_path / "wild_suite.json").write_text(
        json.dumps(
            {
                "works": [
                    {
                        "id": "wild",
                        "palette_rgb": [[220] * 3, [10] * 3],
                        "modes": {
                            "medoid": {
                                "input_grid_path": str(wild),
                                "raw_input_rgb_sha256": hash_rgb_bytes(draw()),
                            }
                        },
                    }
                ]
            }
        )
    )


def test_publish_strokes_opt_in_matches_cli(stroke_lab: Path):
    runner = LabRunner(stroke_lab, device="cpu")
    registry = runner.load_registry()
    path = stroke_lab / "paired_suite.json"
    digest = stroke_lab / "ai_digest.json"
    runner.publish(registry)
    assert "strokes" not in json.loads(digest.read_text())
    spec = json.loads(path.read_text())
    path.write_text(json.dumps({**spec, "strokes": "false"}))
    with pytest.raises(ValueError, match="strokes must be a boolean"):
        runner.publish(registry)
    assert "strokes" not in json.loads(digest.read_text())
    path.write_text(json.dumps({**spec, "strokes": True}))
    runner.publish(registry)
    actual = json.loads(digest.read_text())["strokes"]
    expected = stroke_report(stroke_lab, ["test"], device="cpu")
    for report in (actual, expected):
        report.pop("cache")
    assert actual == expected
    _wild_fixture(stroke_lab)
    runner.publish(registry, wild_digest={"works": 1})
    assert (
        json.loads(digest.read_text())["strokes"]["wild"]
        == stroke_report(stroke_lab, ["test"], device="cpu", wild=True)["wild"]
    )
    runner.publish(registry, auto_paired=False)
    assert "strokes" not in json.loads(digest.read_text())


def test_lab_build_uses_explicit_suite_and_honors_skip(stroke_lab: Path):
    path = stroke_lab / "paired_suite.json"
    custom = stroke_lab / "custom.json"
    custom.write_text(json.dumps({**json.loads(path.read_text()), "strokes": True}))
    args = Namespace(
        lab_dir=stroke_lab,
        device="cpu",
        batch_size=16,
        wild_suite=None,
        skip_idempotency=True,
        paired_suite=custom,
        skip_paired=False,
    )
    cmd_lab_build(args)
    digest = stroke_lab / "ai_digest.json"
    assert (
        json.loads(digest.read_text())["strokes"]["models"]
        == stroke_report(stroke_lab, ["test"], device="cpu")["models"]
    )
    args.skip_paired = True
    cmd_lab_build(args)
    assert "strokes" not in json.loads(digest.read_text())


def test_parallel_strands_and_opposite_banks():
    img = draw("empty")
    img[3, 3:21] = img[5, 3:21] = 0
    img[12, 3:21] = 0
    img[13:] = 125
    visible = np.ones(img.shape[:2], bool)
    _, bridges = corrupt_strokes(img, visible, bridge=True, rng=np.random.default_rng(42), limit=96)
    assert bridges and all(e.kind == "parallel" and e.at(1)[0] == 4 for e in bridges)
    result, gaps = corrupt_strokes(
        img, visible, bridge=False, rng=np.random.default_rng(42), lengths=(5,), limit=96
    )
    edges = [e for e in gaps if e.kind == "boundary"]
    assert edges and all(result[p][0] in (125, 220) for e in edges for p in e.path()[1:-1])
    # A point of contact between two distinct regions is not a dashed void.
    img[12, 10] = 220
    assert all(e.kind == "parallel" for e in candidates(img, visible, bridge=True))


def test_unrepresentable_fade_is_skipped():
    img = draw("empty")
    img[5, 1:22] = 219
    result, gaps = corrupt_strokes(
        img,
        np.ones(img.shape[:2], bool),
        bridge=False,
        rng=np.random.default_rng(42),
        lengths=(4,),
        limit=96,
    )
    assert not gaps and np.array_equal(result, img)


def test_stroke_trial_last_mask_matches_edited_pixels():
    x = torch.from_numpy(draw()).permute(2, 0, 1).float().div(255).repeat(96, 1, 1, 1)
    y = x[:, :, 4:-4, 4:-4].clone()
    valid = torch.ones((96, 16, 16), dtype=torch.bool)
    masks = {}
    reports = {}
    for arm in LEGACY_STROKE_ARMS:
        trial = StrokeTrial(arm, 42, 0)
        out, _ = trial.apply(x.clone(), y, valid)
        mask = trial.last_mask
        assert mask is not None and mask.shape == (96, 1, 16, 16)
        changed = (out[:, :, 4:-4, 4:-4] != x[:, :, 4:-4, 4:-4]).any(dim=1, keepdim=True)
        assert torch.equal(mask.bool(), changed)
        masks[arm] = mask
        reports[arm] = trial.report()["events"]
    assert masks["control"].sum().item() == 0.0
    assert masks["gaps"].sum().item() == reports["gaps"]["gap_pixels"]
    assert masks["bidirectional"].sum().item() == (
        reports["bidirectional"]["gap_pixels"] + reports["bidirectional"]["bridge_pixels"]
    )
    assert torch.all(masks["bidirectional"][masks["gaps"].bool()] == 1.0)


def test_stroke_edit_loss_zero_at_target_safe_empty_and_masked_grad():
    target = torch.full((2, 3, 8, 8), 0.25)
    mask = torch.zeros((2, 1, 8, 8))
    mask[0, 0, 3, 4] = 1.0
    mask[1, 0, 5, 2] = 1.0

    pred_exact = target.clone().requires_grad_(True)
    loss_exact = stroke_edit_loss(pred_exact, target, mask)
    assert loss_exact.item() == pytest.approx(0.0, abs=1e-7)
    loss_exact.backward()
    assert pred_exact.grad is not None and pred_exact.grad.abs().max().item() == pytest.approx(
        0.0, abs=1e-7
    )

    pred_empty = (target + 0.5).detach().requires_grad_(True)
    loss_empty = stroke_edit_loss(pred_empty, target, torch.zeros_like(mask))
    assert loss_empty.item() == 0.0
    loss_empty.backward()
    assert pred_empty.grad is not None and pred_empty.grad.abs().max().item() == 0.0

    pred_err = (target + 0.4).detach().requires_grad_(True)
    loss_err = stroke_edit_loss(pred_err, target, mask)
    assert loss_err.item() > 0.0
    loss_err.backward()
    assert pred_err.grad is not None
    grad_mag = pred_err.grad.abs().sum(dim=1, keepdim=True)
    assert torch.all(grad_mag[mask.bool()] > 0.0)
    assert grad_mag[~mask.bool()].max().item() == 0.0

    # Normalization over edited pixels keeps uniform per-pixel error independent of mask count.
    mask_one = torch.zeros_like(mask)
    mask_one[0, 0, 3, 4] = 1.0
    loss_one = stroke_edit_loss(target + 0.4, target, mask_one)
    assert loss_one.item() == pytest.approx(loss_err.item(), rel=1e-6)


def test_stage86b_config_validation_and_resume_guard():
    base = load_config(CFG_86B)
    assert base.training.stroke_loss_weight == 0.03
    assert base.training.save_dir == "runs/unified_palette_stage86b"

    ctrl = base.with_stroke_arm("control")
    gaps = base.with_stroke_arm("gaps")
    bi = base.with_stroke_arm("bidirectional")
    assert ctrl.training.stroke_loss_weight == 0.0
    assert gaps.training.stroke_loss_weight == 0.03
    assert bi.training.stroke_loss_weight == 0.03

    tuned = base.with_stroke_loss_weight(0.08).with_stroke_arm("gaps").with_save_dir("runs/custom")
    assert tuned.training.stroke_loss_weight == 0.08
    assert tuned.training.save_dir == "runs/custom"
    assert (
        base.with_stroke_loss_weight(0.08).with_stroke_arm("control").training.stroke_loss_weight
        == 0.0
    )
    with pytest.raises(ValueError, match="save_dir"):
        base.with_save_dir("   ")

    for bad in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="stroke_loss_weight"):
            base.with_stroke_loss_weight(bad)

    old = load_config("configs/unified_palette_stage85_train.yaml")
    with pytest.raises(ValueError, match="stroke_loss_weight requires training.stroke_arm"):
        old.with_stroke_loss_weight(25.0)

    # Resume guard blocks changing stroke_loss_weight, preserves legacy checkpoints with 0.0.
    from dataclasses import asdict

    saved_86 = asdict(load_config(CFG).with_stroke_arm("gaps").training)
    saved_86.pop("stroke_loss_weight")
    loop._validate_resume_schedule(saved_86, load_config(CFG).with_stroke_arm("gaps").training, 2)
    loop._validate_resume_schedule(asdict(gaps.training), gaps.training, 2)
    with pytest.raises(ValueError, match="stroke_loss_weight"):
        loop._validate_resume_schedule(saved_86, gaps.training, 2)
    with pytest.raises(ValueError, match="stroke_loss_weight"):
        loop._validate_resume_schedule(
            {**asdict(gaps.training), "stroke_loss_weight": 10.0}, gaps.training, 2
        )


def test_stage86b_train_loop_smoke_cpu(tmp_path: Path):
    art_dir = tmp_path / "art"
    art_dir.mkdir()
    canvas = np.full((64, 64, 3), 220, dtype=np.uint8)
    for y_pos in range(8, 56, 8):
        canvas[y_pos, 4:60] = 10
    for y_pos in range(12, 56, 8):
        canvas[y_pos, 4:60:2] = 10
    indices = (canvas[:, :, 0] < 100).astype(np.uint8)
    pa_path = art_dir / "lines.pixelart"
    save_pixelart(
        PixelArtImage(64, 64, "embedded", None, ["#dcdcdc", "#0a0a0a"], None, indices),
        pa_path,
    )
    manifest = tmp_path / "corpus.jsonl"
    manifest.write_text(json.dumps({"path": str(pa_path), "weight": 1.0}) + "\n", encoding="utf-8")

    base = load_config(CFG_86B)
    base.dataset.data_dir = str(manifest)
    base.dataset.epoch_length = 16
    base.dataset.pixelart_cache_mib = 8
    base.dataloader.batch_size = 4
    base.dataloader.num_workers = 0
    base.dataloader.persistent_workers = False
    base.dataloader.pin_memory = False
    base.dataloader.prefetch_factor = None
    base.model.base_channels = 8
    base.model.num_blocks = 1
    base.training.epochs = 1
    base.training.lr_decay_end_epoch = 2
    base.training.device = "cpu"
    base.training.amp = "off"
    base.training.save_dir = str(tmp_path / "run")

    init_ckpt = tmp_path / "init.pth"
    torch.manual_seed(0)
    torch.save({"model_state_dict": build_model(base.model).state_dict()}, init_ckpt)

    cfg_gaps_25 = base.with_stroke_arm("gaps")
    cfg_gaps_0 = base.with_stroke_loss_weight(0.0).with_stroke_arm("gaps")
    cfg_gaps_0.training.save_dir = str(tmp_path / "run_gaps_zero")
    cfg_ctrl = base.with_stroke_arm("control")

    for cfg in (cfg_gaps_25, cfg_gaps_0, cfg_ctrl):
        loop.train_loop(cfg, init_from=init_ckpt)

    m_25 = json.loads((Path(cfg_gaps_25.training.save_dir) / "training_metrics.json").read_text())
    m_0 = json.loads((Path(cfg_gaps_0.training.save_dir) / "training_metrics.json").read_text())
    m_ctrl = json.loads((Path(cfg_ctrl.training.save_dir) / "training_metrics.json").read_text())

    assert m_25["stroke_loss_weight"] == 0.03
    assert m_0["stroke_loss_weight"] == 0.0
    assert m_ctrl["stroke_loss_weight"] == 0.0

    assert m_25["last_gradients"]["nonfinite_grad_norms"] == 0
    assert m_25["last_gradients"]["skipped_updates"] == 0
    assert "stroke" in m_25["last_loss_components"]
    assert m_25["last_loss_components"]["stroke"] >= 0.0
    assert "stroke" not in m_0["last_loss_components"]
    assert "stroke" not in m_ctrl["last_loss_components"]

    s_25 = m_25["epoch_history"][-1]["strokes"]
    s_0 = m_0["epoch_history"][-1]["strokes"]
    assert s_25["base_sha256"] == s_0["base_sha256"]
    assert s_25["targets_sha256"] == s_0["targets_sha256"]
    assert s_25["gaps_sha256"] == s_0["gaps_sha256"]
    assert s_25["actual_sha256"] == s_0["actual_sha256"]

    # 4 steps -> 3 Pass-1 weighted steps + 1 skipped self-refine step; exact pixel conservation.
    sl = s_25["stroke_loss"]
    assert sl["weighted_steps"] == 3
    assert sl["skipped_self_refine_steps"] == 1
    assert 0 <= sl["weighted_nonempty_steps"] <= 3
    assert sl["weighted_pixels"] + sl["skipped_self_refine_pixels"] == s_25["events"].get(
        "gap_pixels", 0
    )
    assert "stroke_loss" not in s_0
    assert "stroke_loss" not in m_ctrl["epoch_history"][-1]["strokes"]
