"""Local checks. All real tensors here use a small CPU model."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from pixelarter.config import ModelConfig, load_config
from pixelarter.gpu_profile import MODES, _conv_ops, profile, trace
from pixelarter.models.factory import build_model

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "selective_refiner_stage9e_train.yaml"


@pytest.mark.parametrize("invalid", [1, 0, "false", "true", "never", [], {}])
def test_config_rejects_ambiguous_modes(invalid):
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        replace(load_config(str(CONFIG)).model, gradient_checkpointing=invalid)
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        ModelConfig(gradient_checkpointing=True)


@torch.random.fork_rng(devices=[])
def test_checkpoint_mode_is_execution_only(tmp_path):
    torch.manual_seed(42)
    cfg = replace(load_config(str(CONFIG)).model, base_channels=32)
    original = build_model(cfg).train()
    assert original.gradient_checkpointing and not original.partial_checkpointing
    raw, src = torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16)
    pal = torch.rand(2, 64, 5)

    def step(net):
        result = net.forward_train_aux(
            raw,
            source_rgb=src,
            palette=pal,
            refine_mode=torch.tensor([1.0, 0.0]),
            visible_mask=torch.ones(2, 1, 16, 16),
            return_coarse=True,
        )
        sum(x.square().mean() for x in result).backward()
        return result

    reference = step(original)
    for mode in ("partial", "false", "true"):
        path = tmp_path / "mode.yaml"
        text = CONFIG.read_text(encoding="utf-8").replace(
            "model:\n", f"model:\n  gradient_checkpointing: {mode}\n"
        )
        path.write_text(text, encoding="utf-8")
        net = build_model(replace(load_config(str(path)).model, base_channels=32)).train()
        assert net.partial_checkpointing == (mode == "partial")
        assert net.gradient_checkpointing == (mode != "false")
        net.load_state_dict(original.state_dict(), strict=True)
        assert all(torch.equal(a, b) for a, b in zip(step(net), reference, strict=True))
        for p, q in zip(original.parameters(), net.parameters(), strict=True):
            assert (p.grad is None and q.grad is None) or torch.equal(p.grad, q.grad)


def test_memory_and_work_tradeoff():
    cfg = replace(load_config(str(CONFIG)).model, base_channels=32)
    results = [trace(cfg, 2, 32, key) for key in MODES]
    saved = [r["savedBytes"] for r in results]
    flops = [sum(group[0] for group in r["groups"]) for r in results]
    assert 0 < saved[0] < saved[1] < saved[2]
    assert flops[0] > flops[1] > flops[2] > 0


def test_no_dense_expansion_of_depthwise_convolution():
    assert _conv_ops(torch.empty(8, 1, 3, 3), torch.empty(2, 8, 10, 10)) == 2 * 8 * 9 * 2 * 10 * 10


def test_other_architectures_are_not_mispriced():
    with pytest.raises(ValueError, match="Stage 9"):
        profile(ROOT / "configs" / "unified_palette_stage87_train.yaml")


def test_completed_reference_isolated_and_exact():
    from pixelarter.gpu_profile import completed_reference

    profiles = [{"sha256": "digest", "defaultMode": "full"}]
    status = {
        "state": "verified",
        "pod_removed": True,
        "run_id": "private",
        "last_epoch": 8,
        "matrix": {"config_sha256": "digest", "arms": [{"args": []}], "epochs": 8},
        "telemetry": {
            "epoch_samples": 8,
            "incomplete": False,
            "mean_epoch_seconds": 70,
            "rental_seconds": 600,
            "pod_id": "private",
        },
        "policy": {
            "cloud": "SECURE",
            "gpu_id": "example",
            "reserved_paid_seconds": 3600,
            "fixed_cost_cents": 10,
            "max_total_cents": 500,
        },
    }
    ref = completed_reference(status, profiles)
    assert ref["fixedSeconds"] == 40
    assert ref["epochSeconds"] == 70 and ref["mode"] == "full"
    assert "private" not in str(ref)
    for invalid in (
        {"state": "running"},
        {"pod_removed": False},
        {"last_epoch": 7},
        {"matrix": {**status["matrix"], "config_sha256": "other"}},
        {"policy": {**status["policy"], "recovery": {"resume": {"epoch": 2}}}},
        {"matrix": {**status["matrix"], "arms": [{"args": ["--custom"]}]}},
        {"telemetry": {**status["telemetry"], "rental_seconds": 5}},
        {"telemetry": {**status["telemetry"], "mean_epoch_seconds": float("nan")}},
    ):
        with pytest.raises(ValueError):
            completed_reference({**status, **invalid}, profiles)
