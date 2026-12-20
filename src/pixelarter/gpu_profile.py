"""Build an offline GPU planner from one or more Stage 9 BF16 training configs.

All tensors are metadata-only. No model weights, datasets, GPU or provider API needed.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from pixelarter.config import ModelConfig, load_config
from pixelarter.models.factory import build_model

MODES = {"full": True, "partial": "partial", "off": False}


def completed_reference(status: dict, profiles: list[dict]) -> dict:
    """Extract aggregate timing from a closed, complete single-arm Secure Pod."""
    matrix = status["matrix"]
    stats = status["telemetry"]
    policy = status["policy"]
    matched = next((p for p in profiles if p["sha256"] == matrix["config_sha256"]), None)
    if (
        matched is None
        or policy["cloud"] != "SECURE"
        or status["state"] not in {"verified", "delivery_pending"}
        or status["pod_removed"] is not True
        or stats["incomplete"] is not False
        or len(matrix["arms"]) != 1
        or matrix["arms"][0]["args"] != []
        or (policy.get("recovery") or {}).get("resume") is not None
        or not (stats["epoch_samples"] == matrix["epochs"] == status["last_epoch"] > 0)
    ):
        raise ValueError("Expected a matching, completed single-arm training run without overrides")
    epochs = stats["epoch_samples"]
    mean = stats["mean_epoch_seconds"]
    paid = stats["rental_seconds"]
    if not all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in (mean, paid)):
        raise ValueError("Missing measured times")
    extra = paid - mean * epochs
    if extra < -1:
        raise ValueError("Training time exceeds total paid time")
    return {
        "sha256": matched["sha256"],
        "gpu": policy["gpu_id"],
        "mode": matched["defaultMode"],
        "epochSeconds": mean,
        "observed": epochs,
        "fixedSeconds": max(0, extra),
        "overhead": 0,
        "disk": 0.02,
        "fixedUSD": policy["fixed_cost_cents"] / 100,
        "deadline": policy["reserved_paid_seconds"] / 3600,
        "budget": policy["max_total_cents"] / 100,
        "note": (
            f"Полная аренда за {epochs} эпох заняла {paid} с. Затраты времени сверх вычислений "
            "отнесены к разовым. Для другой длины обучения уточните затраты на эпоху."
        ),
    }


def _conv_ops(weight, out) -> int:
    # weight.shape[1] already accounts for groups (including depthwise convolutions).
    return 2 * weight.numel() * out.shape[0] * out.shape[2] * out.shape[3]


class GraphWork(TorchDispatchMode):
    """Group arithmetic and logical tensor traffic by arithmetic intensity.

    Each group is [floating point operations, bytes]. Count checkpoint replay by
    tracing backward itself. A view is free, an in-place update reads and writes.
    This is a proxy for work, not a hardware memory-traffic measurement.
    """

    def __init__(self):
        super().__init__()
        self.groups = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        op = func.overloadpacket
        aten = torch.ops.aten
        if op in (aten.empty, aten.empty_strided, aten.empty_like, aten.new_empty):
            return result
        inputs = [x for x in tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
        outputs = [x for x in tree_leaves(result) if isinstance(x, torch.Tensor)]
        if not outputs:
            return result
        if not func._schema.is_mutable:
            src = {x.untyped_storage()._cdata for x in inputs}
            if all(x.untyped_storage()._cdata in src for x in outputs):
                return result

        ops = 0
        if op in (aten.convolution, aten._convolution):
            if args[6]:
                raise ValueError("Transposed convolutions are unsupported")
            ops = _conv_ops(args[1], result)
        elif op == aten.convolution_backward:
            # Each requested data / weight gradient has the forward MAC count.
            # Do not expand depthwise filters into dense ones for the weight gradient.
            ops = _conv_ops(args[2], args[0]) * sum(args[10][:2])
        elif op in (aten.mm, aten.bmm, aten.addmm):
            ops = 2 * result.numel() * args[-1].shape[-2]
        traffic = sum(x.numel() * x.element_size() for x in inputs + outputs)
        if traffic:
            self.groups[round(ops / traffic, 6)] += traffic
        return result


def trace(model_config: ModelConfig, batch: int, size: int, mode: str) -> dict:
    """Trace train-mode forward and backward, excluding loss, optimizer and loader."""

    with FakeTensorMode():
        model = build_model(replace(model_config, gradient_checkpointing=MODES[mode])).train()
        excluded = {t.untyped_storage()._cdata for t in (*model.parameters(), *model.buffers())}
        saved = {}

        def pack(tensor):
            storage = tensor.untyped_storage()
            if storage._cdata not in excluded:
                saved[storage._cdata] = storage.nbytes()
            return tensor

        raw = torch.empty(batch, 3, size, size)
        source = torch.empty_like(raw)
        mask = torch.empty(batch, 1, size, size)
        palette = torch.empty(batch, 64, 5)
        refine = torch.empty(batch)
        with GraphWork() as work:
            with (
                torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t),
                torch.autocast("cpu", dtype=torch.bfloat16),
            ):
                outputs = model.forward_train_aux(
                    raw,
                    source_rgb=source,
                    visible_mask=mask,
                    palette=palette,
                    refine_mode=refine,
                    hard_gate=False,
                    return_coarse=True,
                )
            sum(x.float().sum() for x in outputs).backward()
        return {
            "savedBytes": sum(saved.values()),
            "groups": [[round(ratio * n), n] for ratio, n in sorted(work.groups.items())],
        }


def profile(path: Path) -> dict:
    config = load_config(str(path))
    model = config.model
    if (
        model.name != "selective_multiscale_refiner_cnn"
        or config.training.amp != "bf16"
        or not config.training.loss.startswith("selective_refiner_")
    ):
        raise ValueError("Expected a Stage 9 selective refiner with BF16")
    default = model.gradient_checkpointing
    if default is None:
        default = model.num_blocks >= 24
    batch = config.dataloader.batch_size
    size = config.dataset.input_size
    return {
        "name": path.stem.removeprefix("selective_refiner_").removesuffix("_train"),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "defaultMode": next(key for key, value in MODES.items() if default == value),
        "batch": batch,
        "input": size,
        "target": config.dataset.target_size,
        "channels": model.base_channels,
        "blocks": model.num_blocks,
        "epochs": config.training.epochs,
        "samples": config.dataset.epoch_length,
        "torch": str(torch.__version__),
        "modes": {mode: trace(model, batch, size, mode) for mode in MODES},
    }
