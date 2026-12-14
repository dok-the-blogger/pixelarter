"""Preflight with production transforms and trial logic. No optimizer updates."""

import hashlib
import math
import random
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..config import load_config
from ..data.corpus import load_manifest_entries
from . import loop
from .strokes import StrokeTrial

ARMS = {
    "ctrl_gaps0": ("gaps", 0, 0),
    "ref_gaps03": ("gaps", 0.03, 0),
    "prot_gaps03": ("protected", 0.03, 0.03),
    "bal_gaps03": ("balanced", 0.03, 0.03),
}
RECIPE = Path(__file__).resolve().parents[3] / "configs/unified_palette_stage86c_train.yaml"


def verified_corpus(manifest, manifest_sha256, corpus_sha256):
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != manifest_sha256:
        raise ValueError("Wrong training manifest")
    paths = [p for p, _ in load_manifest_entries(manifest)]
    if len(set(paths)) != len(paths):
        raise ValueError("Repeated training file")
    digest = hashlib.sha256()
    for p in paths:
        rel = p.resolve().relative_to(manifest.parent.parent.resolve()).as_posix()
        digest.update(rel.encode() + bytes(1) + hashlib.sha256(p.read_bytes()).digest())
    if digest.hexdigest() != corpus_sha256:
        raise ValueError("Training dataset mismatch")
    return paths


def _numpy_batch(samples):
    # The transported arrays are identical to default_collate. This also
    # permits a four-worker CPU audit without a shared-memory socket.
    return tuple(np.stack(v) for v in zip(*samples, strict=True))


def _loader(config):
    device = torch.device("cpu")
    ds = loop._training_dataset(config.with_stroke_arm("gaps"), None, "preflight", None, None)
    loop._seed_rng(config.training.seed, device)
    loader, _ = loop._build_dataloader(ds, config.dataloader, device)
    loader.collate_fn = _numpy_batch
    return loader


def _batch(rows):
    return tuple(torch.from_numpy(x) for x in rows)


def _finish(trial, step, edit, protect):
    skip = step % loop.SELF_REFINE_EVERY_N_STEPS == 0
    trial.finish_step(
        applied=not skip, self_refine=skip, active=bool(edit), protecting=bool(protect)
    )


def replay(config, loader):
    """Replay the same unedited batches on each arm, once per epoch."""
    epochs = []
    seen = {k: defaultdict(set) for k in ARMS}
    for epoch in range(config.training.epochs):
        trials = {
            k: StrokeTrial(arm, config.training.seed, epoch, config.training.stroke_sampling)
            for k, (arm, _, _) in ARMS.items()
        }
        balanced = trials["bal_gaps03"]
        batches = (_batch(b) for b in loader)
        for step, batch in enumerate(balanced.batches(batches, loop.SELF_REFINE_EVERY_N_STEPS), 1):
            for name, (_, edit, protect) in ARMS.items():
                trial = trials[name]
                args = batch[1:] if trial is balanced else batch[1:4]
                trial.apply(batch[0].clone(), *args)
                if trial.last_protect is not None and torch.any(
                    trial.last_mask * trial.last_protect
                ):
                    raise ValueError("Overlapping synthetic edit and protection")
                _finish(trial, step, edit, protect)
        reports = {k: trial.report() for k, trial in trials.items()}
        check_matches(reports, config.dataset.epoch_length)
        epochs.append(reports)
        for k, trial in trials.items():
            for metric, values in trial.seen.items():
                seen[k][metric].update(values)
    return {
        "epochs": epochs,
        "unique": {k: {m: len(s) for m, s in v.items()} for k, v in seen.items()},
        "totals": {
            k: dict(sum((Counter(e[k]["events"]) for e in epochs), Counter())) for k in ARMS
        },
    }


def check_matches(reports, n):
    for key in ("base", "targets", "visibility", "order", "gaps", "actual", "edit"):
        names = list(ARMS)[:2] if key in ("gaps", "actual", "edit") else list(ARMS)
        if len({reports[k][key + "_sha256"] for k in names}) != 1:
            raise ValueError("Mismatch in " + key)
    for row in reports.values():
        if row["samples"] != n:
            raise ValueError("Incomplete stream")


def _norm(loss, model):
    gradients = torch.autograd.grad(
        loss,
        tuple(p for p in model.parameters() if p.requires_grad),
        retain_graph=True,
        allow_unused=True,
    )
    norm = torch.stack([g.float().norm() for g in gradients if g is not None]).norm().item()
    if not math.isfinite(norm):
        raise ValueError("Non-finite gradient")
    return norm


def _loss_probe(model, config, inputs, targets, trial, edit, protect):
    t = config.training
    device = inputs.device
    h, w = targets.shape[-2:]
    y, x = (inputs.shape[-2] - h) // 2, (inputs.shape[-1] - w) // 2
    region = (slice(None), slice(None), slice(y, y + h), slice(x, x + w))
    outputs, mid, barrier = loop._forward_train_batch(
        model,
        inputs,
        targets,
        None,
        in_hs=y,
        in_ws=x,
        th=h,
        tw=w,
        uses_polish=True,
        uses_unified_aux=True,
        fixed_draws=True,
    )
    pred, aux = outputs[region].float(), mid[region].float()
    _, criterion = loop._build_criterion(config, device)
    base = criterion.forward_with_components(pred, targets)[0] + loop._unified_rgb_auxiliary(
        loop.CraftFlatCoherentLoss().to(device),
        pred,
        aux,
        inputs[region],
        targets,
        t.preservation_weight,
        t.preservation_ring_mult,
        {},
    )
    if barrier is not None:
        base = base + loop.UNIFIED_CONTOUR_AUX_WEIGHT * F.binary_cross_entropy(
            barrier[region].float().clamp(1e-6, 1 - 1e-6), loop._target_contour_mask(targets)
        )
    terms = {"base": base}
    for key, weight, mask in (
        ("edit", edit, trial.last_mask),
        ("protect", protect, trial.last_protect),
    ):
        if weight:
            terms[key] = weight * (
                loop.stroke_edit_loss(pred, targets, mask)
                + loop.UNIFIED_STEM_AUX_WEIGHT * loop.stroke_edit_loss(aux, targets, mask)
            )
    norms = {k: _norm(v, model) for k, v in terms.items()}
    norms["total"] = _norm(sum(terms.values()), model)
    return norms


@contextmanager
def _random_state():
    py, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng():
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


def probe_gradients(parent, manifest, *, config_path=RECIPE):
    """Fixed, independent CPU sample of 32 mini-batches, forward/backward on Lab device.

    Reuse identical clean draws for each branch. Report parameter norms of the
    weighted terms, before clipping. Never call step() or write model state.
    """
    config = load_config(config_path)
    config.dataset.data_dir = str(manifest)
    config.dataloader.num_workers = 0
    seed = config.training.seed
    device = next(parent.parameters()).device
    rows = {}
    with _random_state(), torch.enable_grad():
        np.random.seed(seed)
        sample = list(islice(_loader(config), 32))
        for name, (arm, edit, protect) in ARMS.items():
            trial = StrokeTrial(arm, seed, 0, config.training.stroke_sampling)
            stream = trial.batches((_batch(b) for b in sample), loop.SELF_REFINE_EVERY_N_STEPS)
            values = []
            for step, batch in enumerate(stream, 1):
                inputs, targets = trial.apply(batch[0].clone(), *batch[1:])
                if step % loop.SELF_REFINE_EVERY_N_STEPS:
                    torch.manual_seed(seed + step)
                    values.append(
                        _loss_probe(
                            parent,
                            config,
                            inputs.to(device),
                            targets.to(device),
                            trial,
                            edit,
                            protect,
                        )
                    )
                _finish(trial, step, edit, protect)
            rows[name] = {
                "norms": values,
                "clipped": sum(v["total"] > config.training.max_grad_norm for v in values),
                "samples": len(values),
                "strokes": trial.report(),
            }
    check_matches({k: r["strokes"] for k, r in rows.items()}, sum(len(b[0]) for b in sample))
    return rows
