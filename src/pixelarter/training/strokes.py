"""Matched counterfactual input edits for the Stage 8.6 experiment."""

import hashlib
from collections import Counter, defaultdict

import numpy as np
import torch

from ..config import PROTECTED_ARMS
from ..data.strokes import corrupt_strokes
from .stroke_geometry import protection_sources
from .stroke_sampling import scheduled_batches


class StrokeTrial:
    """Operate on collated CPU batches. Never consume the loader or model RNG."""

    def __init__(self, arm: str, seed: int, epoch: int, settings=None):
        self.settings = settings
        self.visibility = hashlib.sha256()
        self.order = hashlib.sha256()
        self.edits = hashlib.sha256()
        self.protection = hashlib.sha256()
        self.seen = defaultdict(set)
        self.protect_stats = Counter()
        self.last_protect = None
        self._step_faded = []
        self._step_counts = Counter()
        self._step_sources = {}
        self.arm, self.seed, self.epoch = arm, seed, epoch
        self.count = 0
        self.events = Counter()
        self.base = hashlib.sha256()
        self.targets = hashlib.sha256()
        self.gaps = hashlib.sha256()
        self.actual = hashlib.sha256()
        self.last_mask: torch.Tensor | None = None
        self.last_mask_pixels = 0
        self.weighted_steps = 0
        self.weighted_nonempty_steps = 0
        self.weighted_pixels = 0
        self.skipped_self_refine_steps = 0
        self.skipped_self_refine_pixels = 0

    @staticmethod
    def _update(digest, tensor):
        digest.update(memoryview(tensor.contiguous().numpy()).cast("B"))

    def batches(self, iterable, refine_every):
        if self.arm == "balanced":
            return scheduled_batches(iterable, self, refine_every)
        return iterable

    def _legacy(self, index, target, visible, center, clean):
        rng = np.random.default_rng([self.seed, self.epoch, index])
        slot = rng.random()
        bridge = slot >= 0.30
        if self.arm == "control" or slot >= 0.5 or (bridge and self.arm != "bidirectional"):
            return []
        self.events["bridge_attempts" if bridge else "gap_attempts"] += 1
        lengths = (1, 2) if bridge or rng.random() < 0.8 else (3, 4, 5)
        if self.settings:
            self.events["short_attempts" if lengths[0] == 1 else "long_attempts"] += 1
        changed, events = corrupt_strokes(
            self._rgb(target),
            visible.numpy(),
            bridge=bridge,
            rng=rng,
            source=self._rgb(center),
            lengths=lengths,
            limit=3,
        )
        selected = []
        for e in events:
            if self.arm == "protected" and clean and not (e.kind == "interior" and e.length > 2):
                self.events["clean_erase_rejected"] += 1
                continue
            selected.append((e, [changed[pt] for pt in e.path()[1:-1]]))
        return selected

    def _preserve(self, valid, truth, untouched, centers, mask):
        visible = valid.numpy()
        sources = protection_sources(truth, visible)
        current = (centers.permute(0, 2, 3, 1) * 255).round().byte().numpy()
        eligible = untouched & visible & (current == truth).all(-1) & ~mask[:, 0].bool().numpy()
        keep = eligible & np.logical_or.reduce(list(sources.values()))
        self.last_protect = torch.from_numpy(keep[:, None]).float()
        self._update(self.protection, self.last_protect)
        self._step_sources = {
            name: int((region & eligible).sum()) for name, region in sources.items()
        }
        self._step_sources["union"] = int(keep.sum())
        self._step_sources["overlap"] = sum(self._step_sources[k] for k in sources) - int(
            keep.sum()
        )

    def _record(self, meta, clean, events, target, points, colors):
        work, pool, y, x = meta
        key = (work, y, x)
        self.seen["edited"].add(key)
        self.seen["works"].add(work)
        self.events["edited_clean" if clean else "edited_degraded"] += 1
        self.events["art_windows" if pool else "base_windows"] += 1
        by_point = dict(zip(points, colors, strict=True))
        for e in events:
            trace = (
                all(
                    not np.array_equal(by_point[e.at(k)], target[e.sides(k)[0]])
                    for k in range(1, e.length + 1)
                )
                if e.kind == "interior"
                else False
            )
            name = f"{e.kind}_{e.length}px_{'trace' if trace else 'erase'}_{'art' if pool else 'base'}_{'clean' if clean else 'degraded'}"
            self._step_counts[name] += 1
            self.events[name] += 1
        faded = [e for e in events if e.kind == "interior" and e.length >= 3]
        if faded:
            self._step_faded.append(key)
            self.seen["faded"].add(key)
            self.seen["faded_works"].add(work)
            self.events["faded_windows"] += 1
            self.events["faded_pixels"] += sum(e.length for e in faded)

    def apply(self, inputs, targets, valid, meta=None, plan=None):
        self._start(inputs, targets, valid, meta, plan)
        h, w = targets.shape[-2:]
        top, left = (inputs.shape[-2] - h) // 2, (inputs.shape[-1] - w) // 2
        centers = inputs[:, :, top : top + h, left : left + w]
        mask = torch.zeros((len(inputs), 1, h, w), dtype=torch.float32)
        clean = (centers == targets).flatten(1).all(1).tolist()
        if self.settings:
            self.events["initially_clean"] += sum(clean)
        if self.arm in PROTECTED_ARMS:
            truth = (targets.permute(0, 2, 3, 1) * 255).round().byte().numpy()
            untouched = ((centers * 255).round() == (targets * 255).round()).all(1).numpy()
        batch_pixels = 0
        self._step_faded = []
        self._step_counts.clear()
        for i in range(len(inputs)):
            index = self.count
            self.count += 1
            edits = (
                plan.get(i, [])
                if plan is not None
                else self._legacy(index, targets[i], valid[i], centers[i], clean[i])
            )
            if not edits:
                continue
            events = [e for e, _ in edits]
            bridge = events[0].kind in ("parallel", "dotted", "dashed")
            kind = "bridge" if bridge else "gap"
            points = [point for event in events for point in event.path()[1:-1]]
            colors = [pixel for _, fill in edits for pixel in fill]
            yy, xx = np.array(points).T
            centers[i, :, yy, xx] = torch.from_numpy(np.asarray(colors)).float().T / 255
            mask[i, 0, yy, xx] = 1.0
            if self.settings:
                self._record(
                    meta[i].tolist(), clean[i], events, self._rgb(targets[i]), points, colors
                )
            batch_pixels += len(points)
            self.events[kind + "_patches"] += 1
            self.events[kind + "_pixels"] += len(points)
            for event in events:
                self.events[f"{kind}_{event.length}px"] += 1
                self.events[f"{kind}_{event.kind}"] += 1
                if event.kind == "interior" and event.length > 2:
                    self.events["gap_faded"] += 1
            if not bridge:
                self.gaps.update(index.to_bytes(8, "little"))
                self._update(self.gaps, centers[i])
        if self.arm in PROTECTED_ARMS:
            self._preserve(valid, truth, untouched, centers, mask)
        self._update(self.edits, mask)
        self._update(self.actual, inputs)
        self.last_mask = mask
        self.last_mask_pixels = batch_pixels
        return inputs, targets

    def finish_step(
        self, *, applied: bool, self_refine: bool, active: bool, protecting: bool = False
    ) -> None:
        if self.settings and applied and active:
            self.seen["effective_faded"].update(self._step_faded)
            self.events["effective_faded_windows"] += len(self._step_faded)
            self.events.update({"effective_" + k: v for k, v in self._step_counts.items()})
        if self.last_protect is not None:
            for name, n in self._step_sources.items():
                self.protect_stats[name + "_pixels"] += n
                self.protect_stats[name + "_steps"] += int(n > 0)
            if applied and protecting:
                self.protect_stats["weighted_steps"] += 1
                self.protect_stats["weighted_pixels"] += self._step_sources["union"]
                self.protect_stats["weighted_nonempty_steps"] += int(
                    self._step_sources["union"] > 0
                )
            elif self_refine:
                self.protect_stats["skipped_self_refine_pixels"] += self._step_sources["union"]
            self.last_protect = None
            self._step_sources = {}
        self._step_faded = []
        self._step_counts.clear()
        if active:
            if applied:
                self.weighted_steps += 1
                if self.last_mask_pixels > 0:
                    self.weighted_nonempty_steps += 1
                    self.weighted_pixels += self.last_mask_pixels
            elif self_refine:
                self.skipped_self_refine_steps += 1
                self.skipped_self_refine_pixels += self.last_mask_pixels
        self.last_mask = None
        self.last_mask_pixels = 0

    @staticmethod
    def _rgb(t):
        return (t.permute(1, 2, 0) * 255).round().byte().numpy()

    def report(self):
        data = {
            "arm": self.arm,
            "samples": self.count,
            "events": dict(self.events),
            "base_sha256": self.base.hexdigest(),
            "targets_sha256": self.targets.hexdigest(),
            "gaps_sha256": self.gaps.hexdigest(),
            "actual_sha256": self.actual.hexdigest(),
        }
        if self.weighted_steps or self.skipped_self_refine_steps:
            data["stroke_loss"] = {
                "weighted_steps": self.weighted_steps,
                "weighted_nonempty_steps": self.weighted_nonempty_steps,
                "weighted_pixels": self.weighted_pixels,
                "skipped_self_refine_steps": self.skipped_self_refine_steps,
                "skipped_self_refine_pixels": self.skipped_self_refine_pixels,
            }
        if self.settings:
            data.update(
                visibility_sha256=self.visibility.hexdigest(),
                order_sha256=self.order.hexdigest(),
                edit_sha256=self.edits.hexdigest(),
                unique={key: len(values) for key, values in self.seen.items()},
            )
            if self.arm in PROTECTED_ARMS:
                data.update(
                    protect_sha256=self.protection.hexdigest(), protection=dict(self.protect_stats)
                )
        return data

    def _start(self, inputs, targets, valid, meta, plan):
        if self.arm == "balanced" and plan is None:
            raise ValueError("Use trial.batches for balanced sampling")
        if self.settings and meta is None:
            raise ValueError("Missing work/pool metadata")
        self._update(self.visibility, valid)
        if meta is not None:
            self._update(self.order, meta)
        self._update(self.base, inputs)
        self._update(self.targets, targets)
