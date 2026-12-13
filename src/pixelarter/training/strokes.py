"""Matched counterfactual input edits for the Stage 8.6 experiment."""

import hashlib
from collections import Counter

import numpy as np
import torch

from ..data.strokes import corrupt_strokes


class StrokeTrial:
    """Operate on collated CPU batches. Never consume the loader or model RNG."""

    def __init__(self, arm: str, seed: int, epoch: int):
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

    def apply(self, inputs, targets, valid):
        self._update(self.base, inputs)
        self._update(self.targets, targets)
        h, w = targets.shape[-2:]
        top, left = (inputs.shape[-2] - h) // 2, (inputs.shape[-1] - w) // 2
        centers = inputs[:, :, top : top + h, left : left + w]
        mask = torch.zeros((len(inputs), 1, h, w), dtype=torch.float32)
        batch_pixels = 0
        for i in range(len(inputs)):
            index = self.count
            self.count += 1
            rng = np.random.default_rng([self.seed, self.epoch, index])
            slot = rng.random()
            if self.arm == "control" or slot >= 0.5:
                continue
            bridge = slot >= 0.30
            if bridge and self.arm != "bidirectional":
                continue
            kind = "bridge" if bridge else "gap"
            self.events[kind + "_attempts"] += 1
            lengths = (1, 2) if bridge or rng.random() < 0.8 else (3, 4, 5)
            changed, events = corrupt_strokes(
                self._rgb(targets[i]),
                valid[i].numpy(),
                bridge=bridge,
                rng=rng,
                source=self._rgb(centers[i]),
                lengths=lengths,
                limit=3,
            )
            if not events:
                continue
            # Only touch the selected cells, including for non-quantized inputs.
            points = [point for event in events for point in event.path()[1:-1]]
            yy, xx = np.array(points).T
            centers[i, :, yy, xx] = torch.from_numpy(changed[yy, xx]).float().T / 255
            mask[i, 0, yy, xx] = 1.0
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
        self._update(self.actual, inputs)
        self.last_mask = mask
        self.last_mask_pixels = batch_pixels
        return inputs, targets

    def finish_step(self, *, applied: bool, self_refine: bool, active: bool) -> None:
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
        return data
