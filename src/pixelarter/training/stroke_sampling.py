"""Long interior sampling. Never modify the loader order or consume its RNG."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice

import numpy as np

from ..data.strokes import _fade
from .stroke_geometry import batch_candidates


def _fractions(length, rng, settings):
    if length <= 2:
        if rng.random() >= settings.short_trace_probability:
            return None
        return [rng.uniform(*settings.short)] * length
    edge, center = rng.uniform(*settings.edge), rng.uniform(*settings.center)
    return [
        edge + (center - edge) * min(i, length - 1 - i) / ((length - 1) // 2) for i in range(length)
    ]


def _planned_color(truth, event, rng, settings, clean, counts):
    fractions = _fractions(event.length, rng, settings) if event.kind == "interior" else None
    if fractions is None and clean:
        counts["clean_erase_rejected"] += 1
        return None
    side = int(rng.integers(2))
    ink = truth[event.at(0)]
    fill = [truth[event.sides(i)[side]] for i in range(1, event.length + 1)]
    if fractions is not None:
        fill = [_fade(ink, bg, q) for bg, q in zip(fill, fractions, strict=True)]
        if any(c is None for c in fill):
            counts["unrepresentable_trace"] += 1
            return None
    return fill


def _choose(routes, valid, counts):
    selected = []
    available = valid.copy()
    for event, fill in routes:
        if not all(available[p] for p in event.path()):
            counts["spacing_conflict"] += 1
            continue
        selected.append((event, fill))
        for y, x in event.path():
            available[y - 1 : y + 2, x - 1 : x + 2] = False
        if len(selected) == 3:
            break
    return selected


@dataclass
class Window:
    index: int
    work: int
    key: tuple
    slot: bool
    long: bool
    faded: bool
    longer: list
    shorter: list
    rank: float


def _window(i, meta, truth, same, clean, visible, events, rng_key, cfg, stats):
    """Test path cleanliness independently of spacing and fade quantization."""
    rng = np.random.default_rng(rng_key)
    slot = rng.random() < 0.30
    long = slot and rng.random() >= 1 - cfg.long_probability
    geom, colors, tie = (np.random.default_rng([*rng_key, s]) for s in (1, 2, 3))
    geom.shuffle(events)
    before = after = False
    short_routes, long_routes = [], []
    for e in events:
        target = e.kind == "interior" and e.length >= 3
        before |= target
        if target:
            stats["long_paths"] += 1
        if not all(same[p] for p in e.path()):
            stats["dirty_path_rgb8"] += 1
            if target:
                stats["long_dirty_path_rgb8"] += 1
            continue
        after |= target
        fill = _planned_color(truth, e, colors, cfg, clean, stats)
        if fill is not None:
            (long_routes if e.length >= 3 else short_routes).append((e, fill))
    long_routes.sort(key=lambda pair: pair[0].kind != "interior")
    has_trace = bool(long_routes and long_routes[0][0].kind == "interior")
    work, pool, y, x = meta
    key = (work, y, x)
    return (
        Window(
            i,
            work,
            key,
            slot,
            long,
            has_trace,
            _choose(long_routes, visible, stats),
            _choose(short_routes, visible, stats),
            tie.random(),
        ),
        before,
        after,
    )


@dataclass
class Quota:
    windows: list
    attempts: int
    long: int
    demand: int
    spare: int


def _redistribute(groups, counts):
    """Exchange length labels only. Preserve pool, step type and the slots in every batch."""
    for quotas in groups.values():
        for dst in quotas:
            if dst.long >= dst.demand:
                continue
            for src in quotas:
                if not src.spare:
                    continue
                moved = min(src.spare, dst.demand - dst.long)
                dst.long += moved
                src.long -= moved
                src.spare -= moved
                counts["length_swaps"] += moved
                if dst.demand == dst.long:
                    break


def _assign(quota, out, counts):
    used, works = set(), set()
    for length, total in (("long", quota.long), ("short", quota.attempts - quota.long)):
        counts[length + "_attempts"] += total
        for _ in range(total):
            candidates = [
                w
                for w in quota.windows
                if w.key not in used and (w.longer if length == "long" else w.shorter)
            ]
            if not candidates:
                counts[length + "_unassigned"] += 1
                continue
            best = min(
                candidates,
                key=lambda w: (length == "long" and not w.faded, w.work in works, w.rank),
            )
            used.add(best.key)
            works.add(best.work)
            out[best.index] = best.longer if length == "long" else best.shorter


def _plan(batch, offset, seed, epoch, cfg, seen):
    inputs, targets, valid, meta = batch
    h, w = targets.shape[-2:]
    y, x = (inputs.shape[-2] - h) // 2, (inputs.shape[-1] - w) // 2
    centers = inputs[:, :, y : y + h, x : x + w]
    truth = (targets.permute(0, 2, 3, 1) * 255).round().byte().numpy()
    same = ((centers * 255).round() == (targets * 255).round()).all(1).numpy()
    clean = (centers == targets).flatten(1).all(1).tolist()
    routes = batch_candidates(truth, valid.numpy())
    stats = Counter()
    pools = defaultdict(list)
    for i, row in enumerate(meta.tolist()):
        win, before, after = _window(
            i,
            row,
            truth[i],
            same[i],
            clean[i],
            valid[i].numpy(),
            routes[i],
            [seed, epoch, offset + i],
            cfg,
            stats,
        )
        for stage, flag in (("geometry", before), ("rgb8", after), ("representable", win.faded)):
            if flag:
                stats[stage + "_windows"] += 1
                seen[stage].add(win.key)
        pools[row[1]].append(win)
    quotas = {}
    for pool, windows in pools.items():
        attempts = sum(w.slot for w in windows)
        long = sum(w.long for w in windows)
        demand = min(attempts, len({w.key for w in windows if w.faded}))
        stats["strict_bound"] += min(long, demand)
        stats["slot_bound"] += demand
        # A short slot can receive a spare long label from the same pool.
        quotas[pool] = Quota(windows, attempts, long, demand, max(0, long - demand))
    return quotas, stats


def scheduled_batches(batches, trial, refine_every):
    """Bounded lookahead. No target coordinates are supplied to the model."""
    iterator = iter(batches)
    step = offset = 0
    while group := list(islice(iterator, trial.settings.quota_steps)):
        groups = defaultdict(list)
        pending = []
        for batch in group:
            step += 1
            quotas, stats = _plan(
                batch, offset, trial.seed, trial.epoch, trial.settings, trial.seen
            )
            offset += len(batch[0])
            for pool, q in quotas.items():
                groups[pool, step % refine_every == 0].append(q)
            pending.append((batch, quotas, stats))
        _redistribute(groups, trial.events)
        for batch, quotas, stats in pending:
            plan = {}
            for q in quotas.values():
                _assign(q, plan, stats)
                stats["allocated_bound"] += min(q.demand, q.long)
            stats["gap_attempts"] = stats["long_attempts"] + stats["short_attempts"]
            trial.events.update(stats)
            yield (*batch, plan)
