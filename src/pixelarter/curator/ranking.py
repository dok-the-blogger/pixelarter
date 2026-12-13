"""Deterministic coverage gaps, Lab-guided priorities and human feedback."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict, deque

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from pixelarter.curator.library import canonical
from pixelarter.curator.vision import features, group

RATINGS = {"star": 1.0, "more": 0.85, "use": 0.55, "reject": 0.0}
TECHNIQUES = {
    "Дизеринг": ("dither_ratio", 0.005),
    "Диагонали": ("diagonal_ratio", 0.04),
    "Одиночные пиксели": ("isolated_ratio", 0.04),
    "Тонкие штрихи": ("gap_density", 0.01),
    "Длинные штрихи": ("long_density", 0.003),
    "Сложные переходы": ("transition_bits", 5.0),
}


def lab_signals(report, model):
    """Use only measurements with real denominators, never missing metrics as zero recall."""
    if not report:
        return {}
    strokes = (report.get("strokes") or {}).get("models", {}).get(model, {})
    single = next(
        (
            x["single_pixel"]
            for x in (report.get("paired") or {}).get("leaderboard", [])
            if x["alias"] == model and x.get("single_pixel")
        ),
        {},
    )
    data = {}
    for name, key in (("Длинные штрихи", "gap_long"), ("Тонкие штрихи", "gap_short")):
        metric = strokes.get(key, {})
        if metric.get("total", 0) > 0:
            data[name] = {"hits": metric["hits"], "total": metric["total"]}
    if single.get("authorial_1px_total", 0) > 0:
        data["Одиночные пиксели"] = {
            "hits": single["authorial_1px_color_matched"],
            "total": single["authorial_1px_total"],
        }
    if not data:
        raise ValueError(f"No supported Lab metrics for {model}")
    return data


def _topics(row):
    m = row["metrics"]
    auto = [name for name, (key, threshold) in TECHNIQUES.items() if m[key] >= threshold]
    if m["colors"] <= 2:
        auto.append("монохром")
    row["techniques"] = auto
    return set(row["tags"] + auto)


def coverage(train, pool, config, signals):
    defined = set(TECHNIQUES) | {canonical(s) for s in config.get("topics", [])}
    counts = []
    for rows in (train, pool):
        counts.append(Counter(t for row in rows for t in _topics(row)))
    target = int(config.get("target_per_topic", 12))
    if target <= 0:
        raise ValueError("target_per_topic must be positive")
    result = []
    for t in sorted(defined | counts[0].keys() | counts[1].keys()):
        measured = signals.get(t)
        miss = 1 - measured["hits"] / measured["total"] if measured else 0
        scarcity = max(0, 1 - counts[0][t] / target)
        result.append(
            {
                "name": t,
                "train": counts[0][t],
                "inbox": counts[1][t],
                "need": round(max(scarcity, miss), 4),
                "metric": measured,
                "technical": t in TECHNIQUES or t == "монохром",
            }
        )
    return sorted(result, key=lambda r: (-r["need"], r["train"], r["name"]))


def _preference(x, rows, feedback):
    rated = [i for i, r in enumerate(rows) if r["id"] in feedback]
    y = [RATINGS[feedback[rows[i]["id"]]] for i in rated]
    if len(rated) < 6 or len(set(y)) < 2:
        return None
    return np.clip(Ridge(alpha=1.0).fit(x[rated], y).predict(x), 0, 1)


def _focus(m, signals):
    """Response to measured misses, saturating so a solid texture cannot dominate."""
    strength = {}
    for name, metric in signals.items():
        key, threshold = TECHNIQUES[name]
        value = m[key] / (m[key] + threshold)
        strength[name] = (1 - metric["hits"] / metric["total"]) * value
    return max(strength.values(), default=0), max(strength, key=strength.get) if any(
        strength.values()
    ) else ""


def _order(pool):
    """Rotate through visual groups, reserving every fifth slot for exploration."""
    clusters = defaultdict(deque)
    for r in sorted(pool, key=lambda r: (-r["priority"], r["id"])):
        if r.get("rating") != "reject":
            clusters[r["cluster"]].append(r)
    remaining = deque(clusters)
    fresh = deque(
        sorted((r for r in pool if not r.get("rating")), key=lambda r: (-r["novelty"], r["id"]))
    )
    seen = set()
    while remaining:
        while fresh and fresh[0]["id"] in seen:
            fresh.popleft()
        explore = bool(fresh and len(seen) % 5 == 4)
        if explore:
            row = fresh.popleft()
        else:
            group_id = remaining.popleft()
            bucket = clusters[group_id]
            row = bucket.popleft()
            if bucket:
                remaining.append(group_id)
        if row["id"] not in seen:
            seen.add(row["id"])
            row.update(rank=len(seen), explore=explore)
    pool.sort(key=lambda r: (r.get("rank", len(pool) + 1), r["id"]))
    groups = set()
    for r in pool:
        r["representative"] = r["cluster"] not in groups and r.get("rating") != "reject"
        groups.add(r["cluster"])


def rank(folder, train, pool, feedback, coverage_rows, signals):
    rows = train + pool
    if not rows:
        return {"backend": None, "learned": False, "groups": 0}
    x, backend = features(folder, rows)
    n = len(train)
    with threadpool_limits(limits=1):
        group(x, rows)
        prediction = _preference(x, rows, feedback)
        if n and pool:
            distance, neighbor = (
                NearestNeighbors(n_neighbors=1, algorithm="brute").fit(x[:n]).kneighbors(x[n:])
            )
    authors = Counter(r["author_id"] for r in train)
    counts = Counter(r["cluster"] for r in train)
    needs = {r["name"]: r["need"] for r in coverage_rows}
    for i, r in enumerate(pool):
        novelty = 1.0 if not n else min(1.0, float(distance[i, 0]))
        if n:
            r["similar"] = train[int(neighbor[i, 0])]["id"]
        focus, detail = _focus(r["metrics"], signals)
        gaps = [t for t in r["tags"] + r["techniques"] if needs[t] > 0.5]
        rarity = 1 / (1 + counts[r["cluster"]]) ** 0.5
        artist = 1 / (1 + authors[r["author_id"]]) ** 0.5 if r["author_id"] else 0
        pref = float(prediction[n + i]) if prediction is not None else 0.5
        score = (
            0.26 * novelty
            + 0.14 * rarity
            + 0.12 * artist
            + 0.16 * bool(gaps)
            + 0.20 * focus
            + 0.12 * pref
        )
        r.update(
            novelty=round(novelty, 4),
            focus=detail,
            gaps=gaps,
            priority=round(100 * score, 2),
            preference=round(pref, 3) if prediction is not None else None,
        )
    _order(pool)
    return {
        "backend": backend,
        "learned": prediction is not None,
        "groups": len(counts.keys() | {r["cluster"] for r in pool}),
    }


def _partition(author, known, reserved, config):
    if author in reserved:
        return "protected"
    fraction = float(config.get("unseen_fraction", 0))
    if not 0 <= fraction <= 1:
        raise ValueError("unseen_fraction must be in [0, 1]")
    explicit = {canonical(a) for a in config.get("unseen_authors", [])}
    token = int(hashlib.sha256(author.encode()).hexdigest()[:12], 16) / 2**48
    if author in explicit or (author not in known and token < fraction):
        return "unverified" if author in known or "" in known else "unseen"
    return "train"


def plan(train, pool, config, guards):
    """Approved new work only. Never alter an existing split or infer missing attribution."""
    known = {r["author_id"] for r in train}
    reserved = set(guards["reserved"])
    cap = int(config.get("max_per_author", 8))
    limit = int(config.get("limit", 300))
    if cap < 1 or limit < 1:
        raise ValueError("Expected positive selection limits")
    selected = Counter()
    totals = Counter()
    accepted = [r for r in pool if r.get("rating") in ("star", "more", "use")]
    for r in sorted(accepted, key=lambda r: -RATINGS[r["rating"]]):
        author = r["author_id"]
        split = _partition(author, known, reserved, config)
        if not author or not r["source"] or not r["license"]:
            decision = "metadata"
        elif not r["cleared"] and r["license"] not in ("CC0", "CC0-1.0"):
            decision = "rights"
        elif split not in {"train", "unseen"}:
            decision = split
        elif selected[author] >= cap or sum(selected.values()) >= limit:
            decision = "quota"
        else:
            decision = split
            selected[author] += 1
        r["decision"] = decision
        totals[decision] += 1
    return dict(totals)
