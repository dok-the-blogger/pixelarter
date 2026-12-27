"""Deterministic coverage gaps, Lab-guided priorities and human feedback."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict, deque

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from pixelarter.curator.library import tag_name
from pixelarter.curator.provenance import UNKNOWN, canonical, group_keys, has_source, source_group
from pixelarter.curator.vision import features, group

RATINGS = {"star": 1.0, "more": 0.85, "use": 0.55, "reject": 0.0}
TECHNIQUES = {
    "Дизеринг": ("dither_ratio", 0.005),
    "Диагонали": ("diagonal_ratio", 0.04),
    "Одиночные пиксели": ("isolated_ratio", 0.04),
    "Тонкие штрихи": ("short_density", 0.01),
    "Длинные штрихи": ("long_density", 0.003),
    "Выцветание 3–5 px": ("separated", 1),
    "Авторские просветы": ("openings", 1),
    "Пунктир": ("dotted", 1),
    "Параллельные линии": ("parallel", 1),
    "Перемычки": ("crossbars", 1),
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
    for name, key in (
        ("Длинные штрихи", "gap_long"),
        ("Тонкие штрихи", "gap_short"),
        ("Выцветание 3–5 px", "gap_long_interior"),
    ):
        metric = strokes.get(key, {})
        if metric.get("total", 0) > 0:
            data[name] = {"hits": metric["hits"], "total": metric["total"]}
    for name, key in (
        ("Авторские просветы", "false_join"),
        ("Параллельные линии", "false_join_parallel"),
        ("Пунктир", "false_join_dotted"),
    ):
        metric = strokes.get(key, {})
        if metric.get("total", 0) > 0:
            data[name] = {"hits": metric["total"] - metric["hits"], "total": metric["total"]}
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
    defined = set(TECHNIQUES) | {tag_name(s) for s in config.get("topics", [])}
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
        if name == "Длинные штрихи" and "Выцветание 3–5 px" in signals:
            continue
        key, threshold = TECHNIQUES[name]
        value = m[key] / (m[key] + threshold)
        strength[name] = (1 - metric["hits"] / metric["total"]) * value
    return max(strength.values(), default=0), max(strength, key=strength.get) if any(
        strength.values()
    ) else ""


def _selection(pool, count=24):
    """Round-robin restoration tasks, favouring new artists, sources and groups."""
    targets = [
        ("Выцветание", lambda m: m["separated"]),
        ("Просветы", lambda m: m["openings"] + m["crossbars"]),
        ("Дизеринг", lambda m: m["sustained_dither"]),
        ("Параллели и точки", lambda m: m["parallel"] + m["dotted"]),
        ("Новый стиль", None),
        ("Одиночные пиксели", lambda m: m["isolated"]),
    ]
    authors, feeds, groups = Counter(), Counter(), Counter()
    todo = [r for r in pool if not r.get("rating")]
    for i in range(min(count, len(todo))):
        name, measure = targets[i % len(targets)]

        def value(r, measure=measure):
            return measure(r["metrics"]) if measure else r["novelty"]

        eligible = [r for r in todo if value(r) > 0]

        def score(r, measure=measure, value=value):
            feed = r["feed"] or r["platform"] or "local"
            artist = r["author_id"] or r["origin"] or r["id"]
            diversity = authors[artist] * 3 + feeds[feed] + groups[r["cluster"]]
            power = value(r)
            benefit = power if not measure else power / (power + 12)
            return (0.55 * benefit + 0.45 * r["priority"] / 100) / (1 + diversity)

        selected = max(eligible or todo, key=score)
        selected["pick"] = i + 1
        selected["pick_reason"] = name if eligible else "Разнообразие"
        authors[selected["author_id"] or selected["origin"] or selected["id"]] += 1
        feeds[selected["feed"] or selected["platform"] or "local"] += 1
        groups[selected["cluster"]] += 1
        todo.remove(selected)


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
            + 0.12 * focus
            + 0.05 * r["metrics"]["separated"] / (r["metrics"]["separated"] + 8)
            + 0.03
            * r["metrics"]["protection_density"]
            / (r["metrics"]["protection_density"] + 0.01)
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
    _selection(pool)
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


def _admission(row, known, reserved, protected_groups, config):
    """Eligibility before votes and quotas. A group never stands in for an author."""
    key = source_group(row)
    row["source_group"] = key
    members = row.get("contributors") or [row["author_id"]]
    if protected_groups.intersection(group_keys(row)):
        return "protected_source"
    if reserved.intersection(members):
        return "protected"
    if not has_source(row):
        return "metadata"
    if canonical(row["author_id"]) in UNKNOWN:
        return "train_by_source" if key else "metadata"
    if any(canonical(member) in UNKNOWN for member in members):
        return "unverified"
    splits = {_partition(a, known, reserved, config) for a in members}
    return next(iter(splits)) if len(splits) == 1 else "unverified"


def _parse_feed_caps(raw_caps):
    if not raw_caps:
        return {}
    if not isinstance(raw_caps, dict):
        raise ValueError("Expected feed_caps mapping")
    parsed = {}
    for key, value in raw_caps.items():
        name = str(key).strip().casefold()
        cap = int(value)
        if not name or cap < 1:
            raise ValueError("Expected positive selection limits")
        parsed[name] = cap
    return parsed


NATIVE_DITHER_REVIEW_REASONS = frozenset({"mixed_pattern", "dense_dither", "hatching"})


def is_native_dither_candidate(row):
    """Unrated 1x native artwork flagged only for genuine dither/hatching craft."""
    if row.get("rating") is not None:
        return False
    if row.get("native") is not True:
        return False
    if int(row.get("scale") or 1) != 1:
        return False
    if row.get("admission") not in ("train", "train_by_source"):
        return False
    structure = row.get("structure") or {}
    if structure.get("verdict") != "review":
        return False
    if structure.get("reason") not in NATIVE_DITHER_REVIEW_REASONS:
        return False
    metrics = row.get("metrics") or {}
    colors = metrics.get("colors")
    if colors is not None and int(colors) > 64:
        return False
    dither_ratio = metrics.get("dither_ratio")
    if dither_ratio is not None and float(dither_ratio) < 0.12:
        return False
    return True


def is_strict_auto_candidate(row, *, allow_native_dither: bool = False):
    """Unrated 1x native artwork passing strict structural screening for training only."""
    if row.get("rating") is not None:
        return False
    if row.get("native") is not True:
        return False
    if row.get("admission") not in ("train", "train_by_source"):
        return False
    structure = row.get("structure") or {}
    if structure.get("verdict") == "pass":
        return True
    if allow_native_dither and is_native_dither_candidate(row):
        return True
    return False


def _selection_mode(row):
    if row.get("rating") in ("star", "more", "use"):
        return "manual"
    if (row.get("structure") or {}).get("verdict") == "review":
        return "auto_native_dither"
    return "auto_strict_pass"


def _allocate(accepted, author_cap, group_cap, limit, feed_caps=None):
    artists, groups, feeds, totals = Counter(), Counter(), Counter(), Counter()
    caps = feed_caps or {}
    for row in accepted:
        route = row["admission"]
        key = row["source_group"]
        feed_key = (row.get("feed") or "").strip().casefold()
        members = row.get("contributors") or [row["author_id"]]
        if route not in {"train", "train_by_source", "unseen"}:
            decision = route
        elif totals["train"] + totals["unseen"] >= limit:
            decision = "quota"
        elif feed_key in caps and feeds[feed_key] >= caps[feed_key]:
            decision = "feed_quota"
        elif route == "train_by_source":
            decision = "train" if groups[key] < group_cap else "source_quota"
            if decision == "train":
                groups[key] += 1
        elif any(artists[a] >= author_cap for a in members):
            decision = "quota"
        else:
            decision = route
            artists.update(members)
        if decision in {"train", "unseen"} and feed_key:
            feeds[feed_key] += 1
        row["decision"] = decision
        if decision in {"train", "unseen"}:
            row["selection_mode"] = _selection_mode(row)
        else:
            row.pop("selection_mode", None)
        totals[decision] += 1
    return dict(totals)


def plan(train, pool, config, guards):
    """Keep independent evaluation strict, including the proposed train additions."""
    known = {a for r in train for a in (r.get("contributors") or [r["author_id"]])}
    if any(canonical(a) in UNKNOWN for a in known):
        known.add("")
    reserved = set(guards["reserved"])
    protected_groups = set(guards.get("protected_groups", []))
    author_cap = int(config.get("max_per_author", 8))
    group_cap = int(config.get("max_per_source_group", author_cap))
    limit = int(config.get("limit", 300))
    if min(author_cap, group_cap, limit) < 1:
        raise ValueError("Expected positive selection limits")
    feed_caps = _parse_feed_caps(config.get("feed_caps"))
    auto_strict_pass = bool(config.get("auto_strict_pass", False))
    allow_native_dither = bool(config.get("allow_native_dither", False))
    for row in pool:
        row.pop("decision", None)
        row.pop("selection_mode", None)
        row["admission"] = _admission(row, known, reserved, protected_groups, config)
    manual = [r for r in pool if r.get("rating") in ("star", "more", "use")]
    manual.sort(key=lambda r: -RATINGS[r["rating"]])
    if auto_strict_pass:
        auto = [
            r
            for r in pool
            if is_strict_auto_candidate(r, allow_native_dither=allow_native_dither)
        ]
        auto.sort(key=lambda r: (-float(r.get("priority", 0.0)), r.get("id", "")))
        accepted = manual + auto
    else:
        accepted = manual
    training_groups = {k for r in train for k in group_keys(r)}
    # Only exported additions can introduce new conflicts. Refill the slots
    # vacated by tests, then recheck any newly selected training groups.
    # Every retry removes at least one remaining evaluation candidate.
    while True:
        totals = _allocate(accepted, author_cap, group_cap, limit, feed_caps=feed_caps)
        additions = [r for r in accepted if r["decision"] == "train"]
        anonymous = any(r["admission"] == "train_by_source" for r in additions)
        groups = training_groups.union(k for r in additions for k in group_keys(r))
        conflicts = [
            r
            for r in pool
            if r["admission"] == "unseen" and (anonymous or groups.intersection(group_keys(r)))
        ]
        if not conflicts:
            return totals
        for row in conflicts:
            row["admission"] = "unverified"
