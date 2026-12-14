"""Conservative spatial screen on the logical Curator grid, independent of metadata."""

from __future__ import annotations

import math

import numpy as np

# Stable reason codes for reports. Never infer artistic intent from these measurements.
NOTES = {
    "random_texture": "На шагах 1, 2 и 4 пикселя совпадения цветов, переходы и частота одиночных точек близки к случайным.",
    "weak_structure": "Слабая повторяемость цветов. Возможны шум, фактура или нерегулярный дизеринг.",
    "little_evidence": "Слишком мало видимых пар или оттенков для уверенной проверки структуры.",
    "hatching": "Одиночные точки образуют повторяющуюся штриховку. Проверь её при увеличении.",
    "dense_dither": "Большую часть работы занимает регулярный дизеринг. Проверь, есть ли рисунок за узором.",
    "mixed_pattern": "Плотная шахматная заливка соседствует с другими цветовыми переходами. Проверь остальную часть работы.",
    "quantized": "Цвета распределены почти равномерно, много разных переходов. Возможна автоматическая постеризация.",
    "smooth": "Большие однотонные области почти без тонких штрихов. Проверь контур на уменьшение или постеризацию.",
    "faint_edges": "В рисунке есть резкие границы и много переходов между почти одинаковыми цветами. Проверь, нет ли следов уменьшения со сглаживанием.",
}


def _correlation(keys, chance):
    """Strongest departure from independent colours, with both diagonal orientations."""
    h, w = keys.shape
    peak = 0.0
    support = keys.size
    for step in (1, 2, 4):
        for dy, dx in ((0, step), (step, 0), (step, step), (step, -step)):
            if dy >= h or abs(dx) >= w:
                return peak, 0
            a = keys[: h - dy, max(0, -dx) : w - max(0, dx)]
            b = keys[dy:, max(0, dx) : w - max(0, -dx)]
            valid = (a >= 0) & (b >= 0)
            pairs = int(valid.sum())
            support = min(support, pairs)
            if pairs:
                observed = np.count_nonzero(valid & (a == b)) / pairs
                # Strong avoidance also contradicts independence (alternating patterns).
                peak = max(peak, abs((observed - chance) / (1 - chance)))
    return float(peak), support


def _faint_edges(pairs, counts):
    """Look for very small RGB steps alongside strong edges after resampling."""
    total = int(counts.sum())
    if total < 128:
        return False
    # Each distinct visible edge is an unordered pair of packed 24-bit colours.
    # Measure per-channel differences, never the distance between packed integers.
    delta = np.maximum.reduce(
        [np.abs(((pairs >> shift) & 255) - ((pairs >> (shift + 24)) & 255)) for shift in (0, 8, 16)]
    )
    faint = delta <= 4
    return (
        np.count_nonzero(faint) >= 2
        and counts[faint].sum() >= 0.10 * total
        and counts[delta >= 24].sum() >= 0.10 * total
    )


def assess(
    keys: np.ndarray, populations: np.ndarray, m: dict, pairs: np.ndarray, counts: np.ndarray
) -> dict:
    """Return raw evidence before duplicate checks, ratings or source attribution."""
    n = m["visible"]
    colors = len(populations)
    if colors == 1 and min(n, m["transparent"]) >= 64 and min(keys.shape) >= 5:
        # In one-ink fonts the mask *is* the lettering. Score its geometry separately,
        # never the arbitrary RGB under transparent pixels, and never reject on it.
        coverage = n / keys.size
        peak, support = _correlation(keys >= 0, coverage**2 + (1 - coverage) ** 2)
        result = {"mask_peak": round(peak, 5), "min_pairs": support}
        if peak >= 0.20 and support >= 32:
            return dict(result, verdict="pass")
        return dict(result, verdict="review", reason="little_evidence")
    if colors < 2 or n < 64 or min(keys.shape) < 5:
        return {"verdict": "review", "reason": "little_evidence"}

    p = populations / n
    chance = float(p @ p)
    peak, support = _correlation(keys, chance)
    # Under independent draws, a 2x2 checker has probability sum_{i!=j} p_i² p_j².
    # Isolation uses the same four neighbours as profiles.measure, ignoring border effects.
    checker = chance**2 - float((p**4).sum())
    isolated = float(p @ ((1 - p) ** 4))
    evidence = {
        "peak": round(peak, 5),
        "min_pairs": support,
        "chance": round(chance, 5),
        "expected_isolated": round(isolated, 5),
        "expected_checker": round(checker, 5),
    }

    def review(reason):
        return dict(evidence, verdict="review", reason=reason)

    if support < 32 or n - int(populations.max()) < 8:
        return review("little_evidence")

    sustained = m["sustained_dither"] / max(1, m["checkerboards"])
    # Only dense, well-supported grids can be rejected. A silhouette can carry
    # the entire drawing even if the colours inside it are random.
    if (
        not m["transparent"]
        and n >= 1024
        and support >= 768
        and min(keys.shape) >= 16
        and 1 - chance >= 0.20
        and peak <= 0.085
        and abs(m["edge_density"] - (1 - chance)) <= 0.04
        and abs(m["isolated_ratio"] - isolated) <= 0.06
        and abs(m["dither_ratio"] - checker) <= 0.04
        and sustained < 0.85
        and m["long_density"] < 0.002
    ):
        return dict(evidence, verdict="noise", reason="random_texture")

    if peak < 0.20:
        return review("weak_structure")

    reason = _review_reason(m, p, sustained)
    if reason is None and n >= 1024 and colors >= 4 and _faint_edges(pairs, counts):
        reason = "faint_edges"
    return review(reason) if reason else dict(evidence, verdict="pass")


def _review_reason(m, p, sustained):
    n = m["visible"]
    colors = len(p)
    # These are deliberately soft flags. Hand-drawn work can share the same
    # statistics as an automatically reduced illustration or a photograph.
    if m["dither_ratio"] >= 0.60:
        return "dense_dither"
    if n >= 1024 and colors >= 4:
        if m["dither_ratio"] >= 0.20 and sustained >= 0.90 and m["color_pairs"] >= colors:
            return "mixed_pattern"
        entropy = -float(p @ np.log2(p))
        if (
            entropy >= 0.95 * math.log2(colors)
            and m["color_pairs"] >= colors
            and m["transition_bits"] >= 0.8 * math.log2(colors)
            and m["isolated_ratio"] >= 0.01
        ):
            return "quantized"
    if n >= 1024 and m["edge_density"] < 0.06 and not m["separated"] and not m["sustained_dither"]:
        return "smooth"
    return None
