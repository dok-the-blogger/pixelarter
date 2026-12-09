"""End-to-end Pixelarter Lab runner: two-level cached eval, ai_digest.json, atomic publish."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from pixelarter.config import ModelConfig
from pixelarter.lab.cache import (
    RawPredKey,
    TwoLevelCache,
    hash_rgb_bytes,
)
from pixelarter.lab.metrics import (
    PairedTagSet,
    paired_ab_breakdown,
    paired_single_pixel_summary,
    paired_vs_nearest_palette,
    wild_ab_diff,
    wild_model_metrics,
    worst_window_hotspot,
)
from pixelarter.lab.paired import load_paired_suite
from pixelarter.lab.registry import (
    ModelEntry,
    ModelRegistry,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from pixelarter.models.factory import build_model

LAB_DIGEST_SCHEMA_VERSION = 1


def _png_data_uri(arr: np.ndarray) -> str:
    stream = io.BytesIO()
    mode = "RGBA" if arr.ndim == 3 and arr.shape[2] == 4 else "RGB"
    Image.fromarray(arr, mode=mode).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _jpeg_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    ext = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.ascontiguousarray(img.convert("RGB"), dtype=np.uint8)


def _save_crop_png(
    rgb: np.ndarray,
    x: int,
    y: int,
    size: int,
    dest: Path,
) -> str:
    h, w = rgb.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x0 + size), min(h, y0 + size)
    crop = rgb[y0:y1, x0:x1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop, mode="RGB").save(dest, format="PNG")
    return dest.name


def _load_torch_model(entry: ModelEntry, device: str) -> torch.nn.Module:
    weights_path = Path(entry.weights_path)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    network = build_model(
        ModelConfig(
            name=entry.architecture,
            base_channels=entry.base_channels,
            num_blocks=entry.num_blocks,
        )
    )
    network.load_state_dict(state, strict=True)
    if entry.polish_strength is not None and hasattr(network, "default_polish_strength"):
        network.default_polish_strength = float(entry.polish_strength)
    return network.eval().to(device)


@torch.inference_mode()
def _tiled_infer(
    model: torch.nn.Module,
    image: np.ndarray,
    window: int,
    target: int,
    device: str,
    batch_size: int = 16,
) -> np.ndarray:
    height, width = image.shape[:2]
    before = (window - target) // 2
    after = window - target - before
    padded = np.pad(
        image,
        ((before, after + (-height) % target), (before, after + (-width) % target), (0, 0)),
        mode="reflect",
    )
    tensor = torch.from_numpy(padded).permute(2, 0, 1).contiguous().float().div_(255.0)
    coords = [(y, x) for y in range(0, height, target) for x in range(0, width, target)]
    canvas = torch.empty(3, height, width)
    for start in range(0, len(coords), batch_size):
        batch = coords[start : start + batch_size]
        tiles = torch.stack([tensor[:, y : y + window, x : x + window] for y, x in batch]).to(device)
        preds = model(tiles).cpu()
        top = (preds.shape[-2] - target) // 2
        left = (preds.shape[-1] - target) // 2
        for pred, (y, x) in zip(preds, batch, strict=True):
            h, w = min(target, height - y), min(target, width - x)
            canvas[:, y : y + h, x : x + w] = pred[:, top : top + h, left : left + w]
    return (canvas.clamp_(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _normalize_curve_point(item: dict[str, Any]) -> dict[str, Any]:
    point = dict(item)
    components = point.get("loss_components")
    if isinstance(components, dict):
        for key, value in components.items():
            if key not in point:
                point[key] = value
    return point


def _read_training_curves(entry: ModelEntry) -> list[dict[str, Any]]:
    if not entry.training_metrics_path:
        return []
    path = Path(entry.training_metrics_path)
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [_normalize_curve_point(item) for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        epochs = raw.get("epoch_history") or raw.get("epochs") or raw.get("history") or []
        if isinstance(epochs, list):
            return [_normalize_curve_point(item) for item in epochs if isinstance(item, dict)]
    return []


@dataclass
class BuildStats:
    """Counters proving incremental cache reuse and zero-GPU role swaps."""

    model_forward_calls: int = 0
    raw_hits: int = 0
    raw_misses: int = 0
    proj_hits: int = 0
    proj_misses: int = 0


class LabRunner:
    """Incremental builder for Pixelarter Lab (Paired + Wild + ai_digest + HTML)."""

    def __init__(
        self,
        lab_dir: Path,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.lab_dir = Path(lab_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.cache = TwoLevelCache(self.lab_dir / "cache")
        self.registry_path = self.lab_dir / "models.json"
        self.crops_dir = self.lab_dir / "crops"
        self._loaded_models: dict[str, torch.nn.Module] = {}
        self.model_forward_calls = 0

    def load_registry(self) -> ModelRegistry:
        return ModelRegistry.load(self.registry_path)

    def _weights_sha(self, entry: ModelEntry) -> str:
        if entry.weights_sha256:
            return entry.weights_sha256
        if entry.weights_path and Path(entry.weights_path).is_file():
            entry.weights_sha256 = sha256_file(Path(entry.weights_path))
            return entry.weights_sha256
        return f"alias:{entry.alias}"

    def _get_model(self, entry: ModelEntry) -> torch.nn.Module:
        if entry.alias not in self._loaded_models:
            self._loaded_models[entry.alias] = _load_torch_model(entry, self.device)
        return self._loaded_models[entry.alias]

    def infer_cached(
        self,
        entry: ModelEntry,
        input_rgb: np.ndarray,
        palette: np.ndarray,
        visible_mask: np.ndarray | None = None,
        precomputed_rgb: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run or load two-level cached inference for (entry, input_rgb, palette, mask)."""
        h, w = input_rgb.shape[:2]
        raw_key = RawPredKey(
            weights_sha256=self._weights_sha(entry),
            input_rgb_sha256=hash_rgb_bytes(input_rgb),
            height=h,
            width=w,
            window=entry.input_size,
            target=entry.target_size,
            polish_strength=entry.polish_strength,
        )

        def _compute() -> np.ndarray:
            if precomputed_rgb is not None:
                return precomputed_rgb
            model = self._get_model(entry)
            self.model_forward_calls += 1
            return _tiled_infer(
                model,
                input_rgb,
                window=entry.input_size,
                target=entry.target_size,
                device=self.device,
                batch_size=self.batch_size,
            )

        return self.cache.get_or_compute(raw_key, palette, visible_mask, _compute)

    def evaluate_wild_suite(
        self,
        registry: ModelRegistry,
        wild_suite: dict[str, Any],
        *,
        run_idempotency: bool = True,
        precomputed: dict[tuple[str, str, str], np.ndarray] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Evaluate all registered models on a Wild suite and return UI cards + digest."""
        alias_a, alias_b = registry.resolve_ab()
        ui_works: list[dict[str, Any]] = []
        digest_works: list[dict[str, Any]] = []
        pre = precomputed or {}

        for work in wild_suite.get("works", []):
            ui_work, dig_work = self._eval_one_wild_work(
                registry, work, alias_a, alias_b, run_idempotency, pre
            )
            ui_works.append(ui_work)
            digest_works.append(dig_work)

        digest = {
            "suite_id": wild_suite.get("suite_id", "wild"),
            "default_mode": wild_suite.get("default_mode", "medoid"),
            "model_a": alias_a,
            "model_b": alias_b,
            "works": digest_works,
        }
        return ui_works, digest

    def _eval_one_wild_work(
        self,
        registry: ModelRegistry,
        work: dict[str, Any],
        alias_a: str | None,
        alias_b: str | None,
        run_idempotency: bool,
        pre: dict[tuple[str, str, str], np.ndarray],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        work_id = str(work["id"])
        palette = np.asarray(work["palette_rgb"], dtype=np.uint8)
        ui_modes: dict[str, Any] = {}
        dig_modes: dict[str, Any] = {}

        for mode_name, mode_info in work.get("modes", {}).items():
            input_rgb = _load_rgb(Path(mode_info["input_grid_path"]))
            preds: dict[str, np.ndarray] = {}
            mode_metrics: dict[str, Any] = {}
            ui_models: dict[str, Any] = {}

            for entry in registry.models:
                _, proj = self.infer_cached(
                    entry, input_rgb, palette, None, pre.get((entry.alias, work_id, mode_name))
                )
                preds[entry.alias] = proj
                second_pass = None
                if run_idempotency and entry.weights_path and Path(entry.weights_path).is_file():
                    _, second_pass = self.infer_cached(entry, proj, palette, None, None)
                m = wild_model_metrics(input_rgb, proj, second_pass_rgb=second_pass)
                mode_metrics[entry.alias] = m
                ui_models[entry.alias] = {"image": _png_data_uri(proj), "metrics": m}

            ab_info = None
            if alias_a in preds and alias_b in preds:
                ab_info = wild_ab_diff(preds[alias_a], preds[alias_b])
                hs = ab_info["hotspot"]
                crop_name = _save_crop_png(
                    preds[alias_b],
                    hs["x"],
                    hs["y"],
                    max(hs["width"], hs["height"]),
                    self.crops_dir / f"wild_{work_id}_{mode_name}_{alias_b}.png",
                )
                ab_info["crop_path"] = f"crops/{crop_name}"

            ui_modes[mode_name] = {
                "input_grid": _png_data_uri(input_rgb),
                "models": ui_models,
                "ab_diff": ab_info,
            }
            dig_modes[mode_name] = {"models": mode_metrics, "ab_diff": ab_info}

        ui_work = {
            "id": work_id,
            "title": work["title"],
            "source_image": _jpeg_data_uri(Path(work["source_path"])),
            "grid_width": work["grid_width"],
            "grid_height": work["grid_height"],
            "cell_size": work["cell_size"],
            "sample_side": work["sample_side"],
            "bookmarks": work.get("bookmarks", []),
            "modes": ui_modes,
        }
        dig_work = {
            "id": work_id,
            "title": work["title"],
            "grid": [work["grid_width"], work["grid_height"]],
            "cell_size": work["cell_size"],
            "sample_side": work["sample_side"],
            "modes": dig_modes,
        }
        return ui_work, dig_work

    def evaluate_paired_cases(
        self,
        registry: ModelRegistry,
        paired_works: list[dict[str, Any]],
        *,
        benchmark_name: str = "calib43",
        benchmark_sha256: str = "",
        tag_set: PairedTagSet | None = None,
        precomputed: dict[tuple[str, str, str], np.ndarray] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Evaluate all registered models on Paired benchmark works (with ground truth)."""
        if tag_set is not None and benchmark_sha256:
            tag_set.validate_benchmark(benchmark_name, benchmark_sha256)
        alias_a, alias_b = registry.resolve_ab()
        pre = precomputed or {}

        ui_works: list[dict[str, Any]] = []
        regressions: list[dict[str, Any]] = []
        pair_regressions: dict[str, list[dict[str, Any]]] = {}
        totals: dict[str, dict[str, list[float]]] = {m.alias: {} for m in registry.models}
        ab_totals = {
            "visible_pixels": 0,
            "both_right": 0,
            "a_right_b_wrong": 0,
            "a_wrong_b_right": 0,
            "both_wrong_same": 0,
            "both_wrong_diff": 0,
        }
        np_totals: dict[str, dict[str, int]] = {
            m.alias: {"visible_pixels": 0, "a_right_b_wrong": 0, "a_wrong_b_right": 0}
            for m in registry.models
        }
        px1_totals: dict[str, dict[str, int]] = {
            m.alias: {"authorial_1px_total": 0, "authorial_1px_color_matched": 0, "spurious_1px_count": 0}
            for m in registry.models
        }

        for work in paired_works:
            ui_card = self._eval_one_paired_work(
                registry,
                work,
                alias_a,
                alias_b,
                pre,
                totals,
                ab_totals,
                np_totals,
                px1_totals,
                regressions,
                pair_regressions,
            )
            ui_works.append(ui_card)

        regressions.sort(key=lambda r: r["a_right_b_wrong"], reverse=True)
        top_pair_regressions: dict[str, list[dict[str, Any]]] = {}
        for pair_key, items in pair_regressions.items():
            items.sort(key=lambda r: (r["a_right_b_wrong"], -r["a_wrong_b_right"]), reverse=True)
            top_pair_regressions[pair_key] = items[:20]
        leaderboard = self._build_paired_leaderboard(registry, totals, np_totals, px1_totals)

        ui_paired = {
            "benchmark": benchmark_name,
            "benchmark_sha256": benchmark_sha256,
            "model_a": alias_a,
            "model_b": alias_b,
            "leaderboard": leaderboard,
            "ab_summary": ab_totals,
            "top_regressions": regressions[:20],
            "pair_regressions": top_pair_regressions,
            "works": ui_works,
        }
        dig_paired = {
            "benchmark": benchmark_name,
            "benchmark_sha256": benchmark_sha256,
            "model_a": alias_a,
            "model_b": alias_b,
            "leaderboard": leaderboard,
            "ab_summary": ab_totals,
            "top_regressions": regressions[:20],
        }
        return ui_paired, dig_paired

    def _eval_one_paired_work(
        self,
        registry: ModelRegistry,
        work: dict[str, Any],
        alias_a: str | None,
        alias_b: str | None,
        pre: dict[tuple[str, str, str], np.ndarray],
        totals: dict[str, dict[str, list[float]]],
        ab_totals: dict[str, int],
        np_totals: dict[str, dict[str, int]],
        px1_totals: dict[str, dict[str, int]],
        regressions: list[dict[str, Any]],
        pair_regressions: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        work_id = str(work["id"])
        target_rgba = np.asarray(work["target_rgba"], dtype=np.uint8)
        target_rgb = target_rgba[:, :, :3]
        vis = target_rgba[:, :, 3] != 0
        palette = np.asarray(work["palette_rgb"], dtype=np.uint8)
        ui_cases: dict[str, Any] = {}

        for case_name, input_rgb_raw in work["inputs"].items():
            input_rgb = np.asarray(input_rgb_raw, dtype=np.uint8)
            case_models: dict[str, Any] = {}
            preds: dict[str, np.ndarray] = {}
            for entry in registry.models:
                _, proj = self.infer_cached(
                    entry, input_rgb, palette, vis, pre.get((entry.alias, work_id, case_name))
                )
                preds[entry.alias] = proj
                matched = int((np.all(proj == target_rgb, axis=-1) & vis).sum())
                acc = 100.0 * matched / max(1, int(vis.sum()))
                totals[entry.alias].setdefault(case_name, []).append(acc)

                np_cmp = paired_vs_nearest_palette(proj, input_rgb, target_rgb, palette, vis)
                np_totals[entry.alias]["visible_pixels"] += np_cmp["visible_pixels"]
                np_totals[entry.alias]["a_right_b_wrong"] += np_cmp["a_right_b_wrong"]
                np_totals[entry.alias]["a_wrong_b_right"] += np_cmp["a_wrong_b_right"]

                px1 = paired_single_pixel_summary(proj, target_rgb, vis)
                px1_totals[entry.alias]["authorial_1px_total"] += int(px1["authorial_1px_total"] or 0)
                px1_totals[entry.alias]["authorial_1px_color_matched"] += int(
                    px1["authorial_1px_color_matched"] or 0
                )
                px1_totals[entry.alias]["spurious_1px_count"] += int(px1["spurious_1px_count"] or 0)

                rgba_out = np.zeros_like(target_rgba)
                rgba_out[vis, :3] = proj[vis]
                rgba_out[:, :, 3] = target_rgba[:, :, 3]
                case_models[entry.alias] = {"image": _png_data_uri(rgba_out), "accuracy": round(acc, 4)}

            ab_case = None
            if alias_a in preds and alias_b in preds:
                ab_case = paired_ab_breakdown(preds[alias_a], preds[alias_b], target_rgb, vis)
                for k in ab_totals:
                    ab_totals[k] += ab_case[k]
                if ab_case["a_right_b_wrong"] > 0:
                    reg_mask = (
                        vis
                        & np.all(preds[alias_a] == target_rgb, axis=-1)
                        & (~np.all(preds[alias_b] == target_rgb, axis=-1))
                    )
                    hs = worst_window_hotspot(reg_mask, window=32)
                    crop_name = _save_crop_png(
                        preds[alias_b],
                        hs["x"],
                        hs["y"],
                        max(hs["width"], hs["height"]),
                        self.crops_dir / f"paired_{work_id}_{case_name}_{alias_b}.png",
                    )
                    regressions.append(
                        {
                            "work_id": work_id,
                            "title": work.get("title", work_id),
                            "case": case_name,
                            "a_right_b_wrong": ab_case["a_right_b_wrong"],
                            "a_wrong_b_right": ab_case["a_wrong_b_right"],
                            "visible_pixels": ab_case["visible_pixels"],
                            "x": hs["x"],
                            "y": hs["y"],
                            "crop_path": f"crops/{crop_name}",
                        }
                    )

            aliases = list(preds.keys())
            for cand_a in aliases:
                for cand_b in aliases:
                    if cand_a == cand_b:
                        continue
                    pair_cmp = paired_ab_breakdown(preds[cand_a], preds[cand_b], target_rgb, vis)
                    if pair_cmp["a_right_b_wrong"] > 0 or pair_cmp["a_wrong_b_right"] > 0:
                        pair_regressions.setdefault(f"{cand_a}->{cand_b}", []).append(
                            {
                                "work_id": work_id,
                                "title": work.get("title", work_id),
                                "case": case_name,
                                "a_right_b_wrong": pair_cmp["a_right_b_wrong"],
                                "a_wrong_b_right": pair_cmp["a_wrong_b_right"],
                                "visible_pixels": pair_cmp["visible_pixels"],
                            }
                        )

            ui_cases[case_name] = {
                "input": _png_data_uri(input_rgb),
                "models": case_models,
                "ab": ab_case,
            }

        return {
            "id": work_id,
            "title": work.get("title", work_id),
            "artist": work.get("artist", ""),
            "width": int(target_rgba.shape[1]),
            "height": int(target_rgba.shape[0]),
            "truth": _png_data_uri(target_rgba),
            "cases": ui_cases,
        }

    def _build_paired_leaderboard(
        self,
        registry: ModelRegistry,
        totals: dict[str, dict[str, list[float]]],
        np_totals: dict[str, dict[str, int]],
        px1_totals: dict[str, dict[str, int]],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for entry in registry.models:
            by_case = {k: round(float(np.mean(v)), 4) for k, v in totals[entry.alias].items() if v}
            overall = round(float(np.mean(list(by_case.values()))), 4) if by_case else 0.0
            np_t = np_totals[entry.alias]
            p1 = px1_totals[entry.alias]
            auth_tot = max(1, p1["authorial_1px_total"])
            rows.append(
                {
                    "alias": entry.alias,
                    "role": entry.role,
                    "job_id": entry.job_id,
                    "architecture": entry.architecture,
                    "loss_function": entry.loss_function,
                    "overall_accuracy": overall,
                    "cases": by_case,
                    "vs_nearest_palette": {
                        "damaged_clean_cells": np_t["a_right_b_wrong"],
                        "fixed_dirty_cells": np_t["a_wrong_b_right"],
                        "visible_pixels": np_t["visible_pixels"],
                    },
                    "single_pixel": {
                        "authorial_1px_total": p1["authorial_1px_total"],
                        "authorial_1px_color_matched": p1["authorial_1px_color_matched"],
                        "authorial_1px_recall_pct": round(
                            100.0 * p1["authorial_1px_color_matched"] / auth_tot, 4
                        ),
                        "spurious_1px_count": p1["spurious_1px_count"],
                    },
                }
            )
        return rows

    def publish(
        self,
        registry: ModelRegistry,
        *,
        paired_ui: dict[str, Any] | None = None,
        paired_digest: dict[str, Any] | None = None,
        wild_ui: list[dict[str, Any]] | None = None,
        wild_digest: dict[str, Any] | None = None,
        auto_paired: bool = True,
    ) -> BuildStats:
        """Atomically publish `index.html`, `lab-data.js`, and `ai_digest.json`."""
        self.lab_dir.mkdir(parents=True, exist_ok=True)
        if paired_ui is None and paired_digest is None and auto_paired:
            paired_path = self.lab_dir / "paired_suite.json"
            if paired_path.is_file():
                benchmark_name, benchmark_sha256, paired_works = load_paired_suite(paired_path)
                paired_ui, paired_digest = self.evaluate_paired_cases(
                    registry,
                    paired_works,
                    benchmark_name=benchmark_name,
                    benchmark_sha256=benchmark_sha256,
                )
        alias_a, alias_b = registry.resolve_ab()
        curves = {m.alias: _read_training_curves(m) for m in registry.models}
        now = datetime.now(UTC).isoformat()

        stats = BuildStats(
            model_forward_calls=self.model_forward_calls,
            raw_hits=self.cache.raw_hits,
            raw_misses=self.cache.raw_misses,
            proj_hits=self.cache.proj_hits,
            proj_misses=self.cache.proj_misses,
        )

        ui_payload = {
            "schema_version": LAB_DIGEST_SCHEMA_VERSION,
            "generated_at": now,
            "default_a": alias_a,
            "default_b": alias_b,
            "models": [m.to_dict() for m in registry.models],
            "paired": paired_ui,
            "wild": wild_ui or [],
            "training_curves": curves,
            "cache_stats": stats.__dict__,
        }
        digest_payload = {
            "schema_version": LAB_DIGEST_SCHEMA_VERSION,
            "generated_at": now,
            "default_a": alias_a,
            "default_b": alias_b,
            "models": [
                {
                    "alias": m.alias,
                    "job_id": m.job_id,
                    "role": m.role,
                    "architecture": m.architecture,
                    "base_channels": m.base_channels,
                    "num_blocks": m.num_blocks,
                    "loss_function": m.loss_function,
                    "epochs": m.epochs,
                }
                for m in registry.models
            ],
            "paired": paired_digest,
            "wild": wild_digest,
            "cache_stats": stats.__dict__,
        }

        template_html = (
            files("pixelarter.lab").joinpath("templates/lab-index.html").read_text(encoding="utf-8")
        )
        data_js = (
            "window.__PIXELARTER_LAB_DATA__ = "
            + json.dumps(ui_payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
            + ";\n"
        )

        atomic_write_text(self.lab_dir / "lab-data.js", data_js)
        atomic_write_json(self.lab_dir / "ai_digest.json", digest_payload)
        atomic_write_text(self.lab_dir / "index.html", template_html)
        return stats
