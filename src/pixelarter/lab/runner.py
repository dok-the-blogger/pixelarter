"""End-to-end Pixelarter Lab runner: two-level cached eval, two-pass cascades, ai_digest.json."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from pixelarter.calib43_quasi.degradations import CASES as QUASI_CASES
from pixelarter.calib43_quasi.degradations import isolated_1px_mask
from pixelarter.calib43_quasi.evaluator import scores as quasi_scores
from pixelarter.calib43_quasi.evaluator import select_works as select_quasi_works
from pixelarter.calib45.evaluator import load_works as load_calib45_works
from pixelarter.config import ModelConfig
from pixelarter.lab.cache import (
    RawPredKey,
    TwoLevelCache,
    hash_rgb_bytes,
    project_to_palette,
)
from pixelarter.lab.metrics import (
    PairedTagSet,
    paired_ab_breakdown,
    paired_single_pixel_summary,
    wild_ab_diff,
    wild_model_metrics,
    worst_window_hotspot,
)
from pixelarter.lab.paired import load_batch_suite
from pixelarter.lab.registry import (
    ModelEntry,
    ModelRegistry,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from pixelarter.models.factory import build_model
from pixelarter.models.palette_refiner import extract_global_canvas_palette

LAB_DIGEST_SCHEMA_VERSION = 1


def _unique_rgb_count(pixels_u8: np.ndarray) -> int:
    if pixels_u8.size == 0:
        return 0
    packed = (
        (pixels_u8[:, 0].astype(np.int32) << 16)
        | (pixels_u8[:, 1].astype(np.int32) << 8)
        | pixels_u8[:, 2].astype(np.int32)
    )
    return int(np.unique(packed).size)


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
    state = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    is_selective = entry.architecture == "selective_multiscale_refiner_cnn" and isinstance(
        state, dict
    )
    has_region_ctx = is_selective and any(k.startswith("region_attn.") for k in state)
    has_multiscale_region_ctx = is_selective and any(
        k.startswith("region_attn_quarter.") for k in state
    )
    has_exterior_bg = is_selective and any(k.startswith("exterior_bg_head.") for k in state)
    has_grid_parity = is_selective and any(k.startswith("grid_parity_inject.") for k in state)
    has_dither_gate = is_selective and any(k.startswith("dither_gate_head.") for k in state)
    network = build_model(
        ModelConfig(
            name=entry.architecture,
            base_channels=entry.base_channels,
            num_blocks=entry.num_blocks,
            region_aware_context=True if has_region_ctx else None,
            multiscale_region_context=True if has_multiscale_region_ctx else None,
            exterior_bg_head=True if has_exterior_bg else None,
            grid_parity_input=True if has_grid_parity else None,
            dither_gate_head=True if has_dither_gate else None,
        )
    )
    network.load_state_dict(state, strict=True)
    if entry.polish_strength is not None and hasattr(network, "default_polish_strength"):
        network.default_polish_strength = float(entry.polish_strength)
    if entry.refine_mode is not None and hasattr(network, "default_refine_mode"):
        network.default_refine_mode = float(entry.refine_mode)
    if entry.gate_threshold is not None and hasattr(network, "default_gate_threshold"):
        network.default_gate_threshold = float(entry.gate_threshold)
    if entry.gate_high_threshold is not None and hasattr(network, "default_gate_high_threshold"):
        network.default_gate_high_threshold = float(entry.gate_high_threshold)
    if entry.gate_max_component_pixels is not None and hasattr(
        network, "default_gate_max_component_pixels"
    ):
        network.default_gate_max_component_pixels = int(entry.gate_max_component_pixels)
    if entry.gate_bridge_guard_delta is not None and hasattr(
        network, "default_gate_bridge_guard_delta"
    ):
        network.default_gate_bridge_guard_delta = float(entry.gate_bridge_guard_delta)
    return network.eval().to(device)


SOURCE_AWARE_ARCHITECTURES = frozenset({"selective_multiscale_refiner_cnn"})


@torch.inference_mode()
def _tiled_infer(
    model: torch.nn.Module,
    image: np.ndarray,
    window: int,
    target: int,
    device: str,
    batch_size: int = 16,
    *,
    source_rgb: np.ndarray | None = None,
    visible_mask: np.ndarray | None = None,
) -> np.ndarray:
    infer_full = getattr(model, "infer_full_canvas", None)
    if callable(infer_full):
        if getattr(model, "accepts_source_rgb", False):
            return infer_full(
                image,
                source_rgb=source_rgb,
                visible_mask=visible_mask,
                window=window,
                target=target,
                device=device,
                batch_size=batch_size,
            )
        return infer_full(image, window=window, target=target, device=device, batch_size=batch_size)
    height, width = image.shape[:2]
    use_global = bool(getattr(model, "uses_global_canvas_palette", False))
    global_pal = extract_global_canvas_palette(image) if use_global else None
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
        tiles = torch.stack([tensor[:, y : y + window, x : x + window] for y, x in batch]).to(
            device
        )
        preds = model(tiles, global_palette=global_pal).cpu() if use_global else model(tiles).cpu()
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
    """Incremental builder for Pixelarter Lab (Paired + Quasi + Wild + ai_digest + HTML)."""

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
        self._loaded_models: dict[Any, torch.nn.Module] = {}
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

    def _model_cache_key(self, entry: ModelEntry) -> tuple[Any, ...]:
        strength = None if entry.polish_strength is None else round(float(entry.polish_strength), 6)
        gate_th = None if entry.gate_threshold is None else round(float(entry.gate_threshold), 6)
        gate_hi = (
            None
            if entry.gate_high_threshold is None
            else round(float(entry.gate_high_threshold), 6)
        )
        mode_val = None if entry.refine_mode is None else round(float(entry.refine_mode), 6)
        gate_bg = (
            None
            if entry.gate_bridge_guard_delta is None
            else round(float(entry.gate_bridge_guard_delta), 6)
        )
        return (
            self._weights_sha(entry),
            entry.architecture,
            entry.base_channels,
            entry.num_blocks,
            strength,
            mode_val,
            gate_th,
            gate_hi,
            entry.gate_max_component_pixels,
            gate_bg,
        )

    def _get_model(self, entry: ModelEntry) -> torch.nn.Module:
        key = self._model_cache_key(entry)
        if key not in self._loaded_models:
            self._loaded_models[key] = _load_torch_model(entry, self.device)
        return self._loaded_models[key]

    def entry_is_runnable(
        self,
        entry: ModelEntry,
        registry: ModelRegistry | None = None,
        _seen: frozenset[str] = frozenset(),
    ) -> bool:
        """Return True if `entry` (and any `base_model_alias` chain) has local weights on disk."""
        if entry.alias in _seen:
            raise ValueError(f"Cyclic base_model_alias chain involving {entry.alias!r}")
        if not entry.weights_path or not Path(entry.weights_path).is_file():
            return False
        if not entry.base_model_alias:
            return True
        active_reg = registry if registry is not None else self.load_registry()
        base_entry = active_reg.get(entry.base_model_alias)
        return self.entry_is_runnable(base_entry, active_reg, _seen | {entry.alias})

    def infer_cached(
        self,
        entry: ModelEntry,
        input_rgb: np.ndarray,
        palette: np.ndarray,
        visible_mask: np.ndarray | None = None,
        precomputed_rgb: np.ndarray | None = None,
        *,
        registry: ModelRegistry | None = None,
        _chain_seen: frozenset[str] = frozenset(),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run or load two-level cached inference (supporting recursive two-pass cascades)."""
        if entry.alias in _chain_seen:
            raise ValueError(f"Cyclic base_model_alias chain involving {entry.alias!r}")

        stage_input_rgb = input_rgb
        if entry.base_model_alias and precomputed_rgb is None:
            active_reg = registry if registry is not None else self.load_registry()
            base_entry = active_reg.get(entry.base_model_alias)
            stage_input_rgb, _ = self.infer_cached(
                base_entry,
                input_rgb,
                palette,
                visible_mask,
                None,
                registry=active_reg,
                _chain_seen=_chain_seen | {entry.alias},
            )

        uses_source_rgb = entry.architecture in SOURCE_AWARE_ARCHITECTURES
        input_sha = hash_rgb_bytes(stage_input_rgb)
        if uses_source_rgb:
            src_sha = hash_rgb_bytes(input_rgb) if entry.base_model_alias else "self"
            vis_sha = (
                hashlib.sha256(
                    np.ascontiguousarray(visible_mask > 0, dtype=np.uint8).tobytes()
                ).hexdigest()
                if visible_mask is not None
                else "all"
            )
            input_sha = hashlib.sha256(
                f"{input_sha}:{src_sha}:{vis_sha}".encode("ascii")
            ).hexdigest()

        h, w = stage_input_rgb.shape[:2]
        raw_key = RawPredKey(
            weights_sha256=self._weights_sha(entry),
            input_rgb_sha256=input_sha,
            height=h,
            width=w,
            window=entry.input_size,
            target=entry.target_size,
            polish_strength=entry.polish_strength,
            refine_mode=entry.refine_mode,
            batch_size=self.batch_size,
            gate_threshold=entry.gate_threshold,
            gate_high_threshold=entry.gate_high_threshold,
            gate_max_component_pixels=entry.gate_max_component_pixels,
            gate_bridge_guard_delta=entry.gate_bridge_guard_delta,
        )

        def _compute() -> np.ndarray:
            if precomputed_rgb is not None:
                return precomputed_rgb
            model = self._get_model(entry)
            self.model_forward_calls += 1
            return _tiled_infer(
                model,
                stage_input_rgb,
                window=entry.input_size,
                target=entry.target_size,
                device=self.device,
                batch_size=self.batch_size,
                source_rgb=input_rgb if (uses_source_rgb and entry.base_model_alias) else None,
                visible_mask=visible_mask if uses_source_rgb else None,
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
                    entry,
                    input_rgb,
                    palette,
                    None,
                    pre.get((entry.alias, work_id, mode_name)),
                    registry=registry,
                )
                preds[entry.alias] = proj
                second_pass = None
                if run_idempotency and self.entry_is_runnable(entry, registry):
                    _, second_pass = self.infer_cached(
                        entry, proj, palette, None, None, registry=registry
                    )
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
        bloat_totals: dict[str, list[float]] = {m.alias: [] for m in registry.models}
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
            m.alias: {
                "authorial_1px_total": 0,
                "authorial_1px_color_matched": 0,
                "spurious_1px_count": 0,
            }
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
                bloat_totals,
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
        leaderboard = self._build_paired_leaderboard(
            registry, totals, bloat_totals, np_totals, px1_totals
        )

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
        digest_works = [
            {
                "id": w["id"],
                "title": w["title"],
                "artist": w["artist"],
                "width": w["width"],
                "height": w["height"],
                "cases": {
                    case_name: {
                        "models": {
                            alias: {"accuracy": m["accuracy"]}
                            for alias, m in case_data["models"].items()
                        },
                        "ab": case_data["ab"],
                    }
                    for case_name, case_data in w["cases"].items()
                },
            }
            for w in ui_works
        ]
        dig_paired = {
            "benchmark": benchmark_name,
            "benchmark_sha256": benchmark_sha256,
            "model_a": alias_a,
            "model_b": alias_b,
            "leaderboard": leaderboard,
            "ab_summary": ab_totals,
            "top_regressions": regressions[:20],
            "works": digest_works,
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
        bloat_totals: dict[str, list[float]],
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
        target_pal_size = max(1, len(palette))
        visible_pixels = int(np.count_nonzero(vis))
        ui_cases: dict[str, Any] = {}

        for case_name, input_rgb_raw in work["inputs"].items():
            input_rgb = np.asarray(input_rgb_raw, dtype=np.uint8)
            case_models: dict[str, Any] = {}
            preds: dict[str, np.ndarray] = {}
            # The nearest-color reference depends on the input, never on the model.
            nearest = project_to_palette(input_rgb, palette, vis)
            nearest_ok = np.all(nearest == target_rgb, axis=-1) & vis
            nearest_hits = int(np.count_nonzero(nearest_ok))
            correct: dict[str, np.ndarray] = {}
            hits: dict[str, int] = {}
            for entry in registry.models:
                raw_rgb, proj = self.infer_cached(
                    entry,
                    input_rgb,
                    palette,
                    vis,
                    pre.get((entry.alias, work_id, case_name)),
                    registry=registry,
                )
                preds[entry.alias] = proj
                raw_unique = _unique_rgb_count(raw_rgb[vis])
                bloat_totals[entry.alias].append((raw_unique - target_pal_size) / target_pal_size)

                ok = np.all(proj == target_rgb, axis=-1) & vis
                correct[entry.alias] = ok
                hits[entry.alias] = int(np.count_nonzero(ok))
                acc = 100.0 * hits[entry.alias] / max(1, visible_pixels)
                totals[entry.alias].setdefault(case_name, []).append(acc)

                common = int(np.count_nonzero(nearest_ok & ok))
                np_totals[entry.alias]["visible_pixels"] += visible_pixels
                np_totals[entry.alias]["a_right_b_wrong"] += nearest_hits - common
                np_totals[entry.alias]["a_wrong_b_right"] += hits[entry.alias] - common

                px1 = paired_single_pixel_summary(proj, target_rgb, vis)
                px1_totals[entry.alias]["authorial_1px_total"] += int(
                    px1["authorial_1px_total"] or 0
                )
                px1_totals[entry.alias]["authorial_1px_color_matched"] += int(
                    px1["authorial_1px_color_matched"] or 0
                )
                px1_totals[entry.alias]["spurious_1px_count"] += int(px1["spurious_1px_count"] or 0)

                rgba_out = np.zeros_like(target_rgba)
                rgba_out[vis, :3] = proj[vis]
                rgba_out[:, :, 3] = target_rgba[:, :, 3]
                case_models[entry.alias] = {
                    "image": _png_data_uri(rgba_out),
                    "accuracy": round(acc, 4),
                }

            ab_case = None
            if alias_a in preds and alias_b in preds:
                ab_case = paired_ab_breakdown(preds[alias_a], preds[alias_b], target_rgb, vis)
                for k in ab_totals:
                    ab_totals[k] += ab_case[k]
                if ab_case["a_right_b_wrong"] > 0:
                    reg_mask = correct[alias_a] & ~correct[alias_b]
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

            # Each direction needs only its exclusive hits. Full RGB comparisons
            # (including both-wrong colors) are reserved for the active A/B pair.
            for a, b in combinations(correct, 2):
                common = int(np.count_nonzero(correct[a] & correct[b]))
                if hits[a] == hits[b] == common:
                    continue
                for left, right in ((a, b), (b, a)):
                    pair_regressions.setdefault(f"{left}->{right}", []).append(
                        {
                            "work_id": work_id,
                            "title": work.get("title", work_id),
                            "case": case_name,
                            "a_right_b_wrong": hits[left] - common,
                            "a_wrong_b_right": hits[right] - common,
                            "visible_pixels": visible_pixels,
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
        bloat_totals: dict[str, list[float]],
        np_totals: dict[str, dict[str, int]],
        px1_totals: dict[str, dict[str, int]],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for entry in registry.models:
            by_case = {k: round(float(np.mean(v)), 4) for k, v in totals[entry.alias].items() if v}
            overall = round(float(np.mean(list(by_case.values()))), 4) if by_case else 0.0
            bloats = bloat_totals.get(entry.alias) or []
            mean_bloat = round(float(np.mean(bloats)), 4) if bloats else 0.0
            np_t = np_totals[entry.alias]
            p1 = px1_totals[entry.alias]
            auth_tot = max(1, p1["authorial_1px_total"])
            row: dict[str, Any] = {
                "alias": entry.alias,
                "role": entry.role,
                "job_id": entry.job_id,
                "architecture": entry.architecture,
                "loss_function": entry.loss_function,
                "overall_accuracy": overall,
                "raw_palette_bloat": mean_bloat,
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
            if entry.base_model_alias:
                row["base_model_alias"] = entry.base_model_alias
            rows.append(row)
        return rows

    def _resolve_verified_quasi_archive(self) -> tuple[Path, dict[str, Any], str] | None:
        """Locate the frozen calib45 reference archive matching `calib43_quasi/benchmark.json`."""
        raw_manifest = files("pixelarter.calib43_quasi").joinpath("benchmark.json").read_bytes()
        manifest = json.loads(raw_manifest)
        benchmark_sha = hashlib.sha256(raw_manifest).hexdigest()
        expected_archive_sha = str(manifest.get("archive_sha256", "")).strip().lower()
        if not expected_archive_sha:
            return None

        candidates: list[Path] = []
        paired_path = self.lab_dir / "paired_suite.json"
        if paired_path.is_file():
            try:
                spec = json.loads(paired_path.read_text(encoding="utf-8"))
                raw_arch = spec.get("archive_path")
                if raw_arch:
                    arch = Path(raw_arch)
                    if not arch.is_absolute():
                        arch = (paired_path.parent / arch).resolve()
                    candidates.append(arch)
            except (OSError, json.JSONDecodeError):
                pass
        candidates.append(self.lab_dir.parent / "runs/128-eval/pixelarter-calib45-reference.zip")

        seen: set[Path] = set()
        for cand in candidates:
            if cand in seen or not cand.is_file():
                continue
            seen.add(cand)
            if sha256_file(cand) == expected_archive_sha:
                return cand, manifest, benchmark_sha
        return None

    def evaluate_quasi_digest(
        self,
        registry: ModelRegistry,
        archive_path: Path,
        *,
        manifest: dict[str, Any] | None = None,
        benchmark_sha256: str = "",
    ) -> dict[str, Any]:
        """Evaluate all registered models (including two-pass cascades) on frozen `calib43_quasi`."""
        if manifest is None:
            raw_manifest = files("pixelarter.calib43_quasi").joinpath("benchmark.json").read_bytes()
            manifest = json.loads(raw_manifest)
            benchmark_sha256 = hashlib.sha256(raw_manifest).hexdigest()

        works = select_quasi_works(load_calib45_works(archive_path), manifest)
        total_visible = sum(int(w[0]["visible"]) for w in works)
        alias_a, alias_b = registry.resolve_ab()

        hits: dict[str, dict[str, int]] = {
            m.alias: dict.fromkeys(QUASI_CASES, 0) for m in registry.models
        }
        bloats: dict[str, list[float]] = {m.alias: [] for m in registry.models}
        iso_hits: dict[str, int] = {m.alias: 0 for m in registry.models}
        iso_totals: dict[str, int] = {m.alias: 0 for m in registry.models}
        ab_totals = {
            "visible_pixels": 0,
            "both_right": 0,
            "a_right_b_wrong": 0,
            "a_wrong_b_right": 0,
            "both_wrong_same": 0,
            "both_wrong_diff": 0,
        }

        for _info, rgba, visible, palette, inputs in works:
            target_rgb = rgba[:, :, :3]
            target_vis = target_rgb[visible]
            iso_vis = isolated_1px_mask(target_rgb)[visible]
            iso_count = int(iso_vis.sum())
            pal_u8 = np.ascontiguousarray(palette, dtype=np.uint8)
            target_pal_size = max(1, len(pal_u8))

            for case in QUASI_CASES:
                input_rgb = np.ascontiguousarray(inputs[case], dtype=np.uint8)
                case_preds: dict[str, np.ndarray] = {}
                for entry in registry.models:
                    raw_rgb, proj = self.infer_cached(
                        entry, input_rgb, pal_u8, visible, None, registry=registry
                    )
                    case_preds[entry.alias] = proj
                    raw_unique = _unique_rgb_count(raw_rgb[visible])
                    bloats[entry.alias].append((raw_unique - target_pal_size) / target_pal_size)

                    match_vec = np.all(proj[visible] == target_vis, axis=1)
                    hits[entry.alias][case] += int(match_vec.sum())
                    if case != "clean" and iso_count > 0:
                        iso_hits[entry.alias] += int(match_vec[iso_vis].sum())
                        iso_totals[entry.alias] += iso_count

                if alias_a in case_preds and alias_b in case_preds:
                    ab_case = paired_ab_breakdown(
                        case_preds[alias_a], case_preds[alias_b], target_rgb, visible
                    )
                    for k in ab_totals:
                        ab_totals[k] += ab_case[k]

        leaderboard: list[dict[str, Any]] = []
        for entry in registry.models:
            sc = quasi_scores(
                hits[entry.alias],
                total_visible,
                bloats[entry.alias],
                iso_hits[entry.alias],
                iso_totals[entry.alias],
            )
            row: dict[str, Any] = {
                "alias": entry.alias,
                "role": entry.role,
                "job_id": entry.job_id,
                "architecture": entry.architecture,
                **{k: round(float(v), 4) for k, v in sc.items()},
                "cases": {
                    case: round(100.0 * hits[entry.alias][case] / max(1, total_visible), 4)
                    for case in QUASI_CASES
                },
            }
            if entry.base_model_alias:
                row["base_model_alias"] = entry.base_model_alias
            leaderboard.append(row)

        return {
            "benchmark": "calib43_quasi",
            "benchmark_sha256": benchmark_sha256,
            "works": len(works),
            "inputs": len(works) * len(QUASI_CASES),
            "visible_pixels_per_case": total_visible,
            "model_a": alias_a,
            "model_b": alias_b,
            "leaderboard": leaderboard,
            "ab_summary": ab_totals,
        }

    def publish(
        self,
        registry: ModelRegistry,
        *,
        paired_ui: dict[str, Any] | None = None,
        paired_digest: dict[str, Any] | None = None,
        quasi_digest: dict[str, Any] | None = None,
        wild_ui: list[dict[str, Any]] | None = None,
        wild_digest: dict[str, Any] | None = None,
        paired_path: Path | None = None,
        wild_path: Path | None = None,
        auto_paired: bool = True,
        auto_quasi: bool = True,
    ) -> BuildStats:
        """Atomically publish `index.html`, `lab-data.js`, and `ai_digest.json`."""
        self.lab_dir.mkdir(parents=True, exist_ok=True)
        special_stats = self._publish_special_mode(registry)
        if special_stats is not None:
            return special_stats

        strokes_digest = None
        if paired_ui is None and paired_digest is None and auto_paired:
            paired_path = paired_path or self.lab_dir / "paired_suite.json"
            if paired_path.is_file():
                benchmark_name, benchmark_sha256, paired_works, strokes = load_batch_suite(
                    paired_path
                )
                paired_ui, paired_digest = self.evaluate_paired_cases(
                    registry,
                    paired_works,
                    benchmark_name=benchmark_name,
                    benchmark_sha256=benchmark_sha256,
                )
                if strokes and registry.models:
                    from pixelarter.lab.strokes import evaluate_strokes

                    strokes_digest = evaluate_strokes(
                        self,
                        registry,
                        registry.models,
                        benchmark_name,
                        benchmark_sha256,
                        paired_works,
                        wild_path=(wild_path or self.lab_dir / "wild_suite.json")
                        if wild_digest is not None
                        else None,
                    )
        if quasi_digest is None and auto_quasi and registry.models:
            if all(self.entry_is_runnable(m, registry) for m in registry.models):
                resolved_quasi = self._resolve_verified_quasi_archive()
                if resolved_quasi is not None:
                    q_arch, q_manifest, q_sha = resolved_quasi
                    quasi_digest = self.evaluate_quasi_digest(
                        registry,
                        q_arch,
                        manifest=q_manifest,
                        benchmark_sha256=q_sha,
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
            "quasi_paired": quasi_digest,
            "wild": wild_ui or [],
            "training_curves": curves,
            "cache_stats": stats.__dict__,
        }
        digest_models = self._digest_models(registry)

        digest_payload = {
            "schema_version": LAB_DIGEST_SCHEMA_VERSION,
            "generated_at": now,
            "default_a": alias_a,
            "default_b": alias_b,
            "models": digest_models,
            "paired": paired_digest,
            "quasi_paired": quasi_digest,
            "wild": wild_digest,
            "cache_stats": stats.__dict__,
        }

        self._train_diagnostic(registry, digest_payload, auto_paired)
        if strokes_digest is not None:
            digest_payload["strokes"] = strokes_digest

        template_html = (
            files("pixelarter.lab").joinpath("templates/lab-index.html").read_text(encoding="utf-8")
        )
        data_js = (
            "window.__PIXELARTER_LAB_DATA__ = "
            + json.dumps(ui_payload, ensure_ascii=False, separators=(",", ":")).replace(
                "<", "\\u003c"
            )
            + ";\n"
        )

        template_html = self._curator_view(
            template_html, digest_payload, bool(registry.models or wild_ui or paired_ui)
        )
        atomic_write_text(self.lab_dir / "lab-data.js", data_js)
        atomic_write_json(self.lab_dir / "ai_digest.json", digest_payload)
        atomic_write_text(self.lab_dir / "index.html", template_html)
        return stats

    def _train_diagnostic(self, registry, digest_payload, auto_paired):
        spec = self.lab_dir / "train_strokes.json"
        if auto_paired and spec.is_file():
            from .train_strokes import train_stroke_report

            digest_payload["train_strokes"] = train_stroke_report(self, registry, spec)

    def _curator_view(self, template_html, digest_payload, has_bench):
        if not (self.lab_dir / "curator.json").is_file():
            return template_html
        from pixelarter.curator.build import build, template

        digest_payload["curator"] = build(self.lab_dir)
        return template_html if has_bench else template()

    def _publish_special_mode(self, registry: ModelRegistry) -> BuildStats | None:
        if (
            self.lab_dir.name.startswith("lab-cloud-plan-")
            and (self.lab_dir / "cloud-preflight.json").is_file()
        ):
            from pixelarter.cloud_lab.preflight import publish

            return publish(self, registry)
        probe_spec = self.lab_dir / "selector_probe.json"
        if not probe_spec.is_file():
            return None
        probe_cfg = json.loads(probe_spec.read_text(encoding="utf-8"))
        if not probe_cfg.get("probe_only"):
            return None
        from pixelarter.lab.selector_probe import selector_probe_report

        probe_result = selector_probe_report(self, registry, probe_spec)
        now = datetime.now(UTC).isoformat()
        stats = BuildStats(
            model_forward_calls=self.model_forward_calls,
            raw_hits=self.cache.raw_hits,
            raw_misses=self.cache.raw_misses,
            proj_hits=self.cache.proj_hits,
            proj_misses=self.cache.proj_misses,
        )
        digest_payload = {
            "schema_version": LAB_DIGEST_SCHEMA_VERSION,
            "generated_at": now,
            "models": [m.to_dict() for m in registry.models],
            "selector_probe": probe_result,
            "cache_stats": stats.__dict__,
        }
        data_js = (
            "window.__PIXELARTER_LAB_DATA__ = "
            + json.dumps(digest_payload, ensure_ascii=False, separators=(",", ":")).replace(
                "<", "\u003c"
            )
            + ";\n"
        )
        atomic_write_text(self.lab_dir / "lab-data.js", data_js)
        atomic_write_json(self.lab_dir / "ai_digest.json", digest_payload)
        atomic_write_text(
            self.lab_dir / "index.html",
            "<!doctype html><meta charset=utf-8><title>Stage 9A Selector Probe</title>"
            "<pre>See ai_digest.json and selector_probe_result.json</pre>\n",
        )
        return stats

    @staticmethod
    def _digest_models(registry: ModelRegistry) -> list[dict[str, Any]]:
        digest_models: list[dict[str, Any]] = []
        for m in registry.models:
            item: dict[str, Any] = {
                "alias": m.alias,
                "job_id": m.job_id,
                "role": m.role,
                "architecture": m.architecture,
                "base_channels": m.base_channels,
                "num_blocks": m.num_blocks,
                "loss_function": m.loss_function,
                "epochs": m.epochs,
            }
            if m.base_model_alias:
                item["base_model_alias"] = m.base_model_alias
            digest_models.append(item)
        return digest_models
