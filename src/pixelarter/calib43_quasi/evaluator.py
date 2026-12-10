"""Evaluate the 43 native-1x works under independent quasi-pixelart degradations (calib43_quasi)."""

import csv
import hashlib
import json
from importlib.resources import files
from statistics import mean

import numpy as np
import torch

from pixelarter.calib45.cache import model_directory, read_work, save_work
from pixelarter.calib45.evaluator import load_model, load_works, project, restore
from pixelarter.calib45.gallery import png

from .degradations import CASES, generate_quasi_inputs, isolated_1px_mask


def select_works(works, manifest):
    by_id = {work[0]["id"]: work for work in works}
    selected = []
    seed_version = manifest.get("seed_version", "calib43_quasi_v1")
    for key in manifest["works"]:
        info, rgba, visible, palette, _ = by_id[key]
        quasi_inputs = generate_quasi_inputs(rgba[:, :, :3], key, seed_version=seed_version)
        selected.append((info, rgba, visible, palette, quasi_inputs))
    if (
        len(set(manifest["works"])) != 43
        or len(selected) != 43
        or sum(work[0]["visible"] for work in selected) != manifest["visible_pixels_per_case"]
    ):
        raise ValueError("ai_eval_benchmark_changed")
    return selected


def make_cards(works):
    cards = []
    for info, rgba, _, _, inputs in works:
        case_cards = {}
        for case in CASES:
            framed = np.zeros_like(rgba)
            framed[:, :, :3] = inputs[case]
            framed[:, :, 3] = rgba[:, :, 3]
            case_cards[case] = {"input": png(framed), "models": []}
        cards.append(
            {
                "id": info["id"],
                "title": info["title"],
                "artist": info["artist"],
                "truth": png(rgba),
                "cases": case_cards,
            }
        )
    return cards


def _unique_rgb_count(pixels_u8: np.ndarray) -> int:
    packed = (
        (pixels_u8[:, 0].astype(np.int32) << 16)
        | (pixels_u8[:, 1].astype(np.int32) << 8)
        | pixels_u8[:, 2].astype(np.int32)
    )
    return int(np.unique(packed).size)


def scores(hits, visible, bloat_values, iso_hits, iso_total):
    case = {k: 100.0 * value / visible for k, value in hits.items()}
    groups = {
        "clean": case["clean"],
        "grid_quasi": mean(
            case[k] for k in ("subpixel_bicubic", "quasi_grid_3x_medoid", "quasi_grid_4x_mean")
        ),
        "halo_drift": mean(case[k] for k in ("aa_halo_edge", "palette_drift_dust")),
        "craft": mean(case[k] for k in ("craft_l_double_jaggy", "craft_encroach_band")),
        "compound": case["compound_quasi_hard"],
    }
    raw_palette_bloat = float(mean(bloat_values)) if bloat_values else 0.0
    isolated_1px_recall = 100.0 * iso_hits / iso_total if iso_total > 0 else 100.0
    return {
        "balanced": mean(groups.values()),
        **groups,
        "raw_palette_bloat": raw_palette_bloat,
        "isolated_1px_recall": isolated_1px_recall,
    }


def measure(work, spec, works, cards, cache, notify):
    model, training_time = load_model(spec, work)
    model = model.to("cuda")
    totals = dict.fromkeys(CASES, 0)
    aggregate = hashlib.sha256()
    bloat_values: list[float] = []
    iso_hits = 0
    iso_total = 0
    reused = 0

    for index, ((info, rgba, visible, palette, inputs), card) in enumerate(
        zip(works, cards, strict=True), 1
    ):
        path = cache / f"{index}.rgb"
        stats_path = cache / f"{index}.stats.json"
        saved = read_work(path, len(CASES) * info["visible"] * 3, len(CASES))
        cached_stats = None
        if saved is not None and stats_path.is_file():
            try:
                cached_stats = json.loads(stats_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cached_stats = None

        if (
            saved is not None
            and isinstance(cached_stats, dict)
            and len(cached_stats.get("bloat", [])) == len(CASES)
        ):
            _, pixels = saved
            outputs = np.frombuffer(pixels, dtype=np.uint8).reshape(len(CASES), -1, 3)
            work_bloat = [float(v) for v in cached_stats["bloat"]]
            reused += 1
        else:
            out_list = []
            work_bloat = []
            target_pal_size = max(1, len(palette))
            for case in CASES:
                raw_rgb = restore(
                    model, inputs[case], spec["input_size"], spec["target_size"], "cuda", 64
                )
                raw_unique = _unique_rgb_count(raw_rgb[visible])
                work_bloat.append((raw_unique - target_pal_size) / target_pal_size)
                out_list.append(project(raw_rgb, visible, palette))
            outputs = np.stack(out_list)
            save_work(path, 0, outputs.tobytes())
            stats_path.write_text(json.dumps({"bloat": work_bloat}), encoding="utf-8")

        bloat_values.extend(work_bloat)
        target_vis = rgba[visible, :3]
        iso_vis = isolated_1px_mask(rgba[:, :, :3])[visible]
        iso_count = int(iso_vis.sum())

        for case, output in zip(CASES, outputs, strict=True):
            match_vec = np.all(output == target_vis, axis=1)
            matched = int(match_vec.sum())
            totals[case] += matched
            if case != "clean" and iso_count > 0:
                iso_hits += int(match_vec[iso_vis].sum())
                iso_total += iso_count
            aggregate.update(output.tobytes())
            restored = np.zeros_like(rgba)
            restored[visible, :3] = output
            restored[:, :, 3] = rgba[:, :, 3]
            card["cases"][case]["models"].append(
                [png(restored), round(100.0 * matched / info["visible"], 4)]
            )
        notify(index, reused)

    meta = dict(
        spec,
        **training_time,
        evaluation_device="cuda",
        precision="float32",
        visible_rgb_sha256=aggregate.hexdigest(),
        images_matched=len(works) * len(CASES) if spec["control"] else None,
        cpu_rechecks=0,
    )
    return (
        meta,
        scores(totals, sum(w[0]["visible"] for w in works), bloat_values, iso_hits, iso_total),
        reused,
    )


def evaluate(request, work, progress):
    try:
        raw = files(__package__).joinpath("benchmark.json").read_bytes()
        manifest = json.loads(raw)
        archive = work / "calib45.zip"
        with archive.open("rb") as stream:
            archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            hashlib.sha256(raw).hexdigest() != request["benchmark_sha256"]
            or archive_sha != manifest["archive_sha256"]
        ):
            raise ValueError("ai_eval_benchmark_changed")
        if not torch.cuda.is_available():
            raise ValueError("ai_eval_cuda_required")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(1)

        works = select_works(load_works(archive), manifest)
        n_inputs = len(works) * len(CASES)
        cards = make_cards(works)
        gpu = torch.cuda.get_device_name()
        runtime = [gpu, str(torch.__version__), torch.version.cuda]
        control_hashes = manifest.get("control_sha256") or {}
        records, rows = [], []
        reused_total = 0

        for index, spec in enumerate(request["models"], 1):

            def notify(completed, reused, *, index=index, previous=reused_total):
                progress(
                    stage="evaluating",
                    model_index=index,
                    models_total=len(request["models"]),
                    works_completed=completed,
                    works_reused=previous + reused,
                    works=len(works),
                    device="cuda",
                    gpu_name=gpu,
                )

            notify(0, 0)
            cache = model_directory(request, spec, runtime)
            meta, metrics, reused = measure(work, spec, works, cards, cache, notify)
            if spec["control"] and spec["key"] in control_hashes:
                if meta["visible_rgb_sha256"] != control_hashes[spec["key"]]:
                    raise ValueError("ai_eval_control_mismatch")
                meta["images_matched"] = n_inputs
            records.append(meta)
            reused_total += reused
            rows.append(
                {
                    "model": meta["key"],
                    "architecture": meta["model_name"],
                    "base_channels": meta["base_channels"],
                    "num_blocks": meta["num_blocks"],
                    "input_size": meta["input_size"],
                    "epochs": meta["epochs_completed"],
                    "lr_schedule": meta["lr_schedule"],
                    "loss_function": meta["loss_function"],
                    "cumulative_train_seconds": meta["cumulative_train_seconds"],
                    "training_time_source": meta["training_time_source"],
                    **{key: round(value, 7) for key, value in metrics.items()},
                }
            )

        report = {
            "benchmark": "calib43_quasi",
            "benchmark_sha256": request["benchmark_sha256"],
            "works": len(works),
            "inputs": n_inputs,
            "visible_pixels_per_case": manifest["visible_pixels_per_case"],
            "gpu": gpu,
            "torch_version": str(torch.__version__),
            "checkpoints": records,
        }
        (work / "checkpoints.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (work / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        page = files(__package__).joinpath("pixelarter-comparison.html").read_text(encoding="utf-8")
        data = json.dumps(
            {"works": cards, "models": rows}, ensure_ascii=False, separators=(",", ":")
        )
        (work / "comparison.html").write_text(
            page.replace("__PIXELARTER_DATA__", data.replace("<", "\\u003c")),
            encoding="utf-8",
        )
        progress(
            stage="evaluation_verified",
            works=len(works),
            works_reused=reused_total,
            device="cuda",
            gpu_name=gpu,
        )
        return 0
    except Exception as exc:
        code = str(exc)
        if code not in {
            "ai_eval_cuda_required",
            "ai_eval_control_mismatch",
            "ai_eval_benchmark_changed",
            "ai_eval_geometry_mismatch",
        }:
            code = "ai_eval_worker_failed"
        progress(stage="evaluation_failed", eval_error=code)
        raise
