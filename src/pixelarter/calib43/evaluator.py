"""Evaluate the 43 native-1x artworks using their original rasters and golden outputs."""

import csv
import hashlib
import json
from importlib.resources import files

import torch

from pixelarter.calib45.cache import model_directory
from pixelarter.calib45.evaluator import CASES, load_works, measure
from pixelarter.calib45.gallery import make_cards


def select_works(works, manifest):
    by_id = {work[0]["id"]: work for work in works}
    selected = [by_id[key] for key in manifest["works"]]
    if (
        len(set(manifest["works"])) != 43
        or len(selected) != 43
        or sum(work[0]["visible"] for work in selected) != manifest["visible_pixels_per_case"]
    ):
        raise ValueError("ai_eval_benchmark_changed")
    return selected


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
        frozen = files("pixelarter.calib45")
        golden = json.loads(frozen.joinpath("calib45-controls.json").read_bytes())
        gpu = torch.cuda.get_device_name()
        runtime = [gpu, str(torch.__version__), torch.version.cuda]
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
            meta, metrics, reused = measure(work, spec, works, cards, golden, cache, notify)
            if spec["control"]:
                if meta["visible_rgb_sha256"] != manifest["control_sha256"][spec["key"]]:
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
            "benchmark": "calib43",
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
        page = frozen.joinpath("pixelarter-comparison.html").read_text(encoding="utf-8")
        data = json.dumps(
            {"works": cards, "models": rows}, ensure_ascii=False, separators=(",", ":")
        )
        (work / "comparison.html").write_text(
            page.replace("calib45", "calib43").replace(
                "__PIXELARTER_DATA__", data.replace("<", "\\u003c")
            ),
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
