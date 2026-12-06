"""Frozen calib45 rasters, tiled model inference and visible palette-pixel scoring."""

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image

CASES = (
    "clean",
    "x",
    "y",
    "xy",
    "jpeg70_420",
    "jpeg80_444",
    "blur05",
    "blur08",
    "blur05_jpeg70_420",
)


def image_from(archive, name, mode, expected):
    with Image.open(io.BytesIO(archive.read(name))) as image:
        raster = np.array(image.convert(mode))
    if hashlib.sha256(raster.tobytes()).hexdigest() != expected:
        raise ValueError("ai_eval_benchmark_changed")
    return raster


def load_works(path):
    works = []
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("reference.json"))
        for info in manifest["works"]:
            key = info["id"]
            rgba = image_from(archive, f"targets/{key}.png", "RGBA", info["target_rgba_sha256"])
            visible = rgba[:, :, 3] != 0
            if int(visible.sum()) != info["visible"]:
                raise ValueError("ai_eval_benchmark_changed")
            inputs = {
                case: image_from(
                    archive, f"inputs/{key}/{case}.png", "RGB", info["input_rgb_sha256"][case]
                )
                for case in CASES
            }
            palette = np.array(
                [list(bytes.fromhex(color)) for color in info["palette"]], dtype=np.int32
            )
            works.append((info, rgba, visible, palette, inputs))
    if len(works) != 45 or sum(w[0]["visible"] for w in works) != 147538:
        raise ValueError("ai_eval_benchmark_changed")
    return works


@torch.inference_mode()
def restore(model, image, window, target, device, batch_size):
    height, width = image.shape[:2]
    before = (window - target) // 2
    after = window - target - before
    # The upstream Pillow-backed reflect padding repeats even for images smaller than a tile.
    padded = np.pad(
        image,
        ((before, after + (-height) % target), (before, after + (-width) % target), (0, 0)),
        mode="reflect",
    )
    tensor = torch.from_numpy(padded).permute(2, 0, 1).contiguous().float().div_(255)
    coords = [(y, x) for y in range(0, height, target) for x in range(0, width, target)]
    canvas = torch.empty(3, height, width)
    for start in range(0, len(coords), batch_size):
        batch = coords[start : start + batch_size]
        tiles = torch.stack([tensor[:, y : y + window, x : x + window] for y, x in batch]).to(
            device
        )
        predictions = model(tiles).cpu()
        top = (predictions.shape[-2] - target) // 2
        left = (predictions.shape[-1] - target) // 2
        for prediction, (y, x) in zip(predictions, batch, strict=True):
            h, w = min(target, height - y), min(target, width - x)
            canvas[:, y : y + h, x : x + w] = prediction[:, top : top + h, left : left + w]
    # torchvision.to_pil_image converts float RGB to uint8 by truncating after scaling.
    return (canvas.clamp_(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def project(rgb, visible, palette):
    pixels = rgb[visible].astype(np.int32)
    norms = (palette**2).sum(axis=1, dtype=np.int32)
    restored = np.empty(pixels.shape, dtype=np.uint8)
    chunk = max(1, 1048576 // len(palette))
    for start in range(0, len(pixels), chunk):
        part = pixels[start : start + chunk]
        nearest = np.argmin(norms - 2 * (part @ palette.T), axis=1)
        restored[start : start + len(part)] = palette[nearest]
    return restored


def load_model(spec, work):
    from pixelarter.config import ModelConfig
    from pixelarter.models.factory import build_model, canonical_model_name

    from .timing import evaluation_duration

    checkpoint = torch.load(work / (spec["key"] + ".pth"), map_location="cpu", weights_only=True)
    config = checkpoint.get("config", {})
    model, dataset = config.get("model", {}), config.get("dataset", {})
    loss_function = config.get("training", {}).get("loss", "mse")
    if (
        canonical_model_name(model.get("name", spec["model_name"])) != spec["model_name"]
        or model.get("base_channels", spec["base_channels"]) != spec["base_channels"]
        or model.get("num_blocks", spec["num_blocks"]) != spec["num_blocks"]
        or dataset.get("input_size", spec["input_size"]) != spec["input_size"]
        or dataset.get("target_size", spec["target_size"]) != spec["target_size"]
        or loss_function != spec.get("loss_function", loss_function)
        or checkpoint.get("epoch", spec["epochs_completed"] - 1) + 1 != spec["epochs_completed"]
    ):
        raise ValueError("ai_eval_geometry_mismatch")
    network = build_model(
        ModelConfig(
            name=spec["model_name"],
            base_channels=spec["base_channels"],
            num_blocks=spec["num_blocks"],
        )
    )
    network.load_state_dict(checkpoint["model_state_dict"], strict=True)
    duration = evaluation_duration(
        checkpoint.get("timing"), spec["epochs_completed"], spec.get("receipt_timing")
    )
    return network.eval(), {**duration, "loss_function": loss_function}


def scores(hits, visible):
    case = {k: 100 * value / visible for k, value in hits.items()}
    groups = {
        "clean": case["clean"],
        "resize": mean(case[k] for k in ("x", "y", "xy")),
        "jpeg": mean(case[k] for k in ("jpeg70_420", "jpeg80_444")),
        "blur": mean(case[k] for k in ("blur05", "blur08")),
        "blur_jpeg": case["blur05_jpeg70_420"],
    }
    return {"balanced": mean(groups.values()), **groups, "xy": case["xy"]}


def infer_work(spec, model, canonical, info, visible, palette, inputs, golden):
    outputs = []
    rechecks = 0
    for case, rgb in inputs.items():
        output = project(
            restore(model, rgb, spec["input_size"], spec["target_size"], "cuda", 64),
            visible,
            palette,
        )
        if spec["control"]:
            expected = golden[info["id"]][case][spec["key"]]
            if hashlib.sha256(output.tobytes()).hexdigest() != expected:
                rechecks += 1
                output = project(
                    restore(canonical, rgb, spec["input_size"], spec["target_size"], "cpu", 1),
                    visible,
                    palette,
                )
                if hashlib.sha256(output.tobytes()).hexdigest() != expected:
                    raise ValueError("ai_eval_control_mismatch")
        outputs.append(output)
    return rechecks, np.stack(outputs)


def measure(work, spec, works, cards, golden, cache, notify):
    import copy

    from .cache import read_work, save_work
    from .gallery import png

    model, training_time = load_model(spec, work)
    # Only an image with a CUDA/CPU numerical difference uses the original single-tile CPU path.
    canonical = copy.deepcopy(model) if spec["control"] else None
    model = model.to("cuda")
    key = spec["key"]
    totals = dict.fromkeys(CASES, 0)
    aggregate = hashlib.sha256()
    rechecks = 0
    reused = 0
    for index, ((info, rgba, visible, palette, inputs), card) in enumerate(
        zip(works, cards, strict=True), 1
    ):
        path = cache / f"{index}.rgb"
        saved = read_work(path, len(CASES) * info["visible"] * 3, len(CASES))
        if saved is None:
            work_rechecks, outputs = infer_work(
                spec, model, canonical, info, visible, palette, inputs, golden
            )
        else:
            work_rechecks, pixels = saved
            outputs = np.frombuffer(pixels, dtype=np.uint8).reshape(len(CASES), -1, 3)
            reused += 1
        rechecks += work_rechecks
        for case, output in zip(CASES, outputs, strict=True):
            matched = int(np.all(output == rgba[visible, :3], axis=1).sum())
            if spec["control"] and matched != info["control_correct"][key][case]:
                raise ValueError("ai_eval_control_mismatch")
            totals[case] += matched
            aggregate.update(output.tobytes())
            restored = np.zeros_like(rgba)
            restored[visible, :3] = output
            restored[:, :, 3] = rgba[:, :, 3]
            card["cases"][case]["models"].append(
                [png(restored), round(100 * matched / info["visible"], 4)]
            )
        if saved is None:
            save_work(path, work_rechecks, outputs.tobytes())
        notify(index, reused)
    meta = dict(
        spec,
        **training_time,
        evaluation_device="cuda",
        precision="float32",
        visible_rgb_sha256=aggregate.hexdigest(),
        images_matched=405 if spec["control"] else None,
        cpu_rechecks=rechecks,
    )
    return meta, scores(totals, sum(w[0]["visible"] for w in works)), reused


def evaluate(request, work, progress):
    """Evaluate verified inputs in work. Publish progress through the caller's callback."""
    from .cache import model_directory
    from .gallery import make_cards, write_gallery

    try:
        if not torch.cuda.is_available():
            raise ValueError("ai_eval_cuda_required")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(1)
        golden = json.loads(
            Path(__file__).with_name("calib45-controls.json").read_text(encoding="utf-8")
        )
        works = load_works(work / "calib45.zip")
        cards = make_cards(works)
        records, rows = [], []
        gpu = torch.cuda.get_device_name()
        runtime = [gpu, str(torch.__version__), torch.version.cuda]
        reused_total = 0
        for index, spec in enumerate(request["models"], 1):

            def notify(completed, reused, *, index=index, previous=reused_total):
                progress(
                    stage="evaluating",
                    model_index=index,
                    models_total=len(request["models"]),
                    works_completed=completed,
                    works_reused=previous + reused,
                    works=45,
                    device="cuda",
                    gpu_name=gpu,
                )

            notify(0, 0)
            cache = model_directory(request, spec, runtime)
            meta, metrics, reused = measure(work, spec, works, cards, golden, cache, notify)
            reused_total += reused
            records.append(meta)
            rows.append(
                {
                    "model": meta["key"],
                    "architecture": meta["model_name"],
                    "base_channels": meta["base_channels"],
                    "num_blocks": meta["num_blocks"],
                    "input_size": meta["input_size"],
                    "epochs": meta["epochs_completed"],
                    "lr_schedule": meta["lr_schedule"],
                    "loss_function": meta.get("loss_function", "mse"),
                    "cumulative_train_seconds": meta["cumulative_train_seconds"],
                    "training_time_source": meta["training_time_source"],
                    **{k: round(v, 7) for k, v in metrics.items()},
                }
            )
        report = {
            "benchmark": "calib45",
            "benchmark_sha256": request["benchmark_sha256"],
            "works": 45,
            "inputs": 405,
            "visible_pixels_per_case": 147538,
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
        write_gallery(work / "comparison.html", cards, rows)
        progress(
            stage="evaluation_verified",
            works=45,
            works_reused=reused_total,
            device="cuda",
            gpu_name=gpu,
        )
        return 0
    except Exception as exc:
        message = str(exc)
        code = (
            message
            if message
            in {
                "ai_eval_cuda_required",
                "ai_eval_control_mismatch",
                "ai_eval_benchmark_changed",
                "ai_eval_geometry_mismatch",
            }
            else "ai_eval_worker_failed"
        )
        progress(stage="evaluation_failed", eval_error=code)
        raise
