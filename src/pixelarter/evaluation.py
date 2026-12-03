"""Paired, full-image evaluation on a known logical grid and work-specific palette."""

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import PIL
from PIL import Image, ImageFilter

from pixelarter.formats.pixelart import load_pixelart
from pixelarter.formats.png import hex_to_rgb
from pixelarter.palette.registry import get_builtin_palette
from pixelarter.view.render import render_preview

PROTOCOL = "pixelarter-rgb-v1"
CASES = {
    "clean": "Original logical RGB raster, transparent pixels black.",
    "blur_0.8": "Pillow GaussianBlur, radius 0.8 logical pixels.",
    "bilinear_half": "Bilinear resize to floor(width/2) x floor(height/2), minimum 1, then back.",
}


@dataclass(frozen=True)
class Work:
    id: str
    path: Path
    source_group: str | None = None
    expected_sha256: str | None = None


def _manifest_holdout(manifest_path: Path) -> list[Work]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ValueError("Expected a version 1 corpus manifest.")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not all(isinstance(s, dict) for s in samples):
        raise ValueError("Expected a list of samples in the corpus manifest.")
    train_groups = {
        s["source_group"] for s in samples if s.get("split") == "train" and s.get("source_group")
    }
    root = manifest_path.parent.resolve()
    train_paths = {
        (root / s["path"]).resolve()
        for s in samples
        if s.get("split") == "train" and isinstance(s.get("path"), str)
    }
    works = []
    for entry in samples:
        if entry.get("split") != "holdout":
            continue
        relative = entry.get("path")
        work_id = entry.get("id")
        if not isinstance(relative, str) or not isinstance(work_id, str) or not work_id:
            raise ValueError("Each holdout entry needs a path and a nonempty id.")
        path = (root / relative).resolve()
        if (
            Path(relative).is_absolute()
            or not path.is_relative_to(root)
            or path.suffix.lower() != ".pixelart"
        ):
            raise ValueError(f"{work_id}: expected a relative .pixelart path within the corpus.")
        group = entry.get("source_group")
        if group in train_groups or path in train_paths:
            raise ValueError(f"{work_id}: source group or file also occurs in train.")
        works.append(Work(work_id, path, group, entry.get("sha256")))
    if len({w.id for w in works}) != len(works) or len({w.path for w in works}) != len(works):
        raise ValueError("Duplicate holdout id or file in corpus manifest.")
    return sorted(works, key=lambda w: w.id)


def select_works(source: Path) -> list[Work]:
    if source.is_dir() and (source / "manifest.json").is_file():
        source = source / "manifest.json"
    if source.is_file() and source.suffix.lower() == ".json":
        return _manifest_holdout(source)
    if source.is_file() and source.suffix.lower() == ".pixelart":
        return [Work(source.name, source)]
    if not source.is_dir():
        raise ValueError(f"Expected a corpus manifest, .pixelart file or directory: {source}")
    if (source / "holdout").is_dir():
        source = source / "holdout"
    elif (source / "train").is_dir():
        raise ValueError("Corpus root has train but no holdout directory or manifest.")
    return [
        Work(p.relative_to(source).as_posix(), p)
        for p in sorted(source.rglob("*"))
        if p.is_file() and p.suffix.lower() == ".pixelart"
    ]


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rgb_predictor(config_path: Path, checkpoint_path: Path, device: str | None):
    import torch

    from pixelarter.config import load_config
    from pixelarter.inference.checkpoint import load_baseline_model
    from pixelarter.inference.pipeline import restore_tiled

    config_hash = file_sha256(config_path)
    config = load_config(str(config_path))
    if (config.model.head_type, config.model.in_channels, config.model.out_channels) != (
        "rgb",
        3,
        3,
    ):
        raise ValueError("Evaluation requires a three-channel RGB restoration model.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_hash = file_sha256(checkpoint_path)
    model = load_baseline_model(checkpoint_path, config.model, device)
    if checkpoint_hash != file_sha256(checkpoint_path) or config_hash != file_sha256(config_path):
        raise ValueError(
            "The checkpoint or configuration changed while loading. Retry on a stable copy."
        )
    predict = partial(
        restore_tiled,
        model,
        input_size=config.dataset.input_size,
        target_size=config.dataset.target_size,
        device=device,
    )
    return predict, {
        "checkpoint_sha256": checkpoint_hash,
        "config_sha256": config_hash,
        "device": device,
        "torch_version": str(torch.__version__),
    }


def write_report(path: Path, output: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(output + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fixed_inputs(clean: Image.Image) -> Iterator[tuple[str, Image.Image]]:
    yield "clean", clean
    yield "blur_0.8", clean.filter(ImageFilter.GaussianBlur(0.8))
    half = (max(1, clean.width // 2), max(1, clean.height // 2))
    reduced = clean.resize(half, Image.Resampling.BILINEAR)
    yield "bilinear_half", reduced.resize(clean.size, Image.Resampling.BILINEAR)


@dataclass
class CellCounts:
    cells: int = 0
    correct: int = 0
    edges: int = 0
    correct_edges: int = 0

    def add(self, other: "CellCounts") -> None:
        self.cells += other.cells
        self.correct += other.correct
        self.edges += other.edges
        self.correct_edges += other.correct_edges

    def report(self, clean: bool) -> dict:
        result = {
            "visible_cells": self.cells,
            "correct_cells": self.correct,
            "accuracy": self.correct / self.cells if self.cells else None,
            "edge_cells": self.edges,
            "correct_edge_cells": self.correct_edges,
            "edge_accuracy": self.correct_edges / self.edges if self.edges else None,
            "interior_accuracy": (
                (self.correct - self.correct_edges) / (self.cells - self.edges)
                if self.cells > self.edges
                else None
            ),
        }
        if clean:
            result["changed_clean_cells"] = self.cells - self.correct
        return result


class Reference:
    def __init__(self, path: Path):
        self.source_sha256 = file_sha256(path)
        art = load_pixelart(str(path))
        if self.source_sha256 != file_sha256(path):
            raise ValueError("Reference changed while loading. Retry on a stable copy.")
        colors = (
            get_builtin_palette(art.palette_id) if art.palette_mode == "builtin" else art.palette
        )
        if (
            art.width < 1
            or art.height < 1
            or art.indices.min() < 0
            or art.indices.max() >= len(colors)
        ):
            raise ValueError("Invalid logical grid or palette index.")
        if art.transparent_index is not None and not 0 <= art.transparent_index < len(colors):
            raise ValueError("Transparent index outside the work's palette.")

        rgba = np.asarray(render_preview(art))
        self.image = Image.fromarray(rgba[:, :, :3])
        self.visible = rgba[:, :, 3] != 0
        self.target = rgba[self.visible, :3]
        # Both endpoints of a changed in-bounds 4-neighbor pair are on a contour.
        horizontal = np.any(rgba[:, 1:] != rgba[:, :-1], axis=2)
        vertical = np.any(rgba[1:] != rgba[:-1], axis=2)
        edges = np.zeros(self.visible.shape, dtype=bool)
        edges[:, 1:] |= horizontal
        edges[:, :-1] |= horizontal
        edges[1:] |= vertical
        edges[:-1] |= vertical
        self.edges = edges[self.visible]

        opaque_colors = [
            hex_to_rgb(color) for i, color in enumerate(colors) if i != art.transparent_index
        ]
        # Lexicographic tie-breaking keeps the result independent of palette slot numbers.
        self.palette = np.array(sorted(set(opaque_colors)), dtype=np.int32).reshape(-1, 3)
        self.norms = np.sum(self.palette**2, axis=1, dtype=np.int32)

    def score(self, prediction: Image.Image) -> CellCounts:
        if prediction.size != self.image.size or prediction.mode != "RGB":
            raise ValueError("Prediction must be an RGB image on the reference logical grid.")
        pixels = np.asarray(prediction)[self.visible]
        counts = CellCounts(cells=len(pixels), edges=int(self.edges.sum()))
        # Bound the distance matrix even for large canvases. The query norm is constant
        # across candidates and can be dropped from the squared Euclidean distance.
        chunk = max(1, 1_048_576 // max(1, len(self.palette)))
        for start in range(0, len(pixels), chunk):
            region = slice(start, start + chunk)
            rgb = pixels[region].astype(np.int32)
            distances = self.norms - 2 * (rgb @ self.palette.T)
            restored = self.palette[np.argmin(distances, axis=1)]
            matched = np.all(restored == self.target[region], axis=1)
            counts.correct += int(np.count_nonzero(matched))
            counts.correct_edges += int(np.count_nonzero(matched & self.edges[region]))
        return counts


def evaluate(
    works: Iterable[Work], predict: Callable[[Image.Image], Image.Image] | None = None
) -> dict:
    methods = ["nearest_palette"] if predict is None else ["nearest_palette", "rgb_model"]
    totals = {case: {name: CellCounts() for name in methods} for case in CASES}
    results = []
    for work in works:
        try:
            reference = Reference(work.path)
            if work.expected_sha256 is not None and work.expected_sha256 != reference.source_sha256:
                raise ValueError("The .pixelart file does not match the manifest SHA-256.")
            cases = {}
            for case, image in fixed_inputs(reference.image):
                scores = {"nearest_palette": reference.score(image)}
                digest = hashlib.sha256(image.tobytes()).hexdigest()
                if predict is not None:
                    scores["rgb_model"] = reference.score(predict(image.copy()))
                for name, counts in scores.items():
                    totals[case][name].add(counts)
                cases[case] = {
                    "input_rgb_sha256": digest,
                    "methods": {name: c.report(case == "clean") for name, c in scores.items()},
                }
        except (OSError, ValueError) as error:
            raise ValueError(f"{work.id}: {error}") from error
        results.append(
            {
                "id": work.id,
                "source_group": work.source_group,
                "source_sha256": reference.source_sha256,
                "width": reference.image.width,
                "height": reference.image.height,
                "cases": cases,
            }
        )
    if not results:
        raise ValueError("No .pixelart references selected for evaluation.")
    return {
        "protocol": PROTOCOL,
        "pillow_version": PIL.__version__,
        "scoring": "Exact palette RGB on visible reference cells, four-neighbor contours, pooled counts.",
        "cases": CASES.copy(),
        "works": results,
        "summary": {
            case: {name: c.report(case == "clean") for name, c in scores.items()}
            for case, scores in totals.items()
        },
    }
