"""Pixelarter Lab: persistent microscopy bench, two-level cache, and AI digest."""

from pixelarter.lab.cache import (
    PROJECTION_VERSION,
    RAW_INFER_VERSION,
    ProjectedKey,
    RawPredKey,
    TwoLevelCache,
    hash_mask,
    hash_palette_ordered,
    hash_rgb_bytes,
    project_to_palette,
)
from pixelarter.lab.metrics import (
    PairedTagSet,
    TagRegion,
    paired_ab_breakdown,
    paired_single_pixel_summary,
    paired_vs_nearest_palette,
    wild_ab_diff,
    wild_model_metrics,
    worst_window_hotspot,
)
from pixelarter.lab.registry import ModelEntry, ModelRegistry
from pixelarter.lab.runner import BuildStats, LabRunner
from pixelarter.lab.wild import import_wild_manifest, sample_grid_from_source

__all__ = [
    "BuildStats",
    "LabRunner",
    "ModelEntry",
    "ModelRegistry",
    "PROJECTION_VERSION",
    "PairedTagSet",
    "ProjectedKey",
    "RAW_INFER_VERSION",
    "RawPredKey",
    "TagRegion",
    "TwoLevelCache",
    "hash_mask",
    "hash_palette_ordered",
    "hash_rgb_bytes",
    "import_wild_manifest",
    "paired_ab_breakdown",
    "paired_single_pixel_summary",
    "paired_vs_nearest_palette",
    "project_to_palette",
    "sample_grid_from_source",
    "wild_ab_diff",
    "wild_model_metrics",
    "worst_window_hotspot",
]
