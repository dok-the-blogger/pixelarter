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
from pixelarter.lab.paired import (
    DEFAULT_COMPACT_CALIB43_WORKS,
    DEFAULT_COMPACT_CASES,
    load_paired_suite,
    write_paired_suite_manifest,
)
from pixelarter.lab.registry import ModelEntry, ModelRegistry
from pixelarter.lab.runner import BuildStats, LabRunner
from pixelarter.lab.server import (
    CHALLENGE_DETAIL,
    DEFAULT_LAB_HOST,
    DEFAULT_LAB_PORT,
    LabLiveWorkspace,
    LabRequestError,
    create_lab_http_server,
    detect_wild_cell_size,
    ensure_server_token_file,
    fit_wild_palette,
    serve_lab,
)
from pixelarter.lab.wild import import_wild_manifest, sample_grid_from_source

__all__ = [
    "BuildStats",
    "CHALLENGE_DETAIL",
    "DEFAULT_COMPACT_CALIB43_WORKS",
    "DEFAULT_COMPACT_CASES",
    "DEFAULT_LAB_HOST",
    "DEFAULT_LAB_PORT",
    "LabLiveWorkspace",
    "LabRequestError",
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
    "create_lab_http_server",
    "detect_wild_cell_size",
    "ensure_server_token_file",
    "fit_wild_palette",
    "hash_mask",
    "hash_palette_ordered",
    "hash_rgb_bytes",
    "import_wild_manifest",
    "load_paired_suite",
    "paired_ab_breakdown",
    "paired_single_pixel_summary",
    "paired_vs_nearest_palette",
    "project_to_palette",
    "sample_grid_from_source",
    "serve_lab",
    "wild_ab_diff",
    "wild_model_metrics",
    "worst_window_hotspot",
    "write_paired_suite_manifest",
]
