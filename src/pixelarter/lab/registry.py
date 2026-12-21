"""Persistent model registry (`models.json`) for Pixelarter Lab."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

ModelRole = Literal["champion", "candidate", "baseline", "control", "archived"]
VALID_ROLES: frozenset[str] = frozenset(
    {"champion", "candidate", "baseline", "control", "archived"}
)
REGISTRY_SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    """Return lowercase SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via a same-directory temp file and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    """Serialize JSON with stable formatting and atomic replacement."""
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


@dataclass
class ModelEntry:
    """One registered Pixelarter checkpoint (standalone or two-pass cascade) inside `models.json`."""

    alias: str
    job_id: str
    role: ModelRole
    architecture: str
    base_channels: int
    num_blocks: int
    input_size: int = 64
    target_size: int = 16
    epochs: int = 100
    lr_schedule: str = "cosine_60_100"
    loss_function: str = "structural_v2"
    degradation_profile: str = ""
    corpus_sha256: str = ""
    trainer_revision: str = ""
    weights_path: str = ""
    weights_sha256: str = ""
    training_metrics_path: str = ""
    notes: str = ""
    added_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    polish_strength: float | None = None
    refine_mode: float | None = None
    base_model_alias: str | None = None
    gate_threshold: float | None = None
    gate_high_threshold: float | None = None
    gate_max_component_pixels: int | None = None
    gate_bridge_guard_delta: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for opt_key in (
            "polish_strength",
            "refine_mode",
            "base_model_alias",
            "gate_threshold",
            "gate_high_threshold",
            "gate_max_component_pixels",
            "gate_bridge_guard_delta",
        ):
            if payload.get(opt_key) is None:
                payload.pop(opt_key, None)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelEntry:
        role = data.get("role", "candidate")
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported model role: {role!r}")
        raw_polish = data.get("polish_strength")
        polish_val = None if raw_polish is None else float(raw_polish)
        raw_mode = data.get("refine_mode")
        mode_val = None if raw_mode is None else float(raw_mode)
        raw_base = data.get("base_model_alias")
        base_alias = (str(raw_base).strip() or None) if raw_base is not None else None
        raw_gate_th = data.get("gate_threshold")
        gate_th = None if raw_gate_th is None else float(raw_gate_th)
        raw_gate_hi = data.get("gate_high_threshold")
        gate_hi = None if raw_gate_hi is None else float(raw_gate_hi)
        raw_gate_cap = data.get("gate_max_component_pixels")
        gate_cap = None if raw_gate_cap is None else int(raw_gate_cap)
        raw_gate_bg = data.get("gate_bridge_guard_delta")
        gate_bg = None if raw_gate_bg is None else float(raw_gate_bg)
        return cls(
            alias=str(data["alias"]),
            job_id=str(data["job_id"]),
            role=role,
            architecture=str(data["architecture"]),
            base_channels=int(data["base_channels"]),
            num_blocks=int(data["num_blocks"]),
            input_size=int(data.get("input_size", 64)),
            target_size=int(data.get("target_size", 16)),
            epochs=int(data.get("epochs", 100)),
            lr_schedule=str(data.get("lr_schedule", "constant")),
            loss_function=str(data.get("loss_function", "mse")),
            degradation_profile=str(data.get("degradation_profile", "")),
            corpus_sha256=str(data.get("corpus_sha256", "")),
            trainer_revision=str(data.get("trainer_revision", "")),
            weights_path=str(data.get("weights_path", "")),
            weights_sha256=str(data.get("weights_sha256", "")),
            training_metrics_path=str(data.get("training_metrics_path", "")),
            notes=str(data.get("notes", "")),
            added_at=str(data.get("added_at", datetime.now(UTC).isoformat())),
            polish_strength=polish_val,
            refine_mode=mode_val,
            base_model_alias=base_alias,
            gate_threshold=gate_th,
            gate_high_threshold=gate_hi,
            gate_max_component_pixels=gate_cap,
            gate_bridge_guard_delta=gate_bg,
        )


@dataclass
class ModelRegistry:
    """Persistent collection of models plus default A/B comparison slots."""

    schema_version: int = REGISTRY_SCHEMA_VERSION
    default_a: str | None = None
    default_b: str | None = None
    models: list[ModelEntry] = field(default_factory=list)

    def get(self, alias: str) -> ModelEntry:
        for entry in self.models:
            if entry.alias == alias:
                return entry
        raise KeyError(f"Unknown model alias: {alias!r}")

    def find_by_job_id(self, job_id: str) -> ModelEntry | None:
        for entry in self.models:
            if entry.job_id == job_id:
                return entry
        return None

    def upsert(self, entry: ModelEntry) -> None:
        if entry.role not in VALID_ROLES:
            raise ValueError(f"Unsupported model role: {entry.role!r}")
        for idx, existing in enumerate(self.models):
            if existing.alias == entry.alias:
                self.models[idx] = entry
                return
        self.models.append(entry)

    def set_ab_roles(self, model_a: str, model_b: str) -> None:
        self.get(model_a)
        self.get(model_b)
        if model_a == model_b:
            raise ValueError("Model A and Model B must be distinct aliases")
        self.default_a = model_a
        self.default_b = model_b

    def resolve_ab(self) -> tuple[str | None, str | None]:
        aliases = [m.alias for m in self.models]
        a = self.default_a if self.default_a in aliases else None
        b = self.default_b if self.default_b in aliases else None
        if a is None:
            champ = next((m.alias for m in self.models if m.role == "champion"), None)
            a = champ or (aliases[0] if aliases else None)
        if b is None:
            cand = next(
                (m.alias for m in self.models if m.role == "candidate" and m.alias != a),
                None,
            )
            b = cand or next((x for x in aliases if x != a), None)
        return a, b

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "default_a": self.default_a,
            "default_b": self.default_b,
            "models": [m.to_dict() for m in self.models],
        }

    def save(self, path: Path) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> ModelRegistry:
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        models = [ModelEntry.from_dict(item) for item in raw.get("models", [])]
        return cls(
            schema_version=int(raw.get("schema_version", REGISTRY_SCHEMA_VERSION)),
            default_a=raw.get("default_a"),
            default_b=raw.get("default_b"),
            models=models,
        )
