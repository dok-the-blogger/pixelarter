"""Export a trusted local Pixelarter checkpoint without publishing training state."""

import argparse
import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper
from safetensors.torch import save_file
from webgpu_graph import bound_concat_inputs, validate_webgpu_graph

from pixelarter.config import ModelConfig, load_config
from pixelarter.inference.checkpoint import load_checkpoint
from pixelarter.models.factory import build_model
from pixelarter.models.palette_refiner import (
    PaletteRefinerCNN,
    extract_candidate_palette,
    extract_stage82_candidate_palette,
)


class CenterCropModel(torch.nn.Module):
    """Wrap a Pixelarter network to emit the clamped center target tile."""

    def __init__(self, model: torch.nn.Module, target_size: int) -> None:
        super().__init__()
        self.model = model
        self.target_size = target_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.model(x)
        top = (y.shape[-2] - self.target_size) // 2
        left = (y.shape[-1] - self.target_size) // 2
        return y[:, :, top : top + self.target_size, left : left + self.target_size].clamp(0, 1)


class PolishedCenterCropModel(torch.nn.Module):
    """Wrap a Stage 6/7 controllable network with explicit `polish` strength tensor [1, 1, 1, 1]."""

    def __init__(self, model: torch.nn.Module, target_size: int) -> None:
        super().__init__()
        self.model = model
        self.target_size = target_size

    def forward(self, x: torch.Tensor, polish: torch.Tensor) -> torch.Tensor:
        y = self.model(x, polish_strength=polish)
        top = (y.shape[-2] - self.target_size) // 2
        left = (y.shape[-1] - self.target_size) // 2
        return y[:, :, top : top + self.target_size, left : left + self.target_size].clamp(0, 1)


class PaletteRefinerCenterCrop(torch.nn.Module):
    """Wrap PaletteRefinerCNN with external `palette` [1, K, C] and `polish` [1, 1, 1, 1]."""

    def __init__(self, model: PaletteRefinerCNN, target_size: int) -> None:
        super().__init__()
        self.model = model
        self.target_size = target_size

    def forward(
        self,
        x: torch.Tensor,
        palette: torch.Tensor,
        polish: torch.Tensor,
    ) -> torch.Tensor:
        y = self.model(x, polish_strength=polish, palette=palette)
        top = (y.shape[-2] - self.target_size) // 2
        left = (y.shape[-1] - self.target_size) // 2
        return y[:, :, top : top + self.target_size, left : left + self.target_size].clamp(0, 1)


def _attach_default_polish_initializer(path: Path, default_polish: float = 1.0) -> None:
    """Attach a default [1, 1, 1, 1] initializer for `polish` so callers may omit it."""
    proto = onnx.load(str(path))
    if not any(init.name == "polish" for init in proto.graph.initializer):
        proto.graph.initializer.append(
            helper.make_tensor("polish", TensorProto.FLOAT, [1, 1, 1, 1], [float(default_polish)])
        )
        onnx.checker.check_model(proto)
        onnx.save(proto, str(path))


def _extract_state_dict(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Support both full training checkpoints and exported weights.pth dictionaries."""
    state = checkpoint.get("model_state_dict")
    if isinstance(state, dict) and state:
        return state
    if checkpoint and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in checkpoint.items()):
        return checkpoint
    raise ValueError("Checkpoint contains neither 'model_state_dict' nor a flat tensor state_dict")


def _resolve_model_spec(
    checkpoint: dict[str, Any],
    config_path: Path | None,
    *,
    model_name: str | None = None,
    base_channels: int | None = None,
    num_blocks: int | None = None,
    input_size: int | None = None,
    target_size: int | None = None,
) -> tuple[ModelConfig, int, int]:
    """Resolve model architecture and tile geometry from checkpoint, config file, or explicit flags."""
    saved = checkpoint.get("config")
    if is_dataclass(saved):
        saved = asdict(saved)
    if isinstance(saved, dict) and "model" in saved and "dataset" in saved:
        model_config = ModelConfig(**saved["model"])
        n, t = int(saved["dataset"]["input_size"]), int(saved["dataset"]["target_size"])
        if config_path is not None:
            cfg = load_config(str(config_path))
            if cfg.model != model_config or (cfg.dataset.input_size, cfg.dataset.target_size) != (n, t):
                raise ValueError("Explicit config does not match the checkpoint")
        return model_config, n, t
    if config_path is not None:
        cfg = load_config(str(config_path))
        return cfg.model, int(cfg.dataset.input_size), int(cfg.dataset.target_size)
    if model_name is not None:
        model_config = ModelConfig(
            name=model_name,
            base_channels=base_channels if base_channels is not None else 128,
            num_blocks=num_blocks if num_blocks is not None else 16,
        )
        return (
            model_config,
            input_size if input_size is not None else 64,
            target_size if target_size is not None else 16,
        )
    raise ValueError("Checkpoint has no saved configuration; provide --config or --model-name")


def _build_sample_palette(
    sample: torch.Tensor,
    *,
    palette_version: int,
    palette_size: int,
    fine_buckets: bool,
) -> torch.Tensor:
    if palette_version >= 2:
        return extract_stage82_candidate_palette(sample, palette_size=palette_size)
    return extract_candidate_palette(sample, palette_size=palette_size, fine_buckets=fine_buckets)


def _assert_onnx_close(
    session: ort.InferenceSession, feeds: dict[str, np.ndarray], expected: np.ndarray
) -> float:
    actual = session.run(["output"], feeds)[0]
    if not np.isfinite(actual).all():
        raise ValueError("ONNX produced nonfinite values")
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    return float(np.max(np.abs(actual - expected)))


def _verify_sample_parity(
    wrapper: torch.nn.Module,
    session: ort.InferenceSession,
    sample: torch.Tensor,
    *,
    supports_polish: bool,
    default_polish: float,
    requires_palette: bool,
    palette_version: int,
    palette_size: int,
    fine_buckets: bool,
) -> float:
    if not supports_polish and not requires_palette:
        return _assert_onnx_close(session, {"input": sample.numpy()}, wrapper(sample).numpy())

    pal = (
        _build_sample_palette(
            sample,
            palette_version=palette_version,
            palette_size=palette_size,
            fine_buckets=fine_buckets,
        )
        if requires_palette
        else None
    )
    base_feeds: dict[str, np.ndarray] = {"input": sample.numpy()}
    if pal is not None:
        base_feeds["palette"] = pal.numpy()

    def_t = torch.full((1, 1, 1, 1), float(default_polish), dtype=torch.float32)
    exp_def = wrapper(sample, pal, def_t).numpy() if pal is not None else wrapper(sample, def_t).numpy()
    max_error = _assert_onnx_close(session, base_feeds, exp_def)

    for s_val in (0.0, 0.5, 1.0):
        p_t = torch.full((1, 1, 1, 1), s_val, dtype=torch.float32)
        exp = wrapper(sample, pal, p_t).numpy() if pal is not None else wrapper(sample, p_t).numpy()
        err = _assert_onnx_close(session, {**base_feeds, "polish": p_t.numpy()}, exp)
        max_error = max(max_error, err)
    return max_error


def _verify_onnx_parity(
    wrapper: torch.nn.Module,
    path: Path,
    sample_input: torch.Tensor,
    *,
    supports_polish: bool = False,
    default_polish: float = 1.0,
    requires_palette: bool = False,
    palette_version: int = 1,
    palette_size: int = 48,
    fine_buckets: bool = True,
) -> float:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    max_error = 0.0
    try:
        n = sample_input.shape[-1]
        grad = (
            torch.linspace(0.0, 1.0, n, dtype=torch.float32)
            .view(1, 1, 1, n)
            .expand(1, 3, n, n)
            .clone()
        )
        samples = (
            sample_input,
            torch.zeros_like(sample_input),
            torch.ones_like(sample_input),
            grad,
            torch.rand_like(sample_input),
        )
        for sample in samples:
            err = _verify_sample_parity(
                wrapper,
                session,
                sample,
                supports_polish=supports_polish,
                default_polish=default_polish,
                requires_palette=requires_palette,
                palette_version=palette_version,
                palette_size=palette_size,
                fine_buckets=fine_buckets,
            )
            max_error = max(max_error, err)
    finally:
        del session
    return max_error


def export_checkpoint(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    config_path: Path | None = None,
    model_name: str | None = None,
    base_channels: int | None = None,
    num_blocks: int | None = None,
    input_size: int | None = None,
    target_size: int | None = None,
    epochs_completed: int | None = None,
) -> dict[str, Any]:
    """Export a checkpoint or weights.pth into WebGPU-ready ONNX, safetensors, and config.json."""
    checkpoint = load_checkpoint(checkpoint_path)
    model_config, n, t = _resolve_model_spec(
        checkpoint,
        config_path,
        model_name=model_name,
        base_channels=base_channels,
        num_blocks=num_blocks,
        input_size=input_size,
        target_size=target_size,
    )
    if model_config.head_type != "rgb" or model_config.in_channels != 3 or model_config.out_channels != 3:
        raise ValueError("The browser preview supports RGB restoration models only")
    if not 0 < t <= n <= 128:
        raise ValueError("Unsupported tile sizes")

    model = build_model(model_config)
    model.load_state_dict(_extract_state_dict(checkpoint), strict=True)
    epoch = checkpoint.get("epoch")
    del checkpoint
    model.eval()

    is_palette_refiner = isinstance(model, PaletteRefinerCNN)
    supports_polish = bool(getattr(model, "supports_polish_strength", False))
    default_polish = float(getattr(model, "default_polish_strength", 1.0))
    palette_version = int(getattr(model, "_palette_version", 1)) if is_palette_refiner else 0
    palette_channels = int(getattr(model, "palette_channels", 3)) if is_palette_refiner else 0
    palette_size = (
        32
        if is_palette_refiner and getattr(model, "_legacy_v1_mode", False)
        else int(getattr(model, "palette_size", 48))
    )
    fine_buckets = bool(is_palette_refiner and not getattr(model, "_legacy_v1_mode", False))
    palette_mode = (
        "global_exact_v2"
        if palette_version >= 2
        else ("local_bucket_v1" if fine_buckets else "local_bucket_v0")
    )

    wrapper: torch.nn.Module
    if is_palette_refiner:
        wrapper = PaletteRefinerCenterCrop(model, t).eval()
    elif supports_polish:
        wrapper = PolishedCenterCropModel(model, t).eval()
    else:
        wrapper = CenterCropModel(model, t).eval()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    sample_x = torch.rand(1, 3, n, n)
    sample_polish = torch.full((1, 1, 1, 1), default_polish, dtype=torch.float32)
    output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_dir) as tmp_str:
        tmp = Path(tmp_str)
        onnx_path = tmp / "model.onnx"
        with torch.no_grad():
            if is_palette_refiner:
                sample_palette = _build_sample_palette(
                    sample_x,
                    palette_version=palette_version,
                    palette_size=palette_size,
                    fine_buckets=fine_buckets,
                )
                torch.onnx.export(
                    wrapper,
                    (sample_x, sample_palette, sample_polish),
                    str(onnx_path),
                    input_names=["input", "palette", "polish"],
                    output_names=["output"],
                    opset_version=17,
                    dynamo=False,
                )
                _attach_default_polish_initializer(onnx_path, default_polish=default_polish)
            elif supports_polish:
                torch.onnx.export(
                    wrapper,
                    (sample_x, sample_polish),
                    str(onnx_path),
                    input_names=["input", "polish"],
                    output_names=["output"],
                    opset_version=17,
                    dynamo=False,
                )
                _attach_default_polish_initializer(onnx_path, default_polish=default_polish)
            else:
                torch.onnx.export(
                    wrapper,
                    sample_x,
                    str(onnx_path),
                    input_names=["input"],
                    output_names=["output"],
                    opset_version=17,
                    dynamo=False,
                )
            rewritten = bound_concat_inputs(onnx_path)
            webgpu_report = validate_webgpu_graph(onnx_path)
            observed_max_concat = int(webgpu_report["max_concat_inputs"])
            max_error = _verify_onnx_parity(
                wrapper,
                onnx_path,
                sample_x,
                supports_polish=supports_polish,
                default_polish=default_polish,
                requires_palette=is_palette_refiner,
                palette_version=palette_version,
                palette_size=palette_size,
                fine_buckets=fine_buckets,
            )

        save_file(
            {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()},
            str(tmp / "model.safetensors"),
        )
        resolved_epochs = (
            epochs_completed
            if epochs_completed is not None
            else (epoch + 1 if isinstance(epoch, int) else None)
        )
        config = {
            "model": asdict(model_config),
            "input_size": n,
            "target_size": t,
            "epoch": epoch
            if isinstance(epoch, int)
            else (resolved_epochs - 1 if isinstance(resolved_epochs, int) else None),
            "epochs_completed": resolved_epochs,
            "supports_polish": supports_polish,
            **({"default_polish": default_polish} if supports_polish else {}),
            "requires_palette": is_palette_refiner,
            **(
                {
                    "palette_size": palette_size,
                    "palette_channels": palette_channels,
                    "palette_mode": palette_mode,
                    "palette_fine_buckets": fine_buckets,
                }
                if is_palette_refiner
                else {}
            ),
            "onnx_opset": 17,
            "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
            "webgpu_max_concat_inputs": observed_max_concat,
            "webgpu_graph_rewritten": rewritten,
            "forbidden_webgpu_ops": webgpu_report["forbidden_ops"],
            "synthetic_cpu_check_max_abs_error": max_error,
        }
        (tmp / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for name in ("model.onnx", "model.safetensors", "config.json"):
            (tmp / name).replace(output_dir / name)
    return config


def build_cascade_config(
    pass1_config: dict[str, Any],
    pass2_config: dict[str, Any],
    *,
    cascade_id: str = "stage7-plus-stage81-pass2",
    display_name: str = "Stage 7 → Stage 8.1 Two-Pass Cascade",
    pass1_file: str = "model_pass1.onnx",
    pass2_file: str = "model_pass2.onnx",
    pass1_safetensors: str = "model_pass1.safetensors",
    pass2_safetensors: str = "model_pass2.safetensors",
    pass1_label: str = "stage7-attractor-gated128x16",
    pass2_label: str = "stage81-pass2-refiner64x8",
) -> dict[str, Any]:
    """Assemble the canonical two-pass cascade config.json consumed by the browser Space."""
    for idx, cfg in enumerate((pass1_config, pass2_config), start=1):
        if not cfg.get("onnx_sha256"):
            raise ValueError(f"Pass {idx} config is missing onnx_sha256")
        if int(cfg.get("input_size", 0)) < int(cfg.get("target_size", 0)):
            raise ValueError(f"Pass {idx} has invalid tile geometry")

    return {
        "schema_version": 2,
        "pipeline": "two_pass_cascade",
        "cascade_id": cascade_id,
        "display_name": display_name,
        "model": {
            "name": cascade_id,
            "pass1": pass1_config["model"],
            "pass2": pass2_config["model"],
        },
        "input_size": int(pass1_config["input_size"]),
        "target_size": int(pass1_config["target_size"]),
        "default_polish": float(pass1_config.get("default_polish", 1.0)),
        "passes": [
            {
                "id": "pass1",
                "label": pass1_label,
                "onnx_file": pass1_file,
                "safetensors_file": pass1_safetensors,
                "onnx_sha256": pass1_config["onnx_sha256"],
                "model": pass1_config["model"],
                "input_size": int(pass1_config["input_size"]),
                "target_size": int(pass1_config["target_size"]),
                "epochs_completed": pass1_config.get("epochs_completed"),
                "supports_polish": bool(pass1_config.get("supports_polish", False)),
                "default_polish": float(pass1_config.get("default_polish", 1.0)),
                "requires_palette": bool(pass1_config.get("requires_palette", False)),
                "onnx_opset": int(pass1_config.get("onnx_opset", 17)),
                "webgpu_max_concat_inputs": int(pass1_config.get("webgpu_max_concat_inputs", 0)),
                "synthetic_cpu_check_max_abs_error": float(
                    pass1_config["synthetic_cpu_check_max_abs_error"]
                ),
            },
            {
                "id": "pass2",
                "label": pass2_label,
                "onnx_file": pass2_file,
                "safetensors_file": pass2_safetensors,
                "onnx_sha256": pass2_config["onnx_sha256"],
                "model": pass2_config["model"],
                "input_size": int(pass2_config["input_size"]),
                "target_size": int(pass2_config["target_size"]),
                "epochs_completed": pass2_config.get("epochs_completed"),
                "supports_polish": bool(pass2_config.get("supports_polish", False)),
                "default_polish": float(pass2_config.get("default_polish", 1.0)),
                "requires_palette": bool(pass2_config.get("requires_palette", True)),
                "palette_size": int(pass2_config.get("palette_size", 48)),
                "palette_channels": int(pass2_config.get("palette_channels", 3)),
                "palette_mode": str(pass2_config.get("palette_mode", "local_bucket_v1")),
                "palette_fine_buckets": bool(pass2_config.get("palette_fine_buckets", True)),
                "onnx_opset": int(pass2_config.get("onnx_opset", 17)),
                "webgpu_max_concat_inputs": int(pass2_config.get("webgpu_max_concat_inputs", 0)),
                "synthetic_cpu_check_max_abs_error": float(
                    pass2_config["synthetic_cpu_check_max_abs_error"]
                ),
            },
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, help="Only necessary for a checkpoint without saved configuration"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        help="Explicit architecture name when exporting weights.pth without config",
    )
    parser.add_argument("--base-channels", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=16)
    parser.add_argument("--input-size", type=int, default=64)
    parser.add_argument("--target-size", type=int, default=16)
    parser.add_argument(
        "--epochs-completed",
        type=int,
        help="Optional completed epoch count for weights.pth exports",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = export_checkpoint(
        args.checkpoint,
        args.output,
        config_path=args.config,
        model_name=args.model_name,
        base_channels=args.base_channels,
        num_blocks=args.num_blocks,
        input_size=args.input_size,
        target_size=args.target_size,
        epochs_completed=args.epochs_completed,
    )
    print(json.dumps(config, indent=2))
    print("Export complete; synthetic PyTorch / ONNX CPU checks passed:", args.output)


if __name__ == "__main__":
    main()
