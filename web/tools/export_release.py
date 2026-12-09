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
from webgpu_graph import MAX_CONCAT_INPUTS, bound_concat_inputs, max_concat_inputs

from pixelarter.config import ModelConfig, load_config
from pixelarter.inference.checkpoint import load_checkpoint
from pixelarter.models.factory import build_model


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
    """Wrap a Stage 6 controllable network with explicit `polish` strength tensor [1, 1, 1, 1]."""

    def __init__(self, model: torch.nn.Module, target_size: int) -> None:
        super().__init__()
        self.model = model
        self.target_size = target_size

    def forward(self, x: torch.Tensor, polish: torch.Tensor) -> torch.Tensor:
        y = self.model(x, polish_strength=polish)
        top = (y.shape[-2] - self.target_size) // 2
        left = (y.shape[-1] - self.target_size) // 2
        return y[:, :, top : top + self.target_size, left : left + self.target_size].clamp(0, 1)


def _attach_default_polish_initializer(path: Path, default_polish: float = 1.0) -> None:
    """Attach a default [1, 1, 1, 1] initializer for `polish` so 1-input callers stay compatible."""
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


def _verify_onnx_parity(
    wrapper: torch.nn.Module,
    path: Path,
    sample_input: torch.Tensor,
    *,
    supports_polish: bool = False,
    default_polish: float = 1.0,
) -> float:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    max_error = 0.0
    try:
        samples = (
            sample_input,
            torch.zeros_like(sample_input),
            torch.ones_like(sample_input),
            torch.rand_like(sample_input),
        )
        for sample in samples:
            if supports_polish:
                # 1. Verify legacy single-input call uses default_polish initializer.
                def_t = torch.full((1, 1, 1, 1), float(default_polish), dtype=torch.float32)
                exp_default = wrapper(sample, def_t).numpy()
                act_default = session.run(["output"], {"input": sample.numpy()})[0]
                if not np.isfinite(act_default).all():
                    raise ValueError("ONNX produced nonfinite values")
                np.testing.assert_allclose(act_default, exp_default, rtol=1e-4, atol=1e-5)
                max_error = max(max_error, float(np.max(np.abs(act_default - exp_default))))

                # 2. Verify explicit dynamic polish values across 0.0, 0.5, 1.0.
                for s_val in (0.0, 0.5, 1.0):
                    p_t = torch.full((1, 1, 1, 1), s_val, dtype=torch.float32)
                    expected = wrapper(sample, p_t).numpy()
                    actual = session.run(
                        ["output"], {"input": sample.numpy(), "polish": p_t.numpy()}
                    )[0]
                    if not np.isfinite(actual).all():
                        raise ValueError("ONNX produced nonfinite values")
                    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
                    max_error = max(max_error, float(np.max(np.abs(actual - expected))))
            else:
                expected = wrapper(sample).numpy()
                actual = session.run(["output"], {"input": sample.numpy()})[0]
                if not np.isfinite(actual).all():
                    raise ValueError("ONNX produced nonfinite values")
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
                max_error = max(max_error, float(np.max(np.abs(actual - expected))))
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

    supports_polish = bool(getattr(model, "supports_polish_strength", False))
    default_polish = float(getattr(model, "default_polish_strength", 1.0))
    wrapper: torch.nn.Module = (
        PolishedCenterCropModel(model, t).eval() if supports_polish else CenterCropModel(model, t).eval()
    )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    sample_x = torch.rand(1, 3, n, n)
    sample_polish = torch.full((1, 1, 1, 1), default_polish, dtype=torch.float32)
    output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_dir) as tmp_str:
        tmp = Path(tmp_str)
        onnx_path = tmp / "model.onnx"
        with torch.no_grad():
            if supports_polish:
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
            observed_max_concat = max_concat_inputs(onnx_path)
            if observed_max_concat > MAX_CONCAT_INPUTS:
                raise ValueError(
                    f"ONNX Concat arity {observed_max_concat} exceeds WebGPU limit {MAX_CONCAT_INPUTS}"
                )
            max_error = _verify_onnx_parity(
                wrapper,
                onnx_path,
                sample_x,
                supports_polish=supports_polish,
                default_polish=default_polish,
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
            "onnx_opset": 17,
            "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
            "webgpu_max_concat_inputs": observed_max_concat,
            "webgpu_graph_rewritten": rewritten,
            "synthetic_cpu_check_max_abs_error": max_error,
        }
        (tmp / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for name in ("model.onnx", "model.safetensors", "config.json"):
            (tmp / name).replace(output_dir / name)
    return config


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
