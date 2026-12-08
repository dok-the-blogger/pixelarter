"""Export a trusted local Pixelarter checkpoint without publishing training state."""
import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
import onnxruntime as ort
from safetensors.torch import save_file
from pixelarter.config import ModelConfig, load_config
from pixelarter.inference.checkpoint import load_checkpoint
from pixelarter.models.factory import build_model
from webgpu_graph import bound_concat_inputs

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, help="Only necessary for a checkpoint without saved configuration")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    checkpoint = load_checkpoint(a.checkpoint)
    saved = checkpoint.get("config")
    if is_dataclass(saved):
        saved = asdict(saved)
    if isinstance(saved, dict) and "model" in saved and "dataset" in saved:
        model_config = ModelConfig(**saved["model"])
        n, t = saved["dataset"]["input_size"], saved["dataset"]["target_size"]
        if a.config:
            cfg = load_config(str(a.config))
            if cfg.model != model_config or (cfg.dataset.input_size, cfg.dataset.target_size) != (n, t):
                raise ValueError("Explicit config does not match the checkpoint")
    elif a.config:
        cfg = load_config(str(a.config))
        model_config = cfg.model
        n, t = cfg.dataset.input_size, cfg.dataset.target_size
    else:
        raise ValueError("Checkpoint has no saved configuration; provide --config")
    if model_config.head_type != "rgb" or model_config.in_channels != 3 or model_config.out_channels != 3:
        raise ValueError("The browser preview supports RGB restoration models only")
    if not 0 < t <= n <= 128:
        raise ValueError("Unsupported tile sizes")
    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    epoch = checkpoint.get("epoch")
    del checkpoint
    model.eval()

    class Center(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, x):
            y = self.model(x)
            top = (y.shape[-2] - t) // 2
            left = (y.shape[-1] - t) // 2
            return y[:, :, top:top+t, left:left+t].clamp(0, 1)

    wrapper = Center(model).eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    x = torch.rand(1, 3, n, n)
    a.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output) as tmp:
        tmp = Path(tmp)
        path = tmp / "model.onnx"
        with torch.no_grad():
            torch.onnx.export(wrapper, x, str(path), input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
            bound_concat_inputs(path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            s = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            max_error = 0.0
            for sample in (x, torch.zeros_like(x), torch.ones_like(x), torch.rand_like(x)):
                expected = wrapper(sample).numpy()
                actual = s.run(["output"], {"input": sample.numpy()})[0]
                if not np.isfinite(actual).all():
                    raise ValueError("ONNX produced nonfinite values")
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
                max_error = max(max_error, float(np.max(np.abs(actual - expected))))
            del s
        save_file({k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}, str(tmp / "model.safetensors"))
        config = {"model": asdict(model_config), "input_size": n, "target_size": t, "epoch": epoch if isinstance(epoch, int) else None,
                  "epochs_completed": epoch + 1 if isinstance(epoch, int) else None,
                  "onnx_opset": 17, "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "synthetic_cpu_check_max_abs_error": max_error}
        (tmp / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for name in ("model.onnx", "model.safetensors", "config.json"):
            (tmp / name).replace(a.output / name)
    print(json.dumps(config, indent=2))
    print("Export complete; synthetic PyTorch / ONNX CPU checks passed:", a.output)

if __name__ == "__main__":
    main()
