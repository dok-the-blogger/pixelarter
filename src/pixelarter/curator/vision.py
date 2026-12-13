"""Offline image embedding. The standard PyTorch 1.1 SqueezeNet weights are optional."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from pixelarter.curator.profiles import technique
from pixelarter.lab.registry import sha256_file

WEIGHTS = "squeezenet1_1-b8a52dc0.pth"
WEIGHTS_SHA256 = "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b"


def _pool(image, weights):
    """Torch-only equivalent of torchvision SqueezeNet 1.1 features for the Lab worker."""
    import torch
    import torch.nn.functional as F

    def conv(x, key, **params):
        prefix = "features." + key
        return F.relu(F.conv2d(x, weights[prefix + ".weight"], weights[prefix + ".bias"], **params))

    x = conv(image, "0", stride=2)
    for i in (3, 4, 6, 7, 9, 10, 11, 12):
        if i in {3, 6, 9}:
            x = F.max_pool2d(x, 3, 2, ceil_mode=True)
        y = conv(x, f"{i}.squeeze")
        x = torch.cat((conv(y, f"{i}.expand1x1"), conv(y, f"{i}.expand3x3", padding=1)), 1)
    return x.mean(dim=(2, 3))


def _input(path):
    with Image.open(path) as source:
        canvas = Image.new("RGB", source.size, (112, 112, 112))
        canvas.paste(source, mask=source.getchannel("A"))
    canvas = canvas.resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255


def _encode(folder: Path, ids, checkpoint):
    import torch

    if sha256_file(checkpoint) != WEIGHTS_SHA256:
        raise ValueError("Unexpected SqueezeNet weights")
    cache = folder / "cache" / "vision-v1"
    cache.mkdir(parents=True, exist_ok=True)
    targets = {key: cache / f"{key}.npy" for key in ids}
    missing = [key for key, path in targets.items() if not path.exists()]
    if missing:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        with torch.inference_mode(), threadpool_limits(limits=2):
            for start in range(0, len(missing), 16):
                keys = missing[start : start + 16]
                batch = torch.from_numpy(
                    np.stack([_input(folder / "images" / f"{k}.png") for k in keys])
                )
                mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
                std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
                vectors = _pool((batch - mean) / std, weights).numpy()
                for key, vec in zip(keys, vectors, strict=True):
                    tmp = targets[key].with_suffix(".tmp.npy")
                    np.save(tmp, vec, allow_pickle=False)
                    tmp.replace(targets[key])
    return np.stack([np.load(targets[k], allow_pickle=False) for k in ids])


def features(folder, rows):
    """Return joint descriptors. No automatic model downloads or semantic label guesses."""
    craft = np.array([technique(row["metrics"]) for row in rows], dtype=np.float32)
    appearance = np.array([r["layout"] for r in rows], dtype=np.float32) / 255
    checkpoint = folder / WEIGHTS
    if checkpoint.is_file():
        visual = _encode(folder, [r["id"] for r in rows], checkpoint)
        backend = "SqueezeNet 1.1"
    else:
        visual = appearance
        backend = "RGB 6×6"
    visual /= np.maximum(np.linalg.norm(visual, axis=1, keepdims=True), 1e-8)
    return np.hstack((visual, 1.5 * craft)), backend


def group(features, rows):
    """Fast bounded clustering. Only display occupied groups."""
    k = min(len(rows), 128, max(1, round(math.sqrt(len(rows)))))
    with threadpool_limits(limits=1):
        labels = MiniBatchKMeans(
            n_clusters=k, n_init=3, batch_size=512, random_state=42
        ).fit_predict(features)
    for row, label in zip(rows, labels, strict=True):
        row["cluster"] = int(label) + 1
