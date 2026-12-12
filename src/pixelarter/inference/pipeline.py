import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image

from pixelarter.inference.grid import DEFAULT_CELL_METHOD, sample_grid
from pixelarter.models.palette_refiner import extract_global_canvas_palette


@torch.inference_mode()
def restore_tiled(
    model, image: Image.Image, input_size: int = 32, target_size: int = 16, device="cpu"
) -> Image.Image:
    """
    Runs non-overlapping tiled inference over the input image.
    Extracts input_size x input_size context, predicts, and writes target_size x target_size central region.
    When `model.uses_global_canvas_palette` is True (Stage 8.2+), extracts global exact-RGB canvas
    histogram peaks once from the full unpadded image and conditions every tile on them.
    """
    if not 0 < target_size <= input_size:
        raise ValueError("Tile sizes must satisfy 0 < target_size <= input_size.")
    model.eval()
    rgb_image = image.convert("RGB")
    infer_full = getattr(model, "infer_full_canvas", None)
    if callable(infer_full):
        out_u8 = infer_full(
            np.asarray(rgb_image, dtype=np.uint8),
            window=input_size,
            target=target_size,
            device=device,
        )
        return Image.fromarray(out_u8, mode="RGB")
    w, h = rgb_image.size
    use_global = bool(getattr(model, "uses_global_canvas_palette", False))
    global_pal = (
        extract_global_canvas_palette(np.asarray(rgb_image, dtype=np.uint8)) if use_global else None
    )

    out_canvas = torch.empty(3, h, w)
    pad_h = (target_size - (h % target_size)) % target_size
    pad_w = (target_size - (w % target_size)) % target_size
    before = (input_size - target_size) // 2
    after = input_size - target_size - before
    # Pillow-backed reflection can repeat across an image smaller than the context margin.
    padded = F.pad(
        rgb_image, [before, before, after + pad_w, after + pad_h], padding_mode="reflect"
    )
    tensor = F.to_tensor(padded).to(device)
    for y in range(0, h, target_size):
        for x in range(0, w, target_size):
            patch = tensor[:, y : y + input_size, x : x + input_size].unsqueeze(0)
            output = model(patch, global_palette=global_pal)[0] if use_global else model(patch)[0]
            top = (output.shape[-2] - target_size) // 2
            left = (output.shape[-1] - target_size) // 2
            nh, nw = min(target_size, h - y), min(target_size, w - x)
            out_canvas[:, y : y + nh, x : x + nw] = output[
                :, top : top + nh, left : left + nw
            ].cpu()
    return F.to_pil_image(out_canvas.clamp(0, 1))


def run_tiled_inference(
    model,
    input_image_path: str,
    output_image_path: str,
    input_size: int = 32,
    target_size: int = 16,
    device="cpu",
    *,
    cell_size: int | None = None,
    cell_method: str = DEFAULT_CELL_METHOD,
):
    with Image.open(input_image_path) as img:
        source = img if cell_size is None else sample_grid(img, cell_size, cell_method)[0]
        out_img = restore_tiled(model, source, input_size, target_size, device)
    out_img.save(output_image_path)
    print(f"Saved restored image to {output_image_path}")
