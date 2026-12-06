"""Standalone comparison gallery for a variable number of Pixelarter checkpoints."""

import base64
import io
import json
from pathlib import Path

from PIL import Image


def png(raster):
    stream = io.BytesIO()
    Image.fromarray(raster).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def make_cards(works):
    return [
        {
            "id": info["id"],
            "title": info["title"],
            "artist": info["artist"],
            "truth": png(rgba),
            "cases": {case: {"input": png(rgb), "models": []} for case, rgb in inputs.items()},
        }
        for info, rgba, _, _, inputs in works
    ]


def write_gallery(path, cards, rows):
    # Keep all data inside a JSON element; IDs, labels and artist credits are rendered as text.
    data = json.dumps({"works": cards, "models": rows}, ensure_ascii=False, separators=(",", ":"))
    page = Path(__file__).with_name("pixelarter-comparison.html").read_text(encoding="utf-8")
    path.write_text(
        page.replace("__PIXELARTER_DATA__", data.replace("<", "\\u003c")), encoding="utf-8"
    )
