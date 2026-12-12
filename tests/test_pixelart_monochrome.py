"""Public CLI and v2 compatibility of the optional 1-bit color controls."""

import base64
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from pixelarter import cli
from pixelarter.formats.binary import decode, encode
from pixelarter.formats.pixelart import load_pixelart, save_pixelart
from pixelarter.formats.png import import_from_png
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.palette.monochrome import (
    BW,
    PRESETS,
    SCHEMES_KEY,
    from_raster,
    ink_paper,
    recolor,
    saved_schemes,
)
from pixelarter.view.render import render_preview


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["pixelarter", *map(str, args)])
    cli.main()


@pytest.fixture
def art():
    return PixelArtImage(
        3,
        2,
        "builtin",
        "mono-v1",
        None,
        None,
        np.array([[1, 0, 1], [0, 0, 1]]),
        {"artist": "ДОК"},
        4,
    )


@pytest.mark.parametrize("compression", ["none", "zlib", "auto"])
def test_only_rgb_table_changes_size(art, compression):
    original = encode(art, compression)
    assert original[7] == 1 and original[18:20] == b"\x03\x00"
    amber = recolor(art, scheme="amber")
    assert amber.indices is art.indices and amber.pixel_size == 4
    assert ink_paper(art) == BW and art.metadata == {"artist": "ДОК"}
    tinted = encode(amber, compression)
    assert len(tinted) == len(original) + 6
    assert tinted[7] == 1 and tinted[18:20] == b"\x00\x00"
    assert tinted[28:34] == bytes.fromhex("180c00ffb000")
    assert tinted[34:-4] == original[28:-4]  # Identical metadata and packed stream.
    assert encode(recolor(decode(tinted), scheme="bw"), compression) == original


def test_overrides_transparency_and_named_schemes(art):
    a = recolor(art, add_schemes=[("Ночь", "102030", "#FFFFFF"), ("Cut", "transparent", "ffeeaa")])
    assert a.metadata["artist"] == "ДОК" and SCHEMES_KEY not in art.metadata
    assert a.palette_id == "mono-v1" and a.indices is art.indices
    copy = decode(encode(a))
    assert saved_schemes(copy)["Ночь"] == ("#102030", "#ffffff")
    assert ink_paper(recolor(copy, scheme="Ночь", ink="AA5566")) == ("#102030", "#aa5566")
    stencil = recolor(copy, scheme="Cut")
    assert stencil.transparent_index == 0
    assert ink_paper(recolor(stencil, ink="#010203")) == ("transparent", "#010203")
    assert recolor(stencil, paper="ccabba").transparent_index is None
    assert recolor(art, ink="transparent").transparent_index == 1
    assert ink_paper(recolor(copy, scheme="bw")) == BW
    assert ink_paper(recolor(copy, scheme="stencil")) == PRESETS["stencil"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"paper": "transparent", "ink": "transparent"},
        {"scheme": "missing"},
        {"ink": "#fff"},
        {"paper": ""},
        {"ink": 123},
        {"add_schemes": [("amber", "#101010", "ffffff")]},
        {"add_schemes": [(" ", "111111", "222222")]},
        {"add_schemes": [("A", "111111", "222222")] * 2},
    ],
)
def test_reject_invalid_overrides(art, kwargs):
    with pytest.raises(ValueError):
        recolor(art, **kwargs)
    assert SCHEMES_KEY not in art.metadata


def test_malformed_optional_extension_does_not_break_ordinary_read(art):
    art.metadata[SCHEMES_KEY] = {"red": [1, 2]}
    decoded = decode(encode(art))
    assert ink_paper(decoded) == BW
    assert ink_paper(recolor(decoded, scheme="green")) == PRESETS["green"]
    with pytest.raises(ValueError):
        saved_schemes(decoded)
    with pytest.raises(ValueError):
        recolor(decoded, add_schemes=[("red", "#111111", "#222222")])


def test_v1_roles_are_never_reordered(tmp_path, monkeypatch):
    v1 = tmp_path / "old.pixelart"
    v1.write_text(
        json.dumps(
            {
                "format": "pixelart",
                "version": 1,
                "encoding": "rows",
                "width": 2,
                "height": 1,
                "palette_mode": "embedded",
                "palette": ["#FFFFFF", "#000000"],
                "rows": [[1, 0]],
                "metadata": {"tag": "old"},
            }
        )
    )
    dest = tmp_path / "new.pixelart"
    run(monkeypatch, "convert", v1, "-o", dest, "--ink", "FF8800")
    saved = load_pixelart(dest)
    assert ink_paper(saved) == ("#ffffff", "#ff8800")
    assert saved.metadata == {"tag": "old"} and saved.indices.tolist() == [[1, 0]]


def test_import_roles_independent_of_scan_order_and_hidden_rgb(tmp_path):
    white = (255, 255, 255, 255)
    black = (0, 0, 0, 255)
    source = tmp_path / "two.png"
    raster = Image.new("RGBA", (3, 1))
    raster.putdata([white, black, white])
    raster.save(source)
    assert import_from_png(source).indices.tolist() == [[0, 1, 0]]  # existing default
    mono = import_from_png(source, monochrome=True)
    assert mono.indices.tolist() == [[1, 0, 1]] and mono.palette_id == "mono-v1"
    for color, slot in [(white, 1), (black, 0)]:
        assert from_raster(Image.new("RGBA", (1, 1), color)).indices.item() == slot
    raster.putdata([black, (5, 3, 7, 0), (1, 2, 3, 0)])
    silhouette = from_raster(raster)
    assert silhouette.indices.tolist() == [[1, 0, 0]]
    assert ink_paper(silhouette) == ("transparent", "#000000")
    assert from_raster(Image.new("RGB", (1, 1), "#aa5522")).indices.item() == 1
    raster.putdata([(255, 100, 50, 255), black, black])
    duo = from_raster(raster)
    np.testing.assert_array_equal(render_preview(duo, 1), raster)
    with pytest.raises(ValueError, match="outside"):
        from_raster(raster, "mono-v1")
    raster.putdata([black, white, (1, 2, 3, 0)])
    with pytest.raises(ValueError, match="two colors"):
        from_raster(raster)
    with pytest.raises(ValueError, match="partial alpha"):
        from_raster(Image.new("RGBA", (1, 1), (0, 0, 0, 128)))


def test_import_convert_and_temporary_exports(art, tmp_path, monkeypatch, capsys):
    src, first, dest = (tmp_path / name for name in ("x.png", "bw.pixelart", "out.pixelart"))
    render_preview(art, 1).save(src)
    run(monkeypatch, "import-png", "-i", src, "-o", first, "--mono", "--pixel-size", "4")
    assert load_pixelart(first).palette_id == "mono-v1"
    run(
        monkeypatch,
        "convert",
        first,
        "-o",
        dest,
        "--scheme",
        "green",
        "--add-scheme",
        "Ice",
        "010203",
        "#aaccee",
        "--add-scheme",
        "B",
        "transparent",
        "112233",
    )
    before = dest.read_bytes()
    assert ink_paper(load_pixelart(dest)) == PRESETS["green"]
    run(monkeypatch, "inspect", dest)
    assert "Ice  #010203  #aaccee" in capsys.readouterr().out
    run(monkeypatch, "palettes", "--schemes")
    assert "stencil" in capsys.readouterr().out
    out = tmp_path / "out.png"
    run(monkeypatch, "export-png", "-i", dest, "-o", out, "--scheme", "Ice", "--ink", "ffaa00")
    with Image.open(out) as image:
        assert image.size == (12, 8)
        assert image.getpixel((0, 0)) == (255, 170, 0, 255)
        assert image.getpixel((4, 0)) == (1, 2, 3, 255)
    run(monkeypatch, "preview-sidecar", dest, "--scheme", "B", "--scale", "1")
    with Image.open(tmp_path / "out.preview.png") as image:
        assert image.size == (3, 2)
        assert image.getpixel((0, 0)) == (17, 34, 51, 255)
        assert image.getpixel((1, 0))[3] == 0
    with pytest.raises(SystemExit):
        run(monkeypatch, "export-png", "-i", dest, "-o", dest, "--ink", "ee00ff")
    assert dest.read_bytes() == before


def test_no_silent_quantization(tmp_path, monkeypatch):
    many = PixelArtImage(2, 1, "builtin", "pxa-16-v1", None, None, np.array([[0, 1]]))
    src, dest = tmp_path / "many.pixelart", tmp_path / "x.pixelart"
    save_pixelart(many, src)
    with pytest.raises(SystemExit, match="exactly two"):
        run(monkeypatch, "convert", src, "-o", dest, "--scheme", "amber")
    assert not dest.exists()


def test_ingest_and_restore(art, tmp_path, monkeypatch):
    src, dest = tmp_path / "in.png", tmp_path / "out.pixelart"
    render_preview(art, 1).save(src)
    run(monkeypatch, "ingest-png", src, "-o", dest, "--scheme", "green", "--force")
    ingested = load_pixelart(dest)
    assert "ingest_report" in ingested.metadata and ink_paper(ingested) == PRESETS["green"]
    monkeypatch.setattr(
        "pixelarter.evaluation.load_rgb_predictor",
        lambda *_: (lambda image: image, {"checkpoint_sha256": "test"}),
    )
    args = ("restore", src, "--checkpoint", "test.pt", "--config", "test.yml", "--scheme", "paper")
    run(monkeypatch, *args, "-o", dest)
    restored = load_pixelart(dest)
    assert ink_paper(restored) == PRESETS["paper"]
    np.testing.assert_array_equal(restored.indices, art.indices)
    with pytest.raises(SystemExit, match="--colors"):
        run(monkeypatch, *args, "-o", dest, "--colors", "4")
    with pytest.raises(SystemExit, match="--add-scheme"):
        run(monkeypatch, *args, "-o", tmp_path / "x.png", "--add-scheme", "a", "010203", "040506")


def test_restore_tints_a_dark_silhouette(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "pixelarter.evaluation.load_rgb_predictor",
        lambda *_: (lambda image: image, {"checkpoint_sha256": "test"}),
    )
    src, dest = tmp_path / "in.png", tmp_path / "out.png"
    image = Image.new("RGBA", (2, 1))
    image.putpixel((1, 0), (0, 0, 0, 255))
    image.save(src)
    run(
        monkeypatch,
        "restore",
        src,
        "-o",
        dest,
        "--checkpoint",
        "x.pt",
        "--config",
        "x.yml",
        "--ink",
        "00bb44",
    )
    with Image.open(dest) as result:
        rgba = result.convert("RGBA")
        assert rgba.getpixel((0, 0))[3] == 0
        assert rgba.getpixel((1, 0)) == (0, 187, 68, 255)


def test_portable_preview_only_includes_display_data(art, monkeypatch, tmp_path):
    name = "Зима </script><script>alert(1)</script>"
    src, dest = tmp_path / "test.pixelart", tmp_path / "out.html"
    art.metadata["private"] = "do-not-share"
    save_pixelart(recolor(art, add_schemes=[(name, "001122", "334455")]), src)
    run(monkeypatch, "preview", src, "-o", dest, "--scheme", "amber", "--scale", "3")
    document = dest.read_text(encoding="utf-8")
    assert "do-not-share" not in document and "<script>alert" not in document
    data = json.loads(document.split('id="work">')[1].split("</script>")[0])
    assert data["saved"] == [[name, ["#001122", "#334455"]]]
    assert data["active"] == list(PRESETS["amber"]) and data["scale"] == 3
    assert base64.b64decode(data["mask"]) == bytes([0b10100100])
    with pytest.raises(SystemExit):
        run(monkeypatch, "preview", src, "-o", dest, "--grid")
    assert dest.read_text(encoding="utf-8") == document


def test_interactive_preview_in_chrome(art, tmp_path):
    """Run where a headless browser is installed, including the Ubuntu CI runner."""
    from pixelarter.view.ink_paper import ink_paper_html

    chrome = shutil.which("google-chrome")
    if not chrome:
        pytest.skip("Google Chrome is unavailable")
    sample = recolor(art, add_schemes=[("Test", "012345", "abcdef")])
    # Read pixels directly, independently of font rendering or display DPI.
    check = """
    <script>
    const view = document.querySelector("canvas");
    const read = () => Array.from(view.getContext("2d").getImageData(0,0,1,1).data).join(",");
    const result = [read(), view.width];
    document.querySelector("#saved button:last-child").click();
    result.push(read());
    document.querySelector("#swap").click();
    result.push(read());
    document.querySelector("#more").click();
    result.push(view.width);
    document.querySelector("#presets button:last-child").click();
    result.push(read(), view.getContext("2d").getImageData(5,0,1,1).data[3]);
    document.title = result.join("/");
    </script>
    """
    page = tmp_path / "test.html"
    page.write_text(ink_paper_html(sample).replace("</html>", check + "</html>"), encoding="utf-8")
    proc = subprocess.run(
        [
            chrome,
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--dump-dom",
            page.as_uri(),
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert (
        b"<title>255,255,255,255/12/171,205,239,255/1,35,69,255/15/255,255,255,255/0</title>"
        in proc.stdout
    )
