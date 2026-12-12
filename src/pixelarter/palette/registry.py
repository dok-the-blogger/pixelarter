"""Stable v2 numeric codes and the v1 string IDs. See docs/pixelart_format.md for sources."""

from typing import NamedTuple


class Palette(NamedTuple):
    code: int
    key: str
    name: str
    colors: tuple[str, ...]


# Never renumber a code or change its color order. Allocate a fresh code for a variant.
PALETTES = (
    Palette(1, "pxa-16-v1", "DawnBringer 16", (
        "#140c1c", "#442434", "#30346d", "#4e4a4e", "#854c30", "#346524", "#d04648", "#757161",
        "#597dce", "#d27d2c", "#8595a1", "#6daa2c", "#d2aa99", "#6dc2ca", "#dad45e", "#deeed6",
    )),
    Palette(2, "pxa-32-v1", "DawnBringer 32", (
        "#000000", "#222034", "#45283c", "#663931", "#8f563b", "#df7126", "#d9a066", "#eec39a",
        "#fbf236", "#99e550", "#6abe30", "#37946e", "#4b692f", "#524b24", "#323c39", "#3f3f74",
        "#306082", "#5b6ee1", "#639bff", "#5fcde4", "#cbdbfc", "#ffffff", "#9badb7", "#847e87",
        "#696a6a", "#595652", "#76428a", "#ac3232", "#d95763", "#d77bba", "#8f974a", "#8a6f30",
    )),
    Palette(3, "mono-v1", "Black and white", (
        "#000000", "#ffffff",
    )),
    Palette(4, "gb-bgb-v1", "Game Boy (BGB)", (
        "#081820", "#346856", "#88c070", "#e0f8d0",
    )),
    Palette(5, "zx-spectrum-v1", "ZX Spectrum (D8/FF)", (
        "#000000", "#0000d8", "#0000ff", "#d80000", "#ff0000", "#d800d8", "#ff00ff", "#00d800",
        "#00ff00", "#00d8d8", "#00ffff", "#d8d800", "#ffff00", "#d8d8d8", "#ffffff",
    )),
    Palette(6, "msx-v1", "MSX", (
        "#000000", "#cacaca", "#ffffff", "#b75e51", "#d96459", "#fe877c", "#cac15e", "#ddce85",
        "#3ca042", "#40b64a", "#73ce7c", "#5955df", "#7e75f0", "#64daee", "#b565b3",
    )),
    Palette(7, "c64-v1", "Commodore 64", (
        "#000000", "#626262", "#898989", "#adadad", "#ffffff", "#9f4e44", "#cb7e75", "#6d5412",
        "#a1683c", "#c9d487", "#9ae29b", "#5cab5e", "#6abfc6", "#887ecb", "#50459b", "#a057a3",
    )),
    Palette(8, "pico-8-v1", "PICO-8", (
        "#000000", "#1d2b53", "#7e2553", "#008751", "#ab5236", "#5f574f", "#c2c3c7", "#fff1e8",
        "#ff004d", "#ffa300", "#ffec27", "#00e436", "#29adff", "#83769c", "#ff77a8", "#ffccaa",
    )),
    Palette(9, "sweetie-16-v1", "Sweetie 16 (GrafxKid)", (
        "#1a1c2c", "#5d275d", "#b13e53", "#ef7d57", "#ffcd75", "#a7f070", "#38b764", "#257179",
        "#29366f", "#3b5dc9", "#41a6f6", "#73eff7", "#f4f4f4", "#94b0c2", "#566c86", "#333c57",
    )),
    Palette(10, "endesga-32-v1", "ENDESGA 32", (
        "#be4a2f", "#d77643", "#ead4aa", "#e4a672", "#b86f50", "#733e39", "#3e2731", "#a22633",
        "#e43b44", "#f77622", "#feae34", "#fee761", "#63c74d", "#3e8948", "#265c42", "#193c3e",
        "#124e89", "#0099db", "#2ce8f5", "#ffffff", "#c0cbdc", "#8b9bb4", "#5a6988", "#3a4466",
        "#262b44", "#181425", "#ff0044", "#68386c", "#b55088", "#f6757a", "#e8b796", "#c28569",
    )),
    Palette(11, "aap-64-v1", "AAP-64 (Adigun A. Polack)", (
        "#060608", "#141013", "#3b1725", "#73172d", "#b4202a", "#df3e23", "#fa6a0a", "#f9a31b",
        "#ffd541", "#fffc40", "#d6f264", "#9cdb43", "#59c135", "#14a02e", "#1a7a3e", "#24523b",
        "#122020", "#143464", "#285cc4", "#249fde", "#20d6c7", "#a6fcdb", "#ffffff", "#fef3c0",
        "#fad6b8", "#f5a097", "#e86a73", "#bc4a9b", "#793a80", "#403353", "#242234", "#221c1a",
        "#322b28", "#71413b", "#bb7547", "#dba463", "#f4d29c", "#dae0ea", "#b3b9d1", "#8b93af",
        "#6d758d", "#4a5462", "#333941", "#422433", "#5b3138", "#8e5252", "#ba756a", "#e9b5a3",
        "#e3e6ff", "#b9bffb", "#849be4", "#588dbe", "#477d85", "#23674e", "#328464", "#5daf8d",
        "#92dcba", "#cdf7e2", "#e4d2aa", "#c7b08b", "#a08662", "#796755", "#5a4e44", "#423934",
    )),
)

_BY_CODE = {p.code: p for p in PALETTES}
_BY_KEY = {p.key: p for p in PALETTES}


def builtin_palette(identifier: int | str) -> Palette:
    palette = _BY_CODE.get(identifier) if type(identifier) is int else _BY_KEY.get(identifier)
    if palette is None:
        raise ValueError(f"Unknown builtin palette ID: {identifier!r}. Available: {list(_BY_KEY)}")
    return palette


def get_builtin_palette(palette_id: str) -> list[str]:
    return list(builtin_palette(palette_id).colors)


def is_builtin_palette(palette_id: str) -> bool:
    return palette_id in _BY_KEY


# Historical Python names.
DB16 = get_builtin_palette("pxa-16-v1")
DB32 = get_builtin_palette("pxa-32-v1")
