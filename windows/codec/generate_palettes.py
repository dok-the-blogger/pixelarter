"""Embed the Python registry in the standalone codec at build time."""

import json
import runpy
import sys
from pathlib import Path


def main(registry: Path, output: Path) -> None:
    palettes = runpy.run_path(str(registry))["_BUILTIN_PALETTES"]
    lines = [
        "// Generated from pixelarter.palette.registry.",
        "namespace pixelart {",
        "inline bool load_builtin(std::string_view id, std::vector<std::uint32_t>& colors) {",
    ]
    for name, palette in palettes.items():
        colors = ", ".join(f"0xff{int(color.removeprefix('#'), 16):06x}u" for color in palette)
        lines.extend([
            f"    if (id == {json.dumps(name)}) {{",
            f"        colors = {{{colors}}};",
            "        return true;",
            "    }",
        ])
    lines.extend(["    return false;", "}", "}", ""])
    output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
