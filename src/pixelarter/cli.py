import argparse
import json
import sys
from pathlib import Path

from pixelarter.data.corpus import DEFAULT_DHASH_THRESHOLD, merge_corpora
from pixelarter.data.grid_audit import audit_corpus_paths
from pixelarter.formats.pixelart import load_pixelart, read_pixelart, save_pixelart
from pixelarter.formats.png import export_to_png, import_from_png
from pixelarter.inference.grid import CELL_METHODS, DEFAULT_CELL_METHOD
from pixelarter.inference.restoration import DEFAULT_COLORS, restore_image, save_restoration
from pixelarter.ingest.pipeline import inspect_image, load_image_rgba, process_ingest
from pixelarter.lab.cli import register_lab_subcommands
from pixelarter.models.pixelart import DEFAULT_PIXEL_SIZE, validate_pixel_size
from pixelarter.palette.monochrome import (
    MONO_ID,
    PRESETS,
    ink_paper,
    recolor,
    restored_roles,
    saved_schemes,
)
from pixelarter.palette.registry import PALETTES, builtin_palette
from pixelarter.view.render import get_sidecar_path, render_preview


def _mono_requested(args):
    return getattr(args, "mono", False) or any(
        getattr(args, key, None) is not None for key in ("ink", "paper", "scheme", "add_scheme")
    )


def _appearance(image, args):
    if not _mono_requested(args):
        return image
    return recolor(
        image,
        ink=args.ink,
        paper=args.paper,
        scheme=args.scheme,
        add_schemes=getattr(args, "add_scheme", None) or (),
    )


def cmd_palettes(args):
    if args.schemes:
        print("Scheme        Paper (0)    Ink (1)")
        for key, (paper, ink) in PRESETS.items():
            print(f"{key:<13} {paper:<12} {ink}")
        return
    for p in PALETTES:
        print(f"{p.code:>3}  {p.key:<18} {len(p.colors):>2}  {p.name}")
        if args.colors:
            print("     " + " ".join(p.colors))


def _require_separate_output(source, output):
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("Choose a separate output to preserve the original")


def cmd_convert(args):
    try:
        _require_separate_output(args.input, args.output)
        image = _appearance(load_pixelart(args.input), args)
        if args.pixel_size is not None:
            image.pixel_size = args.pixel_size
        save_pixelart(image, args.output, compression=args.compression)
        print(f"Saved v2 to {args.output} ({image.pixel_size} px per cell)")
    except (OSError, ValueError) as exc:
        sys.exit(f"Conversion failed: {exc}")


def cmd_import_png(args):
    print(f"Importing PNG: {args.input}")
    try:
        img = import_from_png(args.input, palette_id=args.palette, monochrome=_mono_requested(args))
        img = _appearance(img, args)
        img.pixel_size = args.pixel_size or DEFAULT_PIXEL_SIZE
        save_pixelart(img, args.output, compression=args.compression)
        print(f"Successfully saved .pixelart to {args.output}")
        if args.write_preview:
            preview_img = render_preview(img)
            sidecar_path = get_sidecar_path(args.output)
            preview_img.save(sidecar_path, format="PNG")
            print(f"Successfully saved sidecar preview to {sidecar_path}")
    except Exception as e:
        print(f"Error during import: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_export_png(args):
    print(f"Exporting .pixelart: {args.input}")
    try:
        _require_separate_output(args.input, args.output)
        img = _appearance(load_pixelart(args.input), args)
        export_to_png(img, args.output, scale=args.scale)
        print(f"Successfully exported PNG to {args.output} (scale x{img.display_scale(args.scale)})")
    except Exception as e:
        print(f"Error during export: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_inspect(args):
    try:
        img, storage = read_pixelart(args.input)
        print("--- PixelArtImage Inspector ---")
        print(f"File:         {args.input}")
        print(f"Dimensions:   {img.width} x {img.height}")
        print(f"Pixel size:   {img.pixel_size} px")
        print(f"Display:      {img.width * img.pixel_size} x {img.height * img.pixel_size}")
        print(f"Palette Mode: {img.palette_mode}")
        if img.palette_mode == "builtin":
            palette = builtin_palette(img.palette_id)
            print(f"Palette ID:   {img.palette_id} ({palette.name}, #{palette.code})")
        elif img.palette_mode == "embedded":
            print(f"Palette Size: {len(img.palette) if img.palette else 0} colors")

        if img.palette_id == MONO_ID or len(img.palette or []) == 2:
            paper, ink = ink_paper(img)
            print(f"1-bit:        Paper (0) {paper}, Ink (1) {ink}")
            try:
                for name, (paper, ink) in saved_schemes(img).items():
                    print(f"Scheme:       {name}  {paper}  {ink}")
            except ValueError as error:
                print(f"Invalid optional schemes: {error}", file=sys.stderr)

        if img.transparent_index is not None:
            print(f"Transparency: index {img.transparent_index}")
        else:
            print("Transparency: none")

        print(f"Version:      {storage['version']}")
        print(f"Encoding:     {storage['encoding']}")
        if storage["version"] == 2:
            print(f"Index width:  {storage['bits']} bits")
            print(f"Compression:  {storage['compression']}")

        if img.metadata:
            print(f"Metadata:     {img.metadata}")

    except Exception as e:
        print(f"Error inspecting file: {e}", file=sys.stderr)
        sys.exit(1)


def _print_list_section(title: str, items: list[str]) -> None:
    if not items:
        return
    print(f"\n{title}:")
    for item in items:
        print(f"  - {item}")


def _print_png_report(filepath: str, res) -> None:
    print("--- PNG Inspection Report ---")
    print(f"File:          {filepath}")
    print(f"Verdict:       {res.verdict.value.upper()}")
    print(f"Pixel-Perfect: {'YES' if res.pixel_perfect else 'NO'}")
    print(f"Score:         {res.score}/100")
    print(f"Dimensions:    {res.source_width} x {res.source_height}")
    print(f"Colors:        {res.unique_colors} unique")
    print(f"Alpha:         {res.alpha_mode_summary}")

    optional_lines = [
        (res.suspected_integer_scale, f"Suspected Scale: x{res.suspected_integer_scale}"),
        (
            res.grid_phase_offset is not None,
            f"Grid Phase:    x={res.grid_phase_offset[0]}, y={res.grid_phase_offset[1]}"
            if res.grid_phase_offset is not None
            else "",
        ),
        (res.has_mixels, "Mixels:        DETECTED"),
        (res.has_rgb_antialiasing, "RGB AA/Blur:   DETECTED"),
        (
            res.target_palette_id is not None,
            f"Palette ({res.target_palette_id}): {'PASS' if res.palette_compliant else 'FAIL'}",
        ),
    ]
    for condition, line in optional_lines:
        if condition:
            print(line)

    structure = res.metadata.get("structure")
    if structure:
        print(
            f"Structure:     orphans={structure['orphan_count']} "
            f"(noise={structure['noise_orphan_count']}), "
            f"double_corners={structure['double_corner_count']}"
        )

    _print_list_section("Reasons", res.reasons)
    _print_list_section("Warnings", res.warnings)
    _print_list_section("Suggested Normalizations", res.suggested_normalizations)


def cmd_inspect_png(args):
    try:
        img_rgba = load_image_rgba(args.input)
        res = inspect_image(
            img_rgba,
            max_scale=args.max_scale_candidate,
            allow_near_color_merge=args.allow_near_color_merge,
            binarize_alpha_flag=args.binarize_alpha,
            strict=args.strict,
            palette_id=args.palette,
            allow_strict_upscale=args.allow_upscale,
        )

        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            _print_png_report(args.input, res)

        if args.strict and not res.pixel_perfect:
            sys.exit(1)

    except SystemExit:
        raise
    except Exception as e:
        print(f"Error inspecting PNG: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_check_perfect(args):
    try:
        img_rgba = load_image_rgba(args.input)
        res = inspect_image(
            img_rgba,
            max_scale=args.max_scale_candidate,
            strict=True,
            palette_id=args.palette,
            allow_strict_upscale=args.allow_upscale,
        )

        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            _print_png_report(args.input, res)

        if not res.pixel_perfect:
            sys.exit(1)

    except SystemExit:
        raise
    except Exception as e:
        print(f"Error checking image: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_ingest_png(args):
    print(f"Ingesting PNG: {args.input}")
    try:
        if _mono_requested(args) and args.embedded_palette:
            raise ValueError("Choose 1-bit mode or --embedded-palette")
        pixelart, res = process_ingest(
            filepath=args.input,
            max_scale=args.max_scale_candidate,
            allow_near_color_merge=args.allow_near_color_merge,
            binarize_alpha_flag=args.binarize_alpha,
            force=args.force,
            palette_id=args.builtin_palette,
            monochrome=_mono_requested(args),
        )

        if args.report:
            with open(args.report, "w", encoding="utf-8") as f:
                json.dump(res.to_dict(), f, indent=2)
            print(f"Saved ingest report to {args.report}")

        if pixelart is None:
            print(f"Ingest rejected. Verdict: {res.verdict.value}", file=sys.stderr)
            sys.exit(1)

        pixelart = _appearance(pixelart, args)
        pixelart.pixel_size = args.pixel_size or DEFAULT_PIXEL_SIZE
        save_pixelart(pixelart, args.output, compression=args.compression)
        print(f"Successfully ingested and saved .pixelart to {args.output}")
        print(f"Verdict: {res.verdict.value}")
        if res.applied_normalizations:
            print(f"Applied normalizations: {', '.join(res.applied_normalizations)}")

        if args.write_preview and pixelart is not None:
            preview_img = render_preview(pixelart)
            sidecar_path = get_sidecar_path(args.output)
            preview_img.save(sidecar_path, format="PNG")
            print(f"Successfully saved sidecar preview to {sidecar_path}")

    except Exception as e:
        print(f"Error during ingest: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_view(args):
    try:
        img = _appearance(load_pixelart(args.input), args)
        preview_img = render_preview(
            img,
            scale=args.scale,
            grid=args.grid,
            bg_mode=args.bg_mode,
            bg_color=args.bg_color,
        )
        print(f"Opening viewer for {args.input}...")
        preview_img.show(title=f"pixelarter view: {args.input}")
    except Exception as e:
        print(f"Error viewing .pixelart: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_preview(args):
    try:
        _require_separate_output(args.input, args.output)
        img = _appearance(load_pixelart(args.input), args)
        if Path(args.output).suffix.lower() == ".html":
            from pixelarter.view.ink_paper import ink_paper_html

            if args.grid or args.bg_mode != "transparent" or args.bg_color is not None:
                raise ValueError("Grid and background options apply to PNG previews only")
            document = ink_paper_html(img, args.scale)
            Path(args.output).write_text(document, encoding="utf-8")
            print(f"Saved interactive 1-bit preview to {args.output}")
            return
        preview_img = render_preview(
            img,
            scale=args.scale,
            grid=args.grid,
            bg_mode=args.bg_mode,
            bg_color=args.bg_color,
        )
        preview_img.save(args.output, format="PNG")
        print(f"Successfully exported preview PNG to {args.output} (scale x{img.display_scale(args.scale)})")
    except Exception as e:
        print(f"Error generating preview: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_preview_sidecar(args):
    try:
        img = _appearance(load_pixelart(args.input), args)
        preview_img = render_preview(
            img,
            scale=args.scale,
            grid=args.grid,
            bg_mode=args.bg_mode,
            bg_color=args.bg_color,
        )
        sidecar_path = get_sidecar_path(args.input)
        preview_img.save(sidecar_path, format="PNG")
        print(f"Successfully saved sidecar preview to {sidecar_path}")
    except Exception as e:
        print(f"Error generating sidecar preview: {e}", file=sys.stderr)
        sys.exit(1)


def _print_evaluation_summary(report):
    for case, methods in report["summary"].items():
        for method, score in methods.items():
            changed = f", {score['changed_clean_cells']} changed" if case == "clean" else ""
            print(f"{case} {method}: {score['correct_cells']}/{score['visible_cells']} cells, "
                  f"{score['correct_edge_cells']}/{score['edge_cells']} contour cells{changed}")


def cmd_restore(args):
    from PIL import Image, ImageOps

    from pixelarter.evaluation import load_rgb_predictor

    try:
        if args.output.suffix.lower() not in {".pixelart", ".png"}:
            raise ValueError("Choose an output ending in .png or .pixelart.")
        if args.output.resolve() in {p.resolve() for p in (args.input, args.config, args.checkpoint)}:
            raise ValueError("Choose an output path distinct from the inputs.")
        palette_id = args.palette
        if _mono_requested(args):
            if args.colors is not None or palette_id not in (None, MONO_ID):
                raise ValueError("1-bit restoration requires mono-v1 and no --colors override")
            if args.add_scheme and args.output.suffix.lower() != ".pixelart":
                raise ValueError("--add-scheme requires .pixelart output")
            palette_id = MONO_ID
        predict, model_info = load_rgb_predictor(args.config, args.checkpoint, args.device)
        with Image.open(args.input) as image:
            art = restore_image(
                ImageOps.exif_transpose(image), predict, cell_size=args.cell_size,
                cell_method=args.cell_method, palette_id=palette_id,
                colors=DEFAULT_COLORS if args.colors is None else args.colors,
                pixel_size=args.pixel_size or DEFAULT_PIXEL_SIZE,
            )
        if _mono_requested(args):
            art = _appearance(restored_roles(art), args)
        art.metadata["checkpoint_sha256"] = model_info["checkpoint_sha256"]
        save_restoration(art, args.output, compression=args.compression, png_scale=args.pixel_size or 1)
        print(f"Saved {art.width}x{art.height} ({args.cell_method}) to {args.output}")
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        sys.exit(f"Restoration failed: {error}")


def cmd_evaluate(args):
    from pixelarter.evaluation import evaluate, load_rgb_predictor, select_works, write_report

    try:
        if bool(args.checkpoint) != bool(args.config):
            raise ValueError("Supply --config and --checkpoint together for the RGB model.")
        works = select_works(args.input)
        if not works:
            raise ValueError("No .pixelart references selected for evaluation.")
        protected = [args.input, *(work.path for work in works)]
        if args.input.is_dir():
            protected.append(args.input / "manifest.json")
        if args.checkpoint:
            protected.extend([args.checkpoint, args.config])
        if args.report and (args.report.suffix.lower() == ".pixelart"
                            or args.report.resolve() in {p.resolve() for p in protected}):
            raise ValueError("Choose a report path distinct from the evaluation inputs.")

        predict = None
        model_info = None
        if args.checkpoint:
            predict, model_info = load_rgb_predictor(args.config, args.checkpoint, args.device)

        report = evaluate(works, predict)
        report["model"] = model_info
        output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if not args.report:
            print(output)
            return

        write_report(args.report, output)
        print(f"{len(works)} work(s). Report saved to {args.report}")
        _print_evaluation_summary(report)
    except Exception as error:
        sys.exit(f"Evaluation failed: {error}")




def cmd_corpus_merge(args):
    try:
        report = merge_corpora(
            include_paths=args.include,
            exclude_paths=args.exclude or (),
            output_manifest=args.output,
            summary_path=args.summary,
            dhash_threshold=args.dhash_threshold,
            relative_paths=not args.absolute_paths,
            filter_non_1x=args.filter_non_1x,
        )
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(
                f"Merged {report.included_works} works into {report.output_manifest} "
                f"(dataset_sha256={report.dataset_sha256[:16]}..., "
                f"dropped_excluded={report.dropped_excluded_exact + report.dropped_excluded_near}, "
                f"dropped_duplicates={report.dropped_duplicate_exact + report.dropped_duplicate_near}, "
                f"dropped_non_1x={report.dropped_non_1x})"
            )
    except Exception as e:
        print(f"Error merging corpora: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_corpus_audit(args):
    try:
        report = audit_corpus_paths(args.paths)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(
                f"Audited {report['scanned']} works: "
                f"{report['passed']} native 1x, {report['flagged_count']} flagged"
            )
            for item in report["flagged"]:
                reasons = ", ".join(item["reasons"])
                print(
                    f"  [NON-1X] {item['work_id']} ({item['width']}x{item['height']}): "
                    f"{reasons} | edge_2x2={item['edge_2x2_ratio']:.3f}, "
                    f"r1=({item['run1_ratio_x']:.3f}, {item['run1_ratio_y']:.3f}), "
                    f"phase=({item['row_phase_ratio']:.3f}, {item['col_phase_ratio']:.3f})"
                )
        if args.strict and report["flagged_count"] > 0:
            sys.exit(1)
    except SystemExit:
        raise
    except Exception as e:
        print(f"Error auditing corpora: {e}", file=sys.stderr)
        sys.exit(1)


def _pixel_size(value: str) -> int:
    try:
        return validate_pixel_size(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _add_ink_paper(parser, *, writing=False, importing=False):
    group = parser.add_argument_group("1-bit Ink/Paper")
    if importing:
        group.add_argument("--mono", action="store_true", help="Import up to two colors as Paper and Ink")
    group.add_argument("--scheme", help="Preset or saved 1-bit scheme (see palettes --schemes)")
    group.add_argument("--paper", help="Override slot 0 with #RRGGBB or transparent")
    group.add_argument("--ink", help="Override slot 1 with #RRGGBB or transparent")
    if writing:
        group.add_argument(
            "--add-scheme", action="append", nargs=3, metavar=("NAME", "PAPER", "INK"),
            help="Store a named pair in .pixelart metadata (repeatable)",
        )


def _add_save_options(parser, *, importing=False):
    _add_ink_paper(parser, writing=True, importing=importing)
    parser.add_argument(
        "--pixel-size", type=_pixel_size,
        help="Artist's display pixel size in px (2..65535, default 2 for new .pixelart files)",
    )
    parser.add_argument(
        "--compression", choices=("auto", "none", "zlib"), default="auto",
        help="v2 index compression (auto saves the smallest lossless representation)",
    )


def main():
    parser = argparse.ArgumentParser(description="pixelarter CLI tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    palettes = subparsers.add_parser("palettes", help="List builtin palette codes, IDs and sizes")
    palettes.add_argument("--colors", action="store_true", help="Print RGB values in index order")
    palettes.add_argument("--schemes", action="store_true", help="List 1-bit Paper and Ink presets")
    palettes.set_defaults(func=cmd_palettes)

    convert = subparsers.add_parser("convert", help="Convert v1 or v2 to a separate v2 file")
    convert.add_argument("input", type=Path)
    convert.add_argument("-o", "--output", type=Path, required=True)
    _add_save_options(convert)
    convert.set_defaults(func=cmd_convert)

    restore = subparsers.add_parser("restore", help="Restore near-pixel-art to an indexed PNG or .pixelart")
    restore.add_argument("input", type=Path, help="Source raster, e.g. PNG or JPEG")
    restore.add_argument("-o", "--output", type=Path, required=True, help="Output .png or .pixelart")
    restore.add_argument("--checkpoint", type=Path, required=True, help="Trained RGB checkpoint")
    restore.add_argument("--config", type=Path, required=True, help="Matching inference or training YAML")
    restore.add_argument("--device", choices=("cpu", "cuda"), help="Model device (default: auto)")
    restore.add_argument("--cell-size", type=int, default=1, help="Source pixels per logical cell side (default: 1)")
    restore.add_argument("--cell-method", choices=CELL_METHODS, default=DEFAULT_CELL_METHOD,
                         help="How to sample each input cell (default: %(default)s)")
    palette_options = restore.add_mutually_exclusive_group()
    palette_options.add_argument("-p", "--palette", choices=[p.key for p in PALETTES],
                                 help="Project the prediction onto this builtin palette")
    palette_options.add_argument("--colors", type=int, help=f"Maximum palette size (default: {DEFAULT_COLORS})")
    _add_save_options(restore)
    restore.set_defaults(func=cmd_restore)

    # import-png command
    parser_import = subparsers.add_parser("import-png", help="Convert PNG to .pixelart format")
    parser_import.add_argument("-i", "--input", required=True, help="Input PNG file")
    parser_import.add_argument("-o", "--output", required=True, help="Output .pixelart file")
    parser_import.add_argument(
        "-p",
        "--palette",
        help="Builtin palette ID to use (e.g., pxa-16-v1). If not provided, embedded mode is used.",
    )
    parser_import.add_argument(
        "--write-preview",
        action="store_true",
        help="Automatically generate a sidecar preview PNG",
    )
    _add_save_options(parser_import, importing=True)
    parser_import.set_defaults(func=cmd_import_png)

    # export-png command
    parser_export = subparsers.add_parser("export-png", help="Convert .pixelart to PNG format")
    parser_export.add_argument("-i", "--input", required=True, help="Input .pixelart file")
    parser_export.add_argument("-o", "--output", required=True, help="Output PNG file")
    parser_export.add_argument(
        "-s",
        "--scale",
        type=int, help="Absolute integer pixel size (default: file setting, 1 for native grid)",
    )
    _add_ink_paper(parser_export)
    parser_export.set_defaults(func=cmd_export_png)

    # inspect command
    parser_inspect = subparsers.add_parser("inspect", help="Inspect a .pixelart file")
    parser_inspect.add_argument("input", help="The .pixelart file to inspect")
    parser_inspect.set_defaults(func=cmd_inspect)

    # inspect-png command
    parser_inspect_png = subparsers.add_parser(
        "inspect-png", help="Inspect a PNG file for pixel-art ingest suitability"
    )
    parser_inspect_png.add_argument("input", help="Input PNG file")
    parser_inspect_png.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser_inspect_png.add_argument(
        "--max-scale-candidate",
        type=int,
        default=16,
        help="Maximum integer scale to check (default: 16)",
    )
    parser_inspect_png.add_argument(
        "--allow-near-color-merge",
        action="store_true",
        help="Allow merging very similar colors",
    )
    parser_inspect_png.add_argument(
        "--binarize-alpha",
        action="store_true",
        help="Allow binarizing slightly dirty alpha channels",
    )
    parser_inspect_png.add_argument(
        "--strict",
        action="store_true",
        help="Strict pixel-art perfect validation (fails with exit code 1 on any defect or warning)",
    )
    parser_inspect_png.add_argument(
        "--allow-upscale",
        action="store_true",
        help="In strict mode, allow clean unshifted integer nearest-neighbor upscales",
    )
    parser_inspect_png.add_argument(
        "-p",
        "--palette",
        help="Verify exact color compliance against a builtin palette ID (e.g., pxa-16-v1)",
    )
    parser_inspect_png.set_defaults(func=cmd_inspect_png)

    # check-perfect command
    parser_check_perfect = subparsers.add_parser(
        "check-perfect",
        help="Strictly validate whether an image file is pixel-art perfect (exit 0 on pass, 1 on fail)",
    )
    parser_check_perfect.add_argument("input", help="Input image file (PNG or Pillow-supported raster)")
    parser_check_perfect.add_argument(
        "--json", action="store_true", help="Output machine-readable JSON"
    )
    parser_check_perfect.add_argument(
        "--max-scale-candidate",
        type=int,
        default=16,
        help="Maximum integer scale to check (default: 16)",
    )
    parser_check_perfect.add_argument(
        "--allow-upscale",
        action="store_true",
        help="Allow clean unshifted integer nearest-neighbor upscales as pixel-perfect",
    )
    parser_check_perfect.add_argument(
        "-p",
        "--palette",
        help="Verify exact color compliance against a builtin palette ID (e.g., pxa-16-v1)",
    )
    parser_check_perfect.set_defaults(func=cmd_check_perfect)

    # ingest-png command
    parser_ingest_png = subparsers.add_parser(
        "ingest-png", help="Ingest a PNG file, normalize safely, and save as .pixelart"
    )
    parser_ingest_png.add_argument("input", help="Input PNG file")
    parser_ingest_png.add_argument("-o", "--output", required=True, help="Output .pixelart file")
    parser_ingest_png.add_argument("--report", help="Save a detailed ingest report to a JSON file")
    parser_ingest_png.add_argument(
        "--force", action="store_true", help="Force ingest even if rejected"
    )
    parser_ingest_png.add_argument(
        "--allow-near-color-merge",
        action="store_true",
        help="Allow merging very similar colors",
    )
    parser_ingest_png.add_argument(
        "--binarize-alpha",
        action="store_true",
        help="Allow binarizing slightly dirty alpha channels",
    )
    parser_ingest_png.add_argument(
        "--max-scale-candidate",
        type=int,
        default=16,
        help="Maximum integer scale to check (default: 16)",
    )
    parser_ingest_png.add_argument(
        "--builtin-palette", help="Remap to a builtin palette ID (e.g., pxa-16-v1)"
    )
    parser_ingest_png.add_argument(
        "--embedded-palette",
        action="store_true",
        help="Explicitly use embedded palette (default behavior)",
    )
    parser_ingest_png.add_argument(
        "--write-preview",
        action="store_true",
        help="Automatically generate a sidecar preview PNG",
    )
    _add_save_options(parser_ingest_png, importing=True)
    parser_ingest_png.set_defaults(func=cmd_ingest_png)

    # view command
    parser_view = subparsers.add_parser("view", help="View a .pixelart file")
    parser_view.add_argument("input", help="The .pixelart file to view")
    parser_view.add_argument(
        "-s", "--scale", type=int, help="Absolute integer pixel size (default: file setting, 1 for native grid)"
    )
    parser_view.add_argument("--grid", action="store_true", help="Show grid overlay")
    parser_view.add_argument(
        "--bg-mode",
        choices=["transparent", "checker", "solid"],
        default="transparent",
        help="Background compositing mode",
    )
    parser_view.add_argument("--bg-color", help="Background hex color for solid mode (e.g., '#FFFFFF')")
    _add_ink_paper(parser_view)
    parser_view.set_defaults(func=cmd_view)

    # preview command
    parser_preview = subparsers.add_parser(
        "preview", help="Generate a PNG or an interactive 1-bit HTML preview"
    )
    parser_preview.add_argument("input", help="Input .pixelart file")
    parser_preview.add_argument("-o", "--output", required=True, help="Output .png or .html (1-bit)")
    parser_preview.add_argument(
        "-s", "--scale", type=int, help="Absolute integer pixel size (default: file setting, 1 for native grid)"
    )
    parser_preview.add_argument("--grid", action="store_true", help="Show grid overlay")
    parser_preview.add_argument(
        "--bg-mode",
        choices=["transparent", "checker", "solid"],
        default="transparent",
        help="Background compositing mode",
    )
    parser_preview.add_argument(
        "--bg-color", help="Background hex color for solid mode (e.g., '#FFFFFF')"
    )
    _add_ink_paper(parser_preview)
    parser_preview.set_defaults(func=cmd_preview)

    # preview-sidecar command
    parser_preview_sidecar = subparsers.add_parser(
        "preview-sidecar", help="Generate a sidecar preview PNG next to a .pixelart file"
    )
    parser_preview_sidecar.add_argument("input", help="Input .pixelart file")
    parser_preview_sidecar.add_argument(
        "-s",
        "--scale",
        type=int, help="Absolute integer pixel size (default: file setting, 1 for native grid)",
    )
    parser_preview_sidecar.add_argument("--grid", action="store_true", help="Show grid overlay")
    parser_preview_sidecar.add_argument(
        "--bg-mode",
        choices=["transparent", "checker", "solid"],
        default="transparent",
        help="Background compositing mode",
    )
    parser_preview_sidecar.add_argument(
        "--bg-color", help="Background hex color for solid mode (e.g., '#FFFFFF')"
    )
    _add_ink_paper(parser_preview_sidecar)
    parser_preview_sidecar.set_defaults(func=cmd_preview_sidecar)

    corpus_parser = subparsers.add_parser("corpus", help="Build and manage deduplicated .pixelart corpora")
    corpus_sub = corpus_parser.add_subparsers(dest="corpus_command", required=True)
    corpus_merge = corpus_sub.add_parser(
        "merge",
        help="Merge directories/manifests into a deduplicated, holdout-clean JSONL manifest",
    )
    corpus_merge.add_argument(
        "--include",
        nargs="+",
        required=True,
        help="One or more directories, .jsonl manifests, or .pixelart files to include",
    )
    corpus_merge.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="Holdout/calibration directories or manifests to strictly exclude",
    )
    corpus_merge.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Output JSONL manifest path",
    )
    corpus_merge.add_argument(
        "--summary",
        type=Path,
        help="Optional path to write JSON merge summary report",
    )
    corpus_merge.add_argument(
        "--dhash-threshold",
        type=int,
        default=DEFAULT_DHASH_THRESHOLD,
        help=f"Maximum 64-bit dhash Hamming distance treated as near-duplicate (default: {DEFAULT_DHASH_THRESHOLD})",
    )
    corpus_merge.add_argument(
        "--absolute-paths",
        action="store_true",
        help="Store absolute work paths in the manifest instead of paths relative to the manifest directory",
    )
    corpus_merge.add_argument(
        "--filter-non-1x",
        action="store_true",
        help="Drop works that fail the native-1x grid audit (fractional upscales, 2x blocks, 1x2 scanline doubling)",
    )
    corpus_merge.add_argument(
        "--json",
        action="store_true",
        help="Print the merge report as JSON to stdout",
    )
    corpus_merge.set_defaults(func=cmd_corpus_merge)

    corpus_audit = corpus_sub.add_parser(
        "audit",
        help="Audit .pixelart files, directories, or manifests for non-1x scaling defects",
    )
    corpus_audit.add_argument(
        "paths",
        nargs="+",
        help="One or more .pixelart files, directories, or .jsonl manifests to audit",
    )
    corpus_audit.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 if any non-1x work is detected",
    )
    corpus_audit.add_argument(
        "--json",
        action="store_true",
        help="Print the audit report as JSON to stdout",
    )
    corpus_audit.set_defaults(func=cmd_corpus_audit)

    assessment = subparsers.add_parser("evaluate", help="Score restoration on a fixed holdout benchmark")
    assessment.add_argument("input", type=Path, help="Corpus manifest/root, selected directory or .pixelart file")
    assessment.add_argument("--report", type=Path, help="Write the JSON report here (default: stdout)")
    assessment.add_argument("--checkpoint", type=Path, help="Also evaluate a trained RGB checkpoint")
    assessment.add_argument("--config", type=Path, help="Inference YAML for this checkpoint")
    assessment.add_argument("--device", choices=("cpu", "cuda"), help="Model device (default: auto)")
    assessment.set_defaults(func=cmd_evaluate)

    register_lab_subcommands(subparsers)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
