"""Command-line interface for CVDatasetconv."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from . import __version__
from .core import SUPPORTED_FORMATS, YOLO_TASKS, CVError
from .pipeline import convert_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cvdatasetconv",
        description=(
            "Convert object-detection/instance-segmentation annotations between LabelMe, "
            "COCO, YOLO, and Pascal VOC. Inputs are read-only; output is verified before publishing."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    conv = sub.add_parser(
        "convert",
        help="convert one dataset directory into a new, verified output directory",
        description=(
            "Convert one dataset directory. The output directory must not exist. "
            "A conversion-report.json file is written inside it with verification results, "
            "losses, and notes."
        ),
    )
    conv.add_argument("source", help="input dataset directory (read-only)")
    conv.add_argument("--from", dest="source_format", required=True, choices=SUPPORTED_FORMATS, help="source format")
    conv.add_argument("--to", dest="target_format", required=True, choices=SUPPORTED_FORMATS, help="target format")
    conv.add_argument("-o", "--output", required=True, help="new output directory (must not exist)")
    conv.add_argument(
        "--yolo-task",
        choices=YOLO_TASKS,
        default="auto",
        help=(
            "YOLO task when --to yolo: auto (segment if any polygon, else detect), "
            "detect, or segment (default: auto)"
        ),
    )
    conv.add_argument(
        "--strict",
        action="store_true",
        help="fail without publishing output if any data or metadata loss is reported",
    )
    return parser


def _display_path(path: Path) -> str:
    """Show paths inside the working directory as relative; keep others absolute."""
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _print_success(outcome: Any) -> None:
    report = outcome.report
    verification = report["verification"]
    print(
        f"Converted {report['source_format']} -> {report['target_format']}: "
        f"{verification['source_shape_count']} shape(s) across {verification['images_checked']} image(s)"
    )
    if report.get("yolo_task"):
        print(f"YOLO task: {report['yolo_task']}")
    print(
        "Verified: "
        f"{verification['source_shape_count']} source shape(s) = {verification['output_shape_count']} output shape(s); "
        f"{verification['coordinates_checked']} coordinate value(s) checked; "
        f"max delta {verification['max_abs_coordinate_delta_px']:.6f} px "
        f"(tolerance {verification['tolerance_px']:g} px)"
    )

    losses = report["losses"]
    if losses:
        print(f"Losses reported: {len(losses)}")
        for kind, count in Counter(loss["kind"] for loss in losses).items():
            print(f"  {kind}: {count}")
        print("  See the report for per-shape coordinates and dropped fields.")
    else:
        print("Losses reported: none")

    notes = report["notes"]
    if notes:
        print(f"Notes: {len(notes)}")
        for note in notes:
            kind = note.get("kind")
            if kind == "yolo_task_selected":
                print(f"  - YOLO task {note['task']}: {note['reason']}")
            else:
                extra = f" (count: {note['count']})" if "count" in note else ""
                print(f"  - {note.get('message', kind)}{extra}")

    print(f"Report: {_display_path(outcome.report_path)}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "convert":
        try:
            outcome = convert_dataset(
                args.source,
                args.output,
                source_format=args.source_format,
                target_format=args.target_format,
                yolo_task=args.yolo_task,
                strict=args.strict,
            )
        except CVError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return exc.exit_code
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        _print_success(outcome)
        return 0
    parser.print_help()
    return 2
