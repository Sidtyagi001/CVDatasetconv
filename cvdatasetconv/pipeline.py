"""Conversion pipeline: read, plan losses, write to staging, verify, publish."""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .core import (
    SUPPORTED_FORMATS,
    YOLO_TASKS,
    CVError,
    Dataset,
    InputError,
    Loss,
    OutputError,
    StrictLossError,
    UsageError,
    VerificationError,
    WriteOptions,
)
from .formats import load_dataset, write_dataset
from .formats.common import write_json
from .verify import verification_dict, verify_datasets

REPORT_NAME = "conversion-report.json"


@dataclass
class ConversionOutcome:
    output: Path
    report_path: Path
    report: dict[str, Any]


def _strict_message(losses: list[Loss]) -> str:
    lines = [
        f"strict mode refused a lossy conversion ({len(losses)} loss(es)); no output was written:"
    ]
    for loss in losses[:8]:
        where = ""
        if loss.image:
            where = f" [{loss.image}"
            if loss.shape_index is not None:
                where += f" shape {loss.shape_index}"
            where += "]"
        lines.append(f"  - {loss.kind}{where}: {loss.message}")
    if len(losses) > 8:
        lines.append(f"  ... and {len(losses) - 8} more")
    return "\n".join(lines)


def _validate_source_images(dataset: Dataset) -> None:
    for image in dataset.images:
        if image.path is None or not image.path.is_file():
            raise InputError(f"source image for {image.file_name!r} is missing")


def convert_dataset(
    input_dir: Path | str,
    output_dir: Path | str,
    *,
    source_format: str,
    target_format: str,
    yolo_task: str = "auto",
    strict: bool = False,
) -> ConversionOutcome:
    """Convert ``input_dir`` to a new ``output_dir`` and verify the result.

    The input directory is only read. Output is assembled in a hidden staging
    directory, verified there, and renamed into place only after success.
    """
    if source_format not in SUPPORTED_FORMATS:
        raise UsageError(f"unsupported source format {source_format!r}; choose from {', '.join(SUPPORTED_FORMATS)}")
    if target_format not in SUPPORTED_FORMATS:
        raise UsageError(f"unsupported target format {target_format!r}; choose from {', '.join(SUPPORTED_FORMATS)}")
    if yolo_task not in YOLO_TASKS:
        raise UsageError(f"--yolo-task must be one of {', '.join(YOLO_TASKS)}, got {yolo_task!r}")
    if target_format != "yolo" and yolo_task != "auto":
        raise UsageError("--yolo-task only applies when --to yolo")

    source = Path(input_dir).expanduser()
    output = Path(output_dir).expanduser()
    if output.is_symlink():
        raise OutputError(f"output already exists as a symlink; refusing to overwrite: {output}")
    try:
        source_abs = source.resolve()
        output_abs = output.resolve()
    except OSError as exc:
        raise OutputError(f"cannot resolve path: {exc}") from exc
    if not source_abs.exists():
        raise InputError(f"input directory does not exist: {source_abs}")
    if not source_abs.is_dir():
        raise InputError(f"input path is not a directory: {source_abs}")

    if output_abs == source_abs or source_abs in output_abs.parents:
        raise OutputError(
            f"output must not be inside the input directory (input is read-only): {output_abs}"
        )
    if output_abs.exists() or output_abs.is_symlink():
        raise OutputError(f"output already exists; refusing to overwrite: {output_abs}")

    dataset = load_dataset(source_format, source_abs)
    _validate_source_images(dataset)

    try:
        output_abs.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(prefix=f".{output_abs.name}.tmp-", dir=str(output_abs.parent))
        )
    except OSError as exc:
        raise OutputError(f"cannot create output parent/staging directory for {output_abs}: {exc}") from exc

    options = WriteOptions(yolo_task=yolo_task)
    try:
        result = write_dataset(target_format, dataset, staging, options)
        if len(result.expected.annotations) != len(dataset.annotations):
            raise VerificationError(
                f"verification failed: source has {len(dataset.annotations)} shapes but the "
                f"planned output has {len(result.expected.annotations)}"
            )
        try:
            actual = load_dataset(target_format, staging)
        except CVError as exc:
            raise VerificationError(
                f"verification failed: generated output could not be re-read as {target_format}: {exc}"
            ) from exc
        stats = verify_datasets(result.expected, actual)
        if strict and result.losses:
            raise StrictLossError(_strict_message(result.losses))

        report: dict[str, Any] = {
            "schema": "cvdatasetconv.conversion-report/1",
            "tool": {"name": "CVDatasetconv", "version": __version__},
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_format": source_format,
            "target_format": target_format,
            "yolo_task": result.yolo_task,
            "verification": verification_dict(stats, len(dataset.annotations)),
            "category_mapping": result.category_mapping,
            "losses": [loss.to_dict() for loss in result.losses],
            "notes": result.notes,
        }
        try:
            write_json(staging / REPORT_NAME, report)
        except OSError as exc:
            raise OutputError(f"cannot write {REPORT_NAME}: {exc}") from exc
        try:
            os.replace(staging, output_abs)
        except OSError as exc:
            raise OutputError(f"cannot publish output directory {output_abs}: {exc}") from exc
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return ConversionOutcome(
        output=output_abs,
        report_path=output_abs / REPORT_NAME,
        report=report,
    )
