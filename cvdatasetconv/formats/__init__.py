"""Format registry."""

from __future__ import annotations

from pathlib import Path

from ..core import Dataset, WriteOptions, WriteResult
from . import coco, labelme, voc, yolo

MODULES = {"labelme": labelme, "coco": coco, "yolo": yolo, "voc": voc}


def load_dataset(fmt: str, input_dir: Path) -> Dataset:
    return MODULES[fmt].load(input_dir)


def write_dataset(
    fmt: str, dataset: Dataset, out_dir: Path, options: WriteOptions | None = None
) -> WriteResult:
    return MODULES[fmt].write(dataset, out_dir, options)
