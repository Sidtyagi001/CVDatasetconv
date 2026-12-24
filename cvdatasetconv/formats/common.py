"""Helpers shared by format readers and writers."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..core import Annotation, Category, Dataset, InputError, Loss, OutputError


def read_json(path: Path, what: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise InputError(f"{what}: invalid JSON in {path}: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise InputError(f"{what}: cannot read {path}: {exc}") from exc


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def require_source_image(dataset: Dataset) -> None:
    for image in dataset.images:
        if image.path is None:
            raise InputError(f"image {image.file_name!r} has no source file to copy")
        if not image.path.is_file():
            raise InputError(f"source image for {image.file_name!r} no longer exists: {image.path}")


def flatten_image_targets(dataset: Dataset, *, stem_ext: str | None = None, what: str = "output") -> dict[int, str]:
    """Return image id -> path relative to the destination for a flat layout.

    ``stem_ext`` is used for files named after the image stem (e.g. ``.json`` or
    ``.xml``). Two inputs that collide in the flat layout are rejected.
    """
    require_source_image(dataset)
    seen_names: dict[str, int] = {}
    result: dict[int, str] = {}
    for image in dataset.images:
        key = image.file_name.casefold()
        if key in seen_names:
            raise OutputError(
                f"{what}: images {seen_names[key]!r} and {image.file_name!r} collide in a flat layout"
            )
        seen_names[key] = image.id
        result[image.id] = image.file_name
    if stem_ext is not None:
        seen_stems: dict[str, str] = {}
        for image in dataset.images:
            stem = Path(image.file_name).stem
            key = stem.casefold()
            if key in seen_stems:
                raise OutputError(
                    f"{what}: {image.file_name!r} and {seen_stems[key]!r} share the stem "
                    f"{stem!r}, so their {stem_ext} files would collide"
                )
            seen_stems[key] = image.file_name
    return result


def copy_image(image, destination: Path) -> None:
    assert image.path is not None
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(image.path, destination)
    except OSError as exc:
        raise OutputError(f"cannot copy {image.path} to {destination}: {exc}") from exc


def metadata_losses(dataset: Dataset) -> list[Loss]:
    losses: list[Loss] = []
    for key, value in dataset.source_meta.items():
        shown = value
        if isinstance(shown, str) and len(shown) > 120:
            shown = shown[:117] + "..."
        losses.append(
            Loss(
                "metadata_dropped",
                f"document-level metadata {key!r} is not preserved by the target format",
                details={"key": key, "value": shown},
            )
        )
    return losses


def attribute_losses(dataset: Dataset) -> list[Loss]:
    """Report per-annotation extras that no v1 writer preserves."""
    losses: list[Loss] = []
    names = {c.id: c.name for c in dataset.categories}
    images = {i.id: i for i in dataset.images}
    counters: dict[int, int] = defaultdict(int)
    for ann in dataset.annotations:
        counters[ann.image_id] += 1
        for key, value in ann.attrs.items():
            losses.append(
                Loss(
                    "attribute_dropped",
                    f"attribute {key!r} is not preserved by the target format",
                    image=images[ann.image_id].file_name,
                    shape_index=counters[ann.image_id],
                    label=names.get(ann.category_id, f"category-{ann.category_id}"),
                    details={"attribute": key, "value": value},
                )
            )
    return losses


def build_expected(
    dataset: Dataset,
    *,
    target_format: str,
    categories: list[Category],
    annotations: list[Annotation],
    images=None,
    source_meta: dict[str, Any] | None = None,
) -> Dataset:
    images = dataset.images if images is None else images
    return Dataset(
        images=[
            type(image)(id=image.id, file_name=image.file_name, width=image.width, height=image.height, path=None)
            for image in images
        ],
        categories=[Category(id=c.id, name=c.name) for c in categories],
        annotations=[Annotation(a.image_id, a.category_id, a.geometry) for a in annotations],
        source_format=target_format,
        source_meta={} if source_meta is None else source_meta,
    )


def category_remap_losses(names: dict[int, str], output_id_by_name: dict[str, int]) -> list[dict[str, Any]]:
    return [
        {"source_id": cid, "name": name, "output_id": output_id_by_name.get(name)}
        for cid, name in names.items()
    ]


def load_labels_from_classes(path: Path) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise InputError(f"cannot read YOLO classes file {path}: {exc}") from exc
    labels = [line.strip() for line in lines if line.strip()]
    if not labels:
        raise InputError(f"YOLO classes file is empty: {path}")
    seen: set[str] = set()
    for label in labels:
        if label in seen:
            raise InputError(f"YOLO classes file {path} contains duplicate label {label!r}")
        seen.add(label)
    return labels
