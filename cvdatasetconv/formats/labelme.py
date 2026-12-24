"""LabelMe JSON adapter (polygons and rectangles only)."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..core import (
    Annotation,
    Category,
    Dataset,
    ImageInfo,
    Box,
    InputError,
    Loss,
    OutputError,
    Polygon,
    WriteOptions,
    WriteResult,
    clean_file_name,
    image_size,
    validate_box,
    validate_polygon,
)
from .common import (
    attribute_losses,
    build_expected,
    category_remap_losses,
    copy_image,
    flatten_image_targets,
    metadata_losses,
    read_json,
    write_json,
)

FORMAT = "labelme"
REPORT_NAME = "conversion-report.json"
_CORE_KEYS = {"version", "shapes", "imagePath", "imageData", "imageHeight", "imageWidth"}
_SHAPE_KEYS = {"label", "points", "group_id", "shape_type", "flags", "description", "mask"}


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InputError(f"{where}: expected a finite number, got {value!r}")
    return float(value)


def _point(value: Any, where: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise InputError(f"{where}: expected [x, y], got {value!r}")
    return _number(value[0], f"{where}[0]"), _number(value[1], f"{where}[1]")


def _positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InputError(f"{where}: expected a positive integer, got {value!r}")
    return value


def _find_image(json_path: Path, image_path_value: str) -> Path:
    raw = image_path_value.replace("\\", "/")
    candidates = [json_path.parent / raw, json_path.parent / clean_file_name(raw, "imagePath")]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise InputError(f"{json_path}: imagePath {image_path_value!r} does not resolve to a file next to the JSON")


def load(input_dir: Path) -> Dataset:
    json_paths = sorted(
        p for p in input_dir.rglob("*.json") if p.is_file() and p.name != REPORT_NAME
    )
    if not json_paths:
        raise InputError(f"LabelMe input has no .json annotation files: {input_dir}")

    images: list[ImageInfo] = []
    categories: list[Category] = []
    by_label: dict[str, Category] = {}
    annotations = []
    seen_names: dict[str, Path] = {}
    meta: dict[str, Any] = {}
    next_image_id = 1

    for json_path in json_paths:
        doc = read_json(json_path, "LabelMe")
        if not isinstance(doc, dict):
            raise InputError(f"{json_path}: LabelMe document must be a JSON object")
        for key, value in doc.items():
            if key not in _CORE_KEYS and key not in meta and value not in (None, "", [], {}):
                meta[key] = value
        if isinstance(doc.get("imageData"), str) and doc["imageData"]:
            meta["imageData"] = "<embedded image data omitted>"
        image_path_value = doc.get("imagePath")
        if not isinstance(image_path_value, str) or not image_path_value.strip():
            raise InputError(f"{json_path}: missing or invalid 'imagePath'")
        width = _positive_int(doc.get("imageWidth"), f"{json_path}: imageWidth")
        height = _positive_int(doc.get("imageHeight"), f"{json_path}: imageHeight")
        shapes = doc.get("shapes")
        if not isinstance(shapes, list):
            raise InputError(f"{json_path}: missing or invalid 'shapes' list")

        resolved_image = _find_image(json_path, image_path_value)
        file_name = clean_file_name(image_path_value, f"{json_path}: imagePath")
        key = file_name.casefold()
        if key in seen_names:
            raise InputError(
                f"{json_path}: image file name {file_name!r} is also produced by {seen_names[key]}; "
                "flat LabelMe output requires unique image basenames"
            )
        seen_names[key] = json_path
        actual = image_size(resolved_image)
        if actual is not None and actual != (width, height):
            raise InputError(
                f"{json_path}: declared image size {width}x{height} disagrees with actual image "
                f"size {actual[0]}x{actual[1]} for {resolved_image}"
            )

        image_id = next_image_id
        next_image_id += 1
        images.append(ImageInfo(image_id, file_name, width, height, resolved_image))

        for index, shape in enumerate(shapes):
            where = f"{json_path}: shapes[{index}]"
            if not isinstance(shape, dict):
                raise InputError(f"{where}: expected a JSON object")
            label = shape.get("label")
            if not isinstance(label, str) or not label.strip():
                raise InputError(f"{where}: 'label' must be a non-empty string")
            raw_type = shape.get("shape_type", "polygon")
            if raw_type is None:
                raw_type = "polygon"
            if not isinstance(raw_type, str):
                raise InputError(f"{where}: 'shape_type' must be a string")
            shape_type = raw_type.strip().lower()
            points_raw = shape.get("points")
            if not isinstance(points_raw, list):
                raise InputError(f"{where}: 'points' must be a list")
            points = [_point(p, f"{where}: points[{i}]") for i, p in enumerate(points_raw)]

            if shape_type == "rectangle":
                if len(points) != 2:
                    raise InputError(
                        f"{where}: rectangle needs exactly 2 opposite-corner points, got {len(points)}"
                    )
                (x1, y1), (x2, y2) = points
                geometry = validate_box(
                    Box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)), width, height, where
                )
            elif shape_type == "polygon":
                geometry = validate_polygon(Polygon(tuple(points)), width, height, where)
            else:
                raise InputError(
                    f"{where}: unsupported LabelMe shape_type {raw_type!r}; "
                    "v1 supports only 'polygon' and 'rectangle'"
                )

            if label not in by_label:
                category = Category(len(categories) + 1, label)
                categories.append(category)
                by_label[label] = category
            attrs: dict[str, Any] = {}
            if shape.get("group_id") is not None:
                attrs["group_id"] = shape["group_id"]
            flags = shape.get("flags")
            if flags:
                attrs["flags"] = flags
            description = shape.get("description")
            if description not in (None, ""):
                attrs["description"] = description
            mask = shape.get("mask")
            if mask not in (None, ""):
                attrs["mask"] = mask
            for k, v in shape.items():
                if k not in _SHAPE_KEYS and v not in (None, "", [], {}):
                    attrs[k] = v
            annotations.append(Annotation(image_id, by_label[label].id, geometry, attrs))

    return Dataset(images, categories, annotations, FORMAT, meta)


def write(dataset: Dataset, out_dir: Path, options: WriteOptions | None = None) -> WriteResult:
    options = options or WriteOptions()
    out_dir.mkdir(parents=True, exist_ok=True)
    flatten_image_targets(dataset, stem_ext=".json", what="LabelMe output")
    image_output_names = {image.file_name.casefold() for image in dataset.images}
    losses: list[Loss] = metadata_losses(dataset) + attribute_losses(dataset)

    by_image: dict[int, list] = defaultdict(list)
    for ann in dataset.annotations:
        by_image[ann.image_id].append(ann)
    used_ids = {ann.category_id for ann in dataset.annotations}
    used_categories = [c for c in dataset.categories if c.id in used_ids]
    for cat in dataset.categories:
        if cat.id not in used_ids:
            losses.append(
                Loss(
                    "unused_category_dropped",
                    f"category {cat.name!r} has no annotations and cannot be represented in LabelMe output",
                    details={"category": cat.name, "source_id": cat.id},
                )
            )
    remap = {cat.id: i + 1 for i, cat in enumerate(used_categories)}
    label_by_id = {cat.id: cat.name for cat in used_categories}
    output_categories = [Category(remap[c.id], c.name) for c in used_categories]
    output_annotations = []

    for image in dataset.images:
        image_annotations = by_image.get(image.id, [])
        shapes = []
        for ann in image_annotations:
            label = label_by_id[ann.category_id]
            geometry = ann.geometry
            if isinstance(geometry, Box):
                shapes.append(
                    {
                        "label": label,
                        "points": [[geometry.xmin, geometry.ymin], [geometry.xmax, geometry.ymax]],
                        "group_id": None,
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                )
            else:
                shapes.append(
                    {
                        "label": label,
                        "points": [[x, y] for x, y in geometry.points],
                        "group_id": None,
                        "shape_type": "polygon",
                        "flags": {},
                    }
                )
            output_annotations.append(Annotation(image.id, remap[ann.category_id], geometry))
        doc = {
            "version": "CVDatasetconv 0.1.0",
            "flags": {},
            "shapes": shapes,
            "imagePath": image.file_name,
            "imageData": None,
            "imageHeight": image.height,
            "imageWidth": image.width,
        }
        json_name = Path(image.file_name).stem + ".json"
        if json_name.casefold() in image_output_names:
            raise OutputError(f"LabelMe output: JSON file {json_name!r} would collide with an image output")
        write_json(out_dir / json_name, doc)
        copy_image(image, out_dir / image.file_name)

    names = {c.id: c.name for c in dataset.categories}
    mapped_names = {c.name: remap[c.id] for c in used_categories}
    expected = build_expected(
        dataset,
        target_format=FORMAT,
        categories=output_categories,
        annotations=output_annotations,
    )
    return WriteResult(
        expected=expected,
        losses=losses,
        category_mapping=category_remap_losses(names, mapped_names),
    )
