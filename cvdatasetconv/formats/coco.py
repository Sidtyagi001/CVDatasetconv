"""COCO detection/instance-segmentation JSON adapter (bbox + single polygons)."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..core import (
    Annotation,
    Box,
    Category,
    Dataset,
    ImageInfo,
    InputError,
    Loss,
    Polygon,
    WriteOptions,
    WriteResult,
    clean_file_name,
    geometry_bbox,
    image_size,
    polygon_area,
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

FORMAT = "coco"
REPORT_NAME = "conversion-report.json"
_OUTPUT_JSON = Path("annotations") / "instances.json"
_ANN_KEYS = {"id", "image_id", "category_id", "bbox", "segmentation", "area", "iscrowd", "keypoints"}


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InputError(f"{where}: expected a finite number, got {value!r}")
    return float(value)


def _positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InputError(f"{where}: expected a positive integer, got {value!r}")
    return value


def _int_id(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{where}: expected an integer id, got {value!r}")
    return value


def _find_annotation_file(input_dir: Path) -> Path:
    for candidate in (input_dir / "annotations" / "instances.json", input_dir / "instances.json"):
        if candidate.is_file():
            return candidate
    candidates = [
        p for p in sorted(input_dir.rglob("*.json")) if p.is_file() and p.name != REPORT_NAME
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise InputError(
            f"COCO input has no annotation JSON (expected annotations/instances.json, "
            f"instances.json, or exactly one JSON file): {input_dir}"
        )
    raise InputError(
        f"COCO input has multiple candidate JSON files; use annotations/instances.json or "
        f"instances.json: {', '.join(str(p) for p in candidates)}"
    )


def _resolve_image(annotation_file: Path, raw_name: str, file_name: str) -> Path:
    raw = raw_name.replace("\\", "/")
    parents = [annotation_file.parent, annotation_file.parent.parent]
    candidates = [base / "images" / raw for base in parents] + [base / raw for base in parents]
    candidates += [base / "images" / file_name for base in parents]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise InputError(
        f"{annotation_file}: image file {raw_name!r} was not found under an 'images' folder "
        f"next to the JSON or its parent"
    )


def load(input_dir: Path) -> Dataset:
    annotation_file = _find_annotation_file(input_dir)
    doc = read_json(annotation_file, "COCO")
    if not isinstance(doc, dict):
        raise InputError(f"{annotation_file}: COCO document must be a JSON object")
    for key in ("images", "annotations", "categories"):
        if not isinstance(doc.get(key), list):
            raise InputError(f"{annotation_file}: missing or invalid {key!r} list")

    images: list[ImageInfo] = []
    image_ids: dict[int, int] = {}
    seen_names: dict[str, str] = {}
    for index, item in enumerate(doc["images"]):
        where = f"{annotation_file}: images[{index}]"
        if not isinstance(item, dict):
            raise InputError(f"{where}: expected a JSON object")
        old_id = _int_id(item.get("id"), f"{where}.id")
        if old_id in image_ids:
            raise InputError(f"{where}: duplicate image id {old_id}")
        raw_name = item.get("file_name")
        if not isinstance(raw_name, str):
            raise InputError(f"{where}: 'file_name' must be a string")
        file_name = clean_file_name(raw_name, f"{where}.file_name")
        if file_name.casefold() in seen_names:
            raise InputError(
                f"{where}: image basename {file_name!r} duplicates {seen_names[file_name.casefold()]!r}; "
                "flat images/ output needs unique basenames"
            )
        seen_names[file_name.casefold()] = file_name
        width = _positive_int(item.get("width"), f"{where}.width")
        height = _positive_int(item.get("height"), f"{where}.height")
        image_path = _resolve_image(annotation_file, raw_name, file_name)
        actual = image_size(image_path)
        if actual is not None and actual != (width, height):
            raise InputError(
                f"{where}: declared image size {width}x{height} disagrees with actual image size "
                f"{actual[0]}x{actual[1]} for {image_path}"
            )
        new_id = len(images) + 1
        image_ids[old_id] = new_id
        images.append(ImageInfo(new_id, file_name, width, height, image_path))

    categories: list[Category] = []
    category_ids: dict[int, int] = {}
    seen_labels: dict[str, int] = {}
    for index, item in enumerate(doc["categories"]):
        where = f"{annotation_file}: categories[{index}]"
        if not isinstance(item, dict):
            raise InputError(f"{where}: expected a JSON object")
        old_id = _int_id(item.get("id"), f"{where}.id")
        if old_id in category_ids:
            raise InputError(f"{where}: duplicate category id {old_id}")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise InputError(f"{where}: 'name' must be a non-empty string")
        if name in seen_labels:
            raise InputError(
                f"{where}: duplicate category name {name!r} (ids {seen_labels[name]} and {old_id}); "
                "name-based targets would be ambiguous"
            )
        seen_labels[name] = old_id
        new_id = len(categories) + 1
        category_ids[old_id] = new_id
        categories.append(Category(new_id, name))

    annotations: list[Annotation] = []
    for index, item in enumerate(doc["annotations"]):
        where = f"{annotation_file}: annotations[{index}]"
        if not isinstance(item, dict):
            raise InputError(f"{where}: expected a JSON object")
        old_image = _int_id(item.get("image_id"), f"{where}.image_id")
        old_category = _int_id(item.get("category_id"), f"{where}.category_id")
        if old_image not in image_ids:
            raise InputError(f"{where}: unknown image_id {old_image}")
        if old_category not in category_ids:
            raise InputError(f"{where}: unknown category_id {old_category}")
        image = images[image_ids[old_image] - 1]

        keypoints = item.get("keypoints")
        if keypoints not in (None, []) and not (isinstance(keypoints, list) and not keypoints):
            raise InputError(f"{where}: keypoints are not supported in v1")

        iscrowd = item.get("iscrowd", 0)
        if isinstance(iscrowd, bool) or iscrowd not in (0, 1):
            raise InputError(f"{where}: iscrowd must be 0 or 1, got {iscrowd!r}")

        segmentation = item.get("segmentation")
        geometry = None
        if isinstance(segmentation, dict):
            raise InputError(
                f"{where}: RLE/compressed segmentation is not supported in v1; "
                "only bbox and uncompressed polygon segmentation are accepted"
            )
        if segmentation is not None and not isinstance(segmentation, list):
            raise InputError(f"{where}: 'segmentation' must be a list or RLE object")
        if isinstance(segmentation, list) and len(segmentation) > 0:
            if len(segmentation) != 1:
                raise InputError(
                    f"{where}: multi-part segmentation ({len(segmentation)} polygons) is not supported in v1"
                )
            flat = segmentation[0]
            if not isinstance(flat, list) or len(flat) < 6 or len(flat) % 2 != 0:
                raise InputError(
                    f"{where}: polygon segmentation must be a flat list of x,y numbers with at least 3 points"
                )
            nums = [_number(v, f"{where}.segmentation[0][{i}]") for i, v in enumerate(flat)]
            points = tuple((nums[i], nums[i + 1]) for i in range(0, len(nums), 2))
            geometry = validate_polygon(Polygon(points), image.width, image.height, where)
        if geometry is None:
            bbox = item.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise InputError(f"{where}: 'bbox' must be [x, y, width, height]")
            x, y, w, h = [_number(v, f"{where}.bbox[{i}]") for i, v in enumerate(bbox)]
            if w <= 0 or h <= 0:
                raise InputError(f"{where}: bbox width and height must be > 0, got {w:g} and {h:g}")
            geometry = validate_box(Box(x, y, x + w, y + h), image.width, image.height, where)

        attrs: dict[str, Any] = {}
        if iscrowd == 1:
            attrs["iscrowd"] = 1
        if item.get("score") is not None:
            attrs["score"] = item["score"]
        for key, value in item.items():
            if key not in _ANN_KEYS and key != "score" and value not in (None, "", [], {}):
                attrs[key] = value
        annotations.append(
            Annotation(image_ids[old_image], category_ids[old_category], geometry, attrs)
        )

    meta: dict[str, Any] = {}
    for key, value in doc.items():
        if key not in ("images", "annotations", "categories") and value not in (None, "", [], {}):
            meta[key] = value
    return Dataset(images, categories, annotations, FORMAT, meta)


def write(dataset: Dataset, out_dir: Path, options: WriteOptions | None = None) -> WriteResult:
    options = options or WriteOptions()
    out_dir.mkdir(parents=True, exist_ok=True)
    names = flatten_image_targets(dataset, what="COCO output")
    losses: list[Loss] = metadata_losses(dataset) + attribute_losses(dataset)

    image_remap = {image.id: i + 1 for i, image in enumerate(dataset.images)}
    category_remap = {cat.id: i + 1 for i, cat in enumerate(dataset.categories)}
    category_name = {cat.id: cat.name for cat in dataset.categories}

    for image in dataset.images:
        copy_image(image, out_dir / "images" / names[image.id])

    coco_images = [
        {"id": image_remap[image.id], "file_name": image.file_name, "width": image.width, "height": image.height}
        for image in dataset.images
    ]
    coco_categories = [
        {"id": category_remap[cat.id], "name": cat.name, "supercategory": ""}
        for cat in dataset.categories
    ]

    by_image: dict[int, list] = defaultdict(list)
    for ann in dataset.annotations:
        by_image[ann.image_id].append(ann)
    coco_annotations: list[dict[str, Any]] = []
    expected_annotations: list[Annotation] = []
    next_ann_id = 1
    for image in dataset.images:
        for ann in by_image.get(image.id, []):
            bbox = geometry_bbox(ann.geometry)
            bbox_xywh = [bbox.xmin, bbox.ymin, bbox.xmax - bbox.xmin, bbox.ymax - bbox.ymin]
            if isinstance(ann.geometry, Polygon):
                flat = [coordinate for point in ann.geometry.points for coordinate in point]
                segmentation = [flat]
                area = polygon_area(ann.geometry.points)
            else:
                segmentation = []
                area = (bbox.xmax - bbox.xmin) * (bbox.ymax - bbox.ymin)
            coco_annotations.append(
                {
                    "id": next_ann_id,
                    "image_id": image_remap[image.id],
                    "category_id": category_remap[ann.category_id],
                    "bbox": bbox_xywh,
                    "segmentation": segmentation,
                    "area": area,
                    "iscrowd": 0,
                }
            )
            next_ann_id += 1
            expected_annotations.append(
                Annotation(image_remap[image.id], category_remap[ann.category_id], ann.geometry)
            )

    doc = {
        "info": {
            "description": "Converted by CVDatasetconv",
            "version": "0.1.0",
            "year": 2026,
        },
        "licenses": [],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": coco_categories,
    }
    write_json(out_dir / _OUTPUT_JSON, doc)

    expected = build_expected(
        dataset,
        target_format=FORMAT,
        categories=[Category(category_remap[c.id], c.name) for c in dataset.categories],
        annotations=expected_annotations,
        images=[
            ImageInfo(image_remap[image.id], image.file_name, image.width, image.height)
            for image in dataset.images
        ],
    )
    return WriteResult(
        expected=expected,
        losses=losses,
        category_mapping=category_remap_losses(category_name, {c.name: category_remap[c.id] for c in dataset.categories}),
    )
