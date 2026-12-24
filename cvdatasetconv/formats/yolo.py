"""YOLO detection/segmentation labels adapter."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..core import (
    IMAGE_EXTS,
    YOLO_TASKS,
    Annotation,
    Box,
    Category,
    Dataset,
    ImageInfo,
    InputError,
    Loss,
    OutputError,
    Polygon,
    UsageError,
    WriteOptions,
    WriteResult,
    box_to_polygon,
    geometry_bbox,
    image_size,
    validate_box,
    validate_polygon,
)
from .common import (
    attribute_losses,
    build_expected,
    copy_image,
    flatten_image_targets,
    load_labels_from_classes,
    metadata_losses,
)

FORMAT = "yolo"


def _number(token: str, where: str) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise InputError(f"{where}: expected a number, got {token!r}") from exc
    if not math.isfinite(value):
        raise InputError(f"{where}: expected a finite number, got {token!r}")
    return value


def _fmt(value: float) -> str:
    value = min(max(value, 0.0), 1.0)
    if abs(value) < 0.5e-10:
        value = 0.0
    return f"{value:.10f}"


def load(input_dir: Path) -> Dataset:
    images_dir = input_dir / "images"
    labels_dir = input_dir / "labels"
    classes_path = input_dir / "classes.txt"
    if not images_dir.is_dir():
        raise InputError(f"YOLO input is missing the images/ folder: {input_dir}")
    if not labels_dir.is_dir():
        raise InputError(f"YOLO input is missing the labels/ folder: {input_dir}")
    if not classes_path.is_file():
        raise InputError(f"YOLO input is missing classes.txt: {classes_path}")
    class_names = load_labels_from_classes(classes_path)

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        raise InputError(
            f"YOLO input has no supported images in {images_dir} "
            f"(supported: {', '.join(sorted(IMAGE_EXTS))})"
        )
    label_paths = {p.stem.casefold(): p for p in sorted(labels_dir.glob("*.txt")) if p.is_file()}

    images: list[ImageInfo] = []
    annotations: list[Annotation] = []
    seen_stems: dict[str, Path] = {}
    used_label_stems: set[str] = set()
    for image_path in image_paths:
        stem_key = image_path.stem.casefold()
        if stem_key in seen_stems:
            raise InputError(
                f"{image_path}: image stem {image_path.stem!r} collides with {seen_stems[stem_key]}; "
                "YOLO labels/<stem>.txt would be ambiguous"
            )
        seen_stems[stem_key] = image_path
        label_path = label_paths.get(stem_key)
        if label_path is None:
            raise InputError(
                f"{image_path}: missing labels/{image_path.stem}.txt; "
                "v1 requires a label file for every image (an empty file means no shapes)"
            )
        used_label_stems.add(stem_key)

        size = image_size(image_path)
        if size is None:
            raise InputError(
                f"{image_path}: cannot read image dimensions; YOLO sources need PNG/JPEG/BMP/GIF/WebP images"
            )
        width, height = size
        image_id = len(images) + 1
        images.append(ImageInfo(image_id, image_path.name, width, height, image_path.resolve()))

        try:
            text = label_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise InputError(f"cannot read YOLO label file {label_path}: {exc}") from exc
        file_task: str | None = None
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            where = f"{label_path}:{line_no}"
            tokens = line.split()
            try:
                class_index = int(tokens[0])
            except ValueError as exc:
                raise InputError(f"{where}: class id must be an integer, got {tokens[0]!r}") from exc
            if not 0 <= class_index < len(class_names):
                raise InputError(
                    f"{where}: class id {class_index} is out of range for {len(class_names)} classes"
                )
            values = [_number(token, where) for token in tokens[1:]]
            if len(values) == 4:
                row_task = "detect"
            elif len(values) >= 6 and len(values) % 2 == 0:
                row_task = "segment"
            else:
                raise InputError(
                    f"{where}: expected 4 normalized box values or at least 6 even normalized "
                    f"polygon values, got {len(values)} values"
                )
            if file_task is not None and file_task != row_task:
                raise InputError(f"{where}: mixes detection and segmentation rows in one label file")
            file_task = row_task

            if row_task == "detect":
                cx, cy, w, h = values
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    raise InputError(
                        f"{where}: detection values must satisfy 0<=cx,cy<=1 and 0<w,h<=1"
                    )
                geometry = validate_box(
                    Box((cx - w / 2) * width, (cy - h / 2) * height,
                        (cx + w / 2) * width, (cy + h / 2) * height),
                    width,
                    height,
                    where,
                )
            else:
                points = tuple((values[i] * width, values[i + 1] * height) for i in range(0, len(values), 2))
                geometry = validate_polygon(Polygon(points), width, height, where)
            annotations.append(Annotation(image_id, class_index + 1, geometry))

    extra = sorted(set(label_paths) - used_label_stems)
    if extra:
        first = label_paths[extra[0]]
        raise InputError(f"{first}: label file has no matching image in {images_dir}")

    categories = [Category(i + 1, name) for i, name in enumerate(class_names)]
    return Dataset(images, categories, annotations, FORMAT, {})


def write(dataset: Dataset, out_dir: Path, options: WriteOptions | None = None) -> WriteResult:
    options = options or WriteOptions()
    task_option = options.yolo_task
    if task_option not in YOLO_TASKS:
        raise UsageError(f"--yolo-task must be one of {', '.join(YOLO_TASKS)}, got {task_option!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not dataset.categories:
        raise OutputError("YOLO output needs at least one category (classes.txt cannot be empty)")
    label_names = flatten_image_targets(dataset, stem_ext=".txt", what="YOLO output")
    losses: list[Loss] = metadata_losses(dataset) + attribute_losses(dataset)
    notes: list[dict[str, Any]] = []

    has_polygon = any(isinstance(ann.geometry, Polygon) for ann in dataset.annotations)
    if task_option == "auto":
        task = "segment" if has_polygon else "detect"
        reason = "polygon annotations present" if has_polygon else "no polygon annotations present"
    else:
        task = task_option
        reason = f"forced by --yolo-task {task_option}"
    notes.append({"kind": "yolo_task_selected", "task": task, "reason": reason})

    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for image in dataset.images:
        copy_image(image, images_dir / image.file_name)

    class_index = {cat.id: i for i, cat in enumerate(dataset.categories)}
    category_name = {cat.id: cat.name for cat in dataset.categories}
    class_lines = [cat.name for cat in dataset.categories]
    try:
        (out_dir / "classes.txt").write_text("\n".join(class_lines) + ("\n" if class_lines else ""), encoding="utf-8", newline="\n")
    except OSError as exc:
        raise UsageError(f"cannot write classes.txt: {exc}") from exc

    by_image: dict[int, list[Annotation]] = defaultdict(list)
    for ann in dataset.annotations:
        by_image[ann.image_id].append(ann)

    expected_annotations: list[Annotation] = []
    box_polygon_images: list[str] = []
    box_polygon_count = 0
    for image in dataset.images:
        rows: list[str] = []
        for shape_index, ann in enumerate(by_image.get(image.id, []), start=1):
            label = category_name[ann.category_id]
            cls = class_index[ann.category_id]
            geometry = ann.geometry
            if task == "detect":
                if isinstance(geometry, Polygon):
                    box = geometry_bbox(geometry)
                    losses.append(
                        Loss(
                            "polygon_to_box",
                            "polygon was converted to its enclosing bounding box because YOLO "
                            "detection labels cannot store polygons",
                            image=image.file_name,
                            shape_index=shape_index,
                            label=label,
                            details={
                                "source_geometry": "polygon",
                                "target_geometry": "box",
                                "source_bbox_px": [box.xmin, box.ymin, box.xmax, box.ymax],
                                "output_box_px": [box.xmin, box.ymin, box.xmax, box.ymax],
                                "source_point_count": len(geometry.points),
                            },
                        )
                    )
                else:
                    box = geometry
                cx = (box.xmin + box.xmax) / 2.0 / image.width
                cy = (box.ymin + box.ymax) / 2.0 / image.height
                w = (box.xmax - box.xmin) / image.width
                h = (box.ymax - box.ymin) / image.height
                rows.append(f"{cls} {_fmt(cx)} {_fmt(cy)} {_fmt(w)} {_fmt(h)}")
                output_geometry = box
            else:
                if isinstance(geometry, Polygon):
                    output_geometry = geometry
                else:
                    output_geometry = box_to_polygon(geometry)
                    box_polygon_count += 1
                    if not box_polygon_images or box_polygon_images[-1] != image.file_name:
                        box_polygon_images.append(image.file_name)
                rows.append(
                    str(class_index[ann.category_id])
                    + " "
                    + " ".join(
                        value
                        for x, y in output_geometry.points
                        for value in (_fmt(x / image.width), _fmt(y / image.height))
                    )
                )
            expected_annotations.append(
                Annotation(image.id, class_index[ann.category_id] + 1, output_geometry)
            )

        label_path = labels_dir / (Path(label_names[image.id]).stem + ".txt")
        try:
            label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8", newline="\n")
        except OSError as exc:
            raise UsageError(f"cannot write YOLO label file {label_path}: {exc}") from exc

    if box_polygon_count:
        notes.append(
            {
                "kind": "boxes_encoded_as_polygons",
                "count": box_polygon_count,
                "images": box_polygon_images,
                "message": "YOLO segmentation labels have no box type; boxes were written as "
                "4-corner polygons with unchanged geometry",
            }
        )

    expected = build_expected(
        dataset,
        target_format=FORMAT,
        categories=[Category(i + 1, cat.name) for i, cat in enumerate(dataset.categories)],
        annotations=expected_annotations,
    )
    mapping = [
        {"source_id": cat.id, "name": cat.name, "output_id": class_index[cat.id]}
        for cat in dataset.categories
    ]
    return WriteResult(
        expected=expected,
        losses=losses,
        notes=notes,
        category_mapping=mapping,
        yolo_task=task,
    )
