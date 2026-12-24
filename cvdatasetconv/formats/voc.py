"""Pascal VOC detection XML adapter (bbox only)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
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
    OutputError,
    Polygon,
    WriteOptions,
    WriteResult,
    clean_file_name,
    geometry_bbox,
    image_size,
    snap_integer,
    validate_box,
)
from .common import (
    attribute_losses,
    build_expected,
    category_remap_losses,
    copy_image,
    flatten_image_targets,
    metadata_losses,
)

FORMAT = "voc"


def _text(element: ET.Element, tag: str) -> str | None:
    child = element.find(tag)
    if child is None or child.text is None:
        return None
    return child.text.strip()


def _parse_int(value: Any, where: str) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, int):
            return value
        text = str(value).strip()
        if not text or not (text.isdigit() or (text[0] in "+-" and text[1:].isdigit())):
            raise ValueError
        return int(text)
    except (TypeError, ValueError, IndexError) as exc:
        raise InputError(f"{where}: expected an integer, got {value!r}") from exc


def _resolve_image(annotations_dir: Path, raw_name: str, file_name: str) -> Path:
    root = annotations_dir.parent
    candidates = [
        root / "JPEGImages" / raw_name.replace("\\", "/"),
        root / "JPEGImages" / file_name,
        root / raw_name.replace("\\", "/"),
        root / file_name,
        annotations_dir / file_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise InputError(
        f"{annotations_dir}: image {raw_name!r} was not found in JPEGImages/ (or next to the XML)"
    )


def load(input_dir: Path) -> Dataset:
    annotations_dir = input_dir / "Annotations"
    if not annotations_dir.is_dir():
        raise InputError(f"VOC input is missing the Annotations/ folder: {input_dir}")
    xml_paths = sorted(p for p in annotations_dir.glob("*.xml") if p.is_file())
    if not xml_paths:
        raise InputError(f"VOC input has no XML annotation files in {annotations_dir}")

    images: list[ImageInfo] = []
    categories: list[Category] = []
    by_label: dict[str, Category] = {}
    annotations: list[Annotation] = []
    seen_names: dict[str, Path] = {}
    seen_xml_stems: dict[str, Path] = {}

    for xml_path in xml_paths:
        try:
            root = ET.parse(xml_path).getroot()
        except (ET.ParseError, OSError) as exc:
            raise InputError(f"{xml_path}: invalid VOC XML: {exc}") from exc
        if root.tag != "annotation":
            raise InputError(f"{xml_path}: root element must be <annotation>, got <{root.tag}>")
        raw_name = _text(root, "filename")
        if not raw_name:
            raise InputError(f"{xml_path}: missing or empty <filename>")
        file_name = clean_file_name(raw_name, f"{xml_path}: filename")
        key = file_name.casefold()
        if key in seen_names:
            raise InputError(
                f"{xml_path}: image file name {file_name!r} duplicates {seen_names[key]}; "
                "flat image output needs unique basenames"
            )
        seen_names[key] = xml_path
        size = root.find("size")
        if size is None:
            raise InputError(f"{xml_path}: missing <size> element")
        width = _parse_int(_text(size, "width"), f"{xml_path}: size/width")
        height = _parse_int(_text(size, "height"), f"{xml_path}: size/height")
        if width <= 0 or height <= 0:
            raise InputError(f"{xml_path}: image size must be positive, got {width}x{height}")
        segmented_text = _text(root, "segmented")
        if segmented_text is not None:
            segmented = _parse_int(segmented_text, f"{xml_path}: segmented")
            if segmented != 0:
                raise InputError(
                    f"{xml_path}: <segmented>1</segmented> uses VOC segmentation masks, "
                    "which are not supported in v1"
                )

        image_path = _resolve_image(annotations_dir, raw_name, file_name)
        actual = image_size(image_path)
        if actual is not None and actual != (width, height):
            raise InputError(
                f"{xml_path}: declared size {width}x{height} disagrees with actual image size "
                f"{actual[0]}x{actual[1]} for {image_path}"
            )
        image_id = len(images) + 1
        images.append(ImageInfo(image_id, file_name, width, height, image_path))
        stem_key = Path(file_name).stem.casefold()
        if stem_key in seen_xml_stems:
            raise InputError(
                f"{xml_path}: image stem {Path(file_name).stem!r} collides with {seen_xml_stems[stem_key]}; "
                "VOC XML files named after the image stem would be ambiguous"
            )
        seen_xml_stems[stem_key] = xml_path

        for index, obj in enumerate(root.findall("object")):
            where = f"{xml_path}: object[{index}]"
            name = _text(obj, "name")
            if not name:
                raise InputError(f"{where}: missing or empty <name>")
            bndbox = obj.find("bndbox")
            if bndbox is None:
                raise InputError(f"{where}: missing <bndbox>; objects without boxes (for example masks) are unsupported")
            xmin = _parse_int(_text(bndbox, "xmin"), f"{where}: bndbox/xmin")
            ymin = _parse_int(_text(bndbox, "ymin"), f"{where}: bndbox/ymin")
            xmax = _parse_int(_text(bndbox, "xmax"), f"{where}: bndbox/xmax")
            ymax = _parse_int(_text(bndbox, "ymax"), f"{where}: bndbox/ymax")
            if xmin < 1 or ymin < 1 or xmax > width or ymax > height:
                raise InputError(
                    f"{where}: bndbox ({xmin},{ymin},{xmax},{ymax}) is outside VOC pixel bounds "
                    f"1..{width} x 1..{height}"
                )
            if xmax < xmin or ymax < ymin:
                raise InputError(
                    f"{where}: bndbox must satisfy xmin<=xmax and ymin<=ymax, "
                    f"got ({xmin},{ymin},{xmax},{ymax})"
                )
            # VOC uses 1-based inclusive pixel indices; canonical boxes use 0-based edges.
            geometry = validate_box(
                Box(xmin - 1.0, ymin - 1.0, float(xmax), float(ymax)), width, height, where
            )

            attrs: dict[str, Any] = {}
            pose = _text(obj, "pose")
            if pose and pose.lower() != "unspecified":
                attrs["pose"] = pose
            for tag in ("truncated", "difficult"):
                raw = _text(obj, tag)
                if raw is None:
                    continue
                value = _parse_int(raw, f"{where}: {tag}")
                if value not in (0, 1):
                    raise InputError(f"{where}: {tag} must be 0 or 1, got {value}")
                if value == 1:
                    attrs[tag] = 1

            if name not in by_label:
                category = Category(len(categories) + 1, name)
                categories.append(category)
                by_label[name] = category
            annotations.append(Annotation(image_id, by_label[name].id, geometry, attrs))

    return Dataset(images, categories, annotations, FORMAT, {})


def _quantize_box(box: Box, width: int, height: int) -> tuple[Box, tuple[int, int, int, int]]:
    """Convert a 0-based continuous box to a 1-based inclusive integer VOC box."""
    xmin = max(1, min(width, math.floor(snap_integer(box.xmin)) + 1))
    ymin = max(1, min(height, math.floor(snap_integer(box.ymin)) + 1))
    xmax = max(1, min(width, math.ceil(snap_integer(box.xmax))))
    ymax = max(1, min(height, math.ceil(snap_integer(box.ymax))))
    if xmax < xmin:
        xmax = xmin
    if ymax < ymin:
        ymax = ymin
    return Box(float(xmin - 1), float(ymin - 1), float(xmax), float(ymax)), (xmin, ymin, xmax, ymax)


def _delta_details(before: Box, after: Box) -> dict[str, Any]:
    deltas = {
        "xmin": after.xmin - before.xmin,
        "ymin": after.ymin - before.ymin,
        "xmax": after.xmax - before.xmax,
        "ymax": after.ymax - before.ymax,
    }
    return {
        "source_box_px": [before.xmin, before.ymin, before.xmax, before.ymax],
        "output_box_px": [after.xmin, after.ymin, after.xmax, after.ymax],
        "delta_px": deltas,
        "max_abs_delta_px": max(abs(v) for v in deltas.values()),
    }


def write(dataset: Dataset, out_dir: Path, options: WriteOptions | None = None) -> WriteResult:
    options = options or WriteOptions()
    annotations_dir = out_dir / "Annotations"
    images_dir = out_dir / "JPEGImages"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    xml_names = flatten_image_targets(dataset, stem_ext=".xml", what="VOC output")
    losses: list[Loss] = metadata_losses(dataset) + attribute_losses(dataset)

    by_image: dict[int, list[Annotation]] = defaultdict(list)
    for ann in dataset.annotations:
        by_image[ann.image_id].append(ann)
    used_ids = {ann.category_id for ann in dataset.annotations}
    used_categories = [c for c in dataset.categories if c.id in used_ids]
    for cat in dataset.categories:
        if cat.id not in used_ids:
            losses.append(
                Loss(
                    "unused_category_dropped",
                    f"category {cat.name!r} has no annotations and VOC XML has no category list to hold it",
                    details={"category": cat.name, "source_id": cat.id},
                )
            )
    remap = {cat.id: i + 1 for i, cat in enumerate(used_categories)}
    label_by_id = {cat.id: cat.name for cat in used_categories}
    output_categories = [Category(remap[c.id], c.name) for c in used_categories]
    expected_annotations: list[Annotation] = []

    for image in dataset.images:
        copy_image(image, images_dir / image.file_name)
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = "JPEGImages"
        ET.SubElement(root, "filename").text = image.file_name
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(image.width)
        ET.SubElement(size, "height").text = str(image.height)
        ET.SubElement(size, "depth").text = "3"
        ET.SubElement(root, "segmented").text = "0"

        for shape_index, ann in enumerate(by_image.get(image.id, []), start=1):
            pre_quantization = geometry_bbox(ann.geometry)
            quantized, (xmin_i, ymin_i, xmax_i, ymax_i) = _quantize_box(
                pre_quantization, image.width, image.height
            )
            label = label_by_id[ann.category_id]
            if isinstance(ann.geometry, Polygon):
                losses.append(
                    Loss(
                        "polygon_to_box",
                        "polygon was converted to its enclosing bounding box because Pascal VOC "
                        "XML cannot store polygons",
                        image=image.file_name,
                        shape_index=shape_index,
                        label=label,
                        details={
                            "source_geometry": "polygon",
                            "target_geometry": "box",
                            "source_bbox_px": [
                                pre_quantization.xmin,
                                pre_quantization.ymin,
                                pre_quantization.xmax,
                                pre_quantization.ymax,
                            ],
                            "output_box_px": [
                                quantized.xmin,
                                quantized.ymin,
                                quantized.xmax,
                                quantized.ymax,
                            ],
                            "output_bbox_voc": [xmin_i, ymin_i, xmax_i, ymax_i],
                            "source_point_count": len(ann.geometry.points),
                        },
                    )
                )
            if any(
                abs(a - b) > 1e-6
                for a, b in zip(
                    (pre_quantization.xmin, pre_quantization.ymin, pre_quantization.xmax, pre_quantization.ymax),
                    (quantized.xmin, quantized.ymin, quantized.xmax, quantized.ymax),
                )
            ):
                details = _delta_details(pre_quantization, quantized)
                details["output_bbox_voc"] = [xmin_i, ymin_i, xmax_i, ymax_i]
                losses.append(
                    Loss(
                        "rounded_coordinates",
                        "box edges were rounded outward to VOC's integer 1-based inclusive pixel grid",
                        image=image.file_name,
                        shape_index=shape_index,
                        label=label,
                        details=details,
                    )
                )

            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = label
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            bndbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bndbox, "xmin").text = str(xmin_i)
            ET.SubElement(bndbox, "ymin").text = str(ymin_i)
            ET.SubElement(bndbox, "xmax").text = str(xmax_i)
            ET.SubElement(bndbox, "ymax").text = str(ymax_i)
            expected_annotations.append(Annotation(image.id, remap[ann.category_id], quantized))

        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        xml_path = annotations_dir / (Path(xml_names[image.id]).stem + ".xml")
        try:
            tree.write(xml_path, encoding="utf-8", xml_declaration=True)
        except OSError as exc:
            raise OutputError(f"cannot write VOC XML {xml_path}: {exc}") from exc

    expected = build_expected(
        dataset,
        target_format=FORMAT,
        categories=output_categories,
        annotations=expected_annotations,
    )
    names = {c.id: c.name for c in dataset.categories}
    return WriteResult(
        expected=expected,
        losses=losses,
        category_mapping=category_remap_losses(names, {c.name: remap[c.id] for c in used_categories}),
    )
