"""Generate the synthetic sample datasets in samples/.

No real images or annotations are used. The script rewrites only the known
sample directories below samples/ and never reads a source dataset.
"""

from __future__ import annotations

import binascii
import json
import shutil
import struct
import zlib
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"

CATEGORIES = ["person", "car", "dog"]

# name, width, height, background RGB, list of (x0, y0, x1, y1, RGB) decorations
IMAGES: list[tuple[str, int, int, tuple[int, int, int], list[tuple[int, int, int, int, tuple[int, int, int]]]]] = [
    (
        "street.png", 320, 240, (235, 224, 200),
        [
            (0, 180, 320, 240, (85, 90, 96)),
            (140, 110, 306, 206, (200, 60, 50)),
            (155, 122, 290, 148, (180, 215, 235)),
            (40, 30, 111, 221, (60, 90, 180)),
            (55, 45, 95, 75, (235, 190, 150)),
            (0, 0, 320, 8, (120, 150, 180)),
        ],
    ),
    (
        "yard.png", 400, 300, (180, 220, 190),
        [
            (0, 210, 400, 300, (130, 170, 110)),
            (50, 70, 191, 201, (150, 100, 50)),
            (220, 100, 310, 220, (110, 70, 35)),
            (0, 0, 400, 10, (150, 180, 220)),
        ],
    ),
    (
        "market.png", 256, 192, (230, 200, 220),
        [
            (0, 140, 256, 192, (140, 130, 120)),
            (20, 40, 110, 140, (220, 150, 70)),
            (140, 55, 236, 140, (120, 170, 90)),
        ],
    ),
]

# Base annotations shared by LabelMe, COCO, and the Python-side fixture plan.
BASE_ANNOTATIONS: list[dict[str, Any]] = [
    {"image": "street.png", "label": "person", "kind": "box", "box": [40.5, 30.25, 110.75, 220.5]},
    {
        "image": "street.png", "label": "car", "kind": "polygon",
        "points": [[140.5, 110.0], [285.0, 110.25], [305.5, 190.0], [170.0, 205.75], [135.25, 165.5]],
    },
    {
        "image": "yard.png", "label": "dog", "kind": "polygon",
        "points": [[50.0, 80.0], [150.0, 70.5], [190.25, 140.0], [140.0, 200.0], [60.0, 180.5]],
    },
    {"image": "yard.png", "label": "dog", "kind": "box", "box": [220.0, 100.0, 310.0, 220.0]},
]


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", binascii.crc32(tag + data) & 0xFFFFFFFF)


def write_png(
    path: Path,
    width: int,
    height: int,
    background: tuple[int, int, int],
    rectangles: list[tuple[int, int, int, int, tuple[int, int, int]]],
) -> None:
    """Write a tiny synthetic RGB PNG using only the standard library."""
    pixels = bytearray(bytes(background) * (width * height))
    for x0, y0, x1, y1, color in rectangles:
        span = bytes(color) * (x1 - x0)
        for y in range(y0, y1):
            start = (y * width + x0) * 3
            pixels[start:start + len(span)] = span
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # PNG filter type: None
        raw.extend(pixels[y * width * 3:(y + 1) * width * 3])
    png = b"\x89PNG\r\n\x1a\n"
    png += _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def image_dimensions() -> dict[str, tuple[int, int]]:
    return {name: (w, h) for name, w, h, _, _ in IMAGES}


def _clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def _write_all_images(directory: Path) -> None:
    for name, width, height, background, rectangles in IMAGES:
        write_png(directory / name, width, height, background, rectangles)


def _json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _bbox_from_polygon(points: list[list[float]]) -> list[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _box_polygon(box: list[float]) -> list[list[float]]:
    x0, y0, x1, y1 = box
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _polygon_area(points: list[list[float]]) -> float:
    total = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def make_labelme() -> None:
    target = SAMPLES / "labelme"
    _clean_dir(target)
    _write_all_images(target)
    dims = image_dimensions()
    for name in dims:
        shapes = []
        for ann in BASE_ANNOTATIONS:
            if ann["image"] != name:
                continue
            if ann["kind"] == "box":
                x0, y0, x1, y1 = ann["box"]
                shapes.append({
                    "label": ann["label"],
                    "points": [[x0, y0], [x1, y1]],
                    "group_id": None,
                    "description": "",
                    "shape_type": "rectangle",
                    "flags": {},
                })
            else:
                shapes.append({
                    "label": ann["label"],
                    "points": [list(p) for p in ann["points"]],
                    "group_id": None,
                    "description": "",
                    "shape_type": "polygon",
                    "flags": {},
                })
        _json(target / (Path(name).stem + ".json"), {
            "version": "5.8.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": name,
            "imageData": None,
            "imageHeight": dims[name][1],
            "imageWidth": dims[name][0],
        })


def make_coco() -> None:
    target = SAMPLES / "coco"
    _clean_dir(target)
    _write_all_images(target / "images")
    dims = image_dimensions()
    image_ids = {name: i + 1 for i, name in enumerate(dims)}
    category_ids = {name: i + 1 for i, name in enumerate(CATEGORIES)}
    images = [
        {"id": image_ids[name], "file_name": name, "width": w, "height": h}
        for name, (w, h) in dims.items()
    ]
    annotations = []
    for index, ann in enumerate(BASE_ANNOTATIONS, start=1):
        if ann["kind"] == "box":
            x0, y0, x1, y1 = ann["box"]
            bbox = [x0, y0, x1 - x0, y1 - y0]
            segmentation: list[list[float]] = []
            area = (x1 - x0) * (y1 - y0)
        else:
            points = ann["points"]
            x0, y0, x1, y1 = _bbox_from_polygon(points)
            bbox = [x0, y0, x1 - x0, y1 - y0]
            segmentation = [[value for point in points for value in point]]
            area = _polygon_area(points)
        annotations.append({
            "id": index,
            "image_id": image_ids[ann["image"]],
            "category_id": category_ids[ann["label"]],
            "bbox": bbox,
            "segmentation": segmentation,
            "area": area,
            "iscrowd": 0,
        })
    doc = {
        "info": {"description": "Synthetic COCO sample for CVDatasetconv", "version": "1.0", "year": 2026},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": category_ids[name], "name": name, "supercategory": ""} for name in CATEGORIES],
    }
    _json(target / "annotations" / "instances.json", doc)


def _write_yolo_base(name: str) -> Path:
    target = SAMPLES / name
    _clean_dir(target)
    _write_all_images(target / "images")
    (target / "labels").mkdir(parents=True, exist_ok=True)
    (target / "classes.txt").write_text("\n".join(CATEGORIES) + "\n", encoding="utf-8", newline="\n")
    return target


def make_yolo_detect() -> None:
    target = _write_yolo_base("yolo-detect")
    dims = image_dimensions()
    rows: dict[str, list[str]] = {name: [] for name in dims}
    for ann in BASE_ANNOTATIONS:
        if ann["kind"] == "box":
            box = ann["box"]
        else:
            box = _bbox_from_polygon(ann["points"])
        w, h = dims[ann["image"]]
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
        bw, bh = (x1 - x0) / w, (y1 - y0) / h
        cls = CATEGORIES.index(ann["label"])
        rows[ann["image"]].append(f"{cls} {cx:.10f} {cy:.10f} {bw:.10f} {bh:.10f}")
    for name in dims:
        (target / "labels" / (Path(name).stem + ".txt")).write_text(
            "\n".join(rows[name]) + ("\n" if rows[name] else ""), encoding="utf-8", newline="\n"
        )


def make_yolo_segment() -> None:
    target = _write_yolo_base("yolo-segment")
    dims = image_dimensions()
    rows: dict[str, list[str]] = {name: [] for name in dims}
    for ann in BASE_ANNOTATIONS:
        points = ann["points"] if ann["kind"] == "polygon" else _box_polygon(ann["box"])
        w, h = dims[ann["image"]]
        cls = CATEGORIES.index(ann["label"])
        flat = " ".join(f"{coord:.10f}" for x, y in points for coord in (x / w, y / h))
        rows[ann["image"]].append(f"{cls} {flat}")
    for name in dims:
        (target / "labels" / (Path(name).stem + ".txt")).write_text(
            "\n".join(rows[name]) + ("\n" if rows[name] else ""), encoding="utf-8", newline="\n"
        )


def _voc_xml(path: Path, name: str, width: int, height: int, objects: list[tuple[str, int, int, int, int]]) -> None:
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "JPEGImages"
    ET.SubElement(root, "filename").text = name
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"
    for label, xmin, ymin, xmax, ymax in objects:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = label
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        box = ET.SubElement(obj, "bndbox")
        for tag, value in (("xmin", xmin), ("ymin", ymin), ("xmax", xmax), ("ymax", ymax)):
            ET.SubElement(box, tag).text = str(value)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def make_voc() -> None:
    target = SAMPLES / "voc"
    _clean_dir(target)
    _write_all_images(target / "JPEGImages")
    dims = image_dimensions()
    # VOC fixture is boxes-only; the car polygon is folded into one enclosing box.
    voc_objects: dict[str, list[tuple[str, int, int, int, int]]] = {name: [] for name in dims}
    for ann in BASE_ANNOTATIONS:
        if ann["kind"] == "box":
            box = ann["box"]
        else:
            box = _bbox_from_polygon(ann["points"])
        x0, y0, x1, y1 = box
        # Synthetic 1-based inclusive VOC boxes: enclosing integer pixel indices.
        xmin, ymin = max(1, int(x0) + 1), max(1, int(y0) + 1)
        xmax, ymax = int(-(-x1 // 1)), int(-(-y1 // 1))
        voc_objects[ann["image"]].append((ann["label"], xmin, ymin, xmax, ymax))
    for name, (w, h) in dims.items():
        _voc_xml(target / "Annotations" / (Path(name).stem + ".xml"), name, w, h, voc_objects[name])


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    make_labelme()
    make_coco()
    make_yolo_detect()
    make_yolo_segment()
    make_voc()
    print(f"Wrote synthetic samples under {SAMPLES}")


if __name__ == "__main__":
    main()
