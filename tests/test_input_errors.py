"""Malformed-input and core geometry tests. All fixtures are copied samples or tiny synthetic data."""

from __future__ import annotations

import shutil
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from cvdatasetconv.core import (
    Box,
    InputError,
    Polygon,
    box_to_polygon,
    clean_file_name,
    geometry_bbox,
    geometry_coords,
    image_size,
    polygon_area,
    snap_integer,
    validate_box,
    validate_polygon,
)
from cvdatasetconv.formats import load_dataset
from tests.support import SAMPLES, copy_sample, edit_json


def _delete(mapping, key) -> None:
    del mapping[key]


def _xml_edit(path: Path, change) -> None:
    tree = ET.parse(path)
    root = tree.getroot()
    change(root)
    tree.write(path, encoding="utf-8", xml_declaration=True)


class InputErrorTests(unittest.TestCase):
    def assert_load_error(self, fmt: str, sample: str, mutate, fragment: str) -> None:
        with tempfile.TemporaryDirectory() as temp:
            src = copy_sample(Path(temp), sample, "data")
            mutate(src)
            with self.assertRaises(InputError) as ctx:
                load_dataset(fmt, src)
            self.assertIn(fragment.casefold(), str(ctx.exception).casefold())

    # ---------------------------------------------------------------- LabelMe
    def test_labelme_errors(self) -> None:
        cases = []

        cases.append(("invalid JSON", "invalid JSON", lambda s: (s / "street.json").write_text("{bad", encoding="utf-8")))
        cases.append((
            "unsupported circle", "unsupported LabelMe shape_type 'circle'",
            lambda s: edit_json(s / "street.json", lambda d: d["shapes"][0].__setitem__("shape_type", "circle")),
        ))
        cases.append((
            "rectangle with 3 points", "exactly 2 opposite-corner",
            lambda s: edit_json(s / "street.json", lambda d: d["shapes"][0]["points"].append([1, 2])),
        ))
        cases.append((
            "polygon with 2 points", "at least 3 distinct points",
            lambda s: edit_json(s / "street.json", lambda d: d["shapes"][1].__setitem__("points", [[1, 2], [3, 4]])),
        ))
        cases.append((
            "zero-area polygon", "zero area",
            lambda s: edit_json(
                s / "street.json",
                lambda d: d["shapes"][1].__setitem__("points", [[10, 10], [20, 20], [30, 30]]),
            ),
        ))
        cases.append((
            "out-of-bounds box", "outside image bounds",
            lambda s: edit_json(s / "street.json", lambda d: d["shapes"][0].__setitem__("points", [[40, 30], [400, 220]])),
        ))
        cases.append(("missing image", "does not resolve", lambda s: (s / "street.png").unlink()))
        cases.append((
            "declared size mismatch", "disagrees with actual image size",
            lambda s: (s / "street.png").write_bytes((s / "market.png").read_bytes()),
        ))
        cases.append((
            "duplicate image basename", "unique image basenames",
            lambda s: (s / "duplicate.json").write_bytes((s / "street.json").read_bytes()),
        ))
        cases.append((
            "missing shapes", "missing or invalid 'shapes'",
            lambda s: edit_json(s / "street.json", lambda d: _delete(d, "shapes")),
        ))
        cases.append((
            "non-numeric point", "expected a finite number",
            lambda s: edit_json(s / "street.json", lambda d: d["shapes"][0]["points"][0].__setitem__(0, "left")),
        ))
        cases.append((
            "empty label", "non-empty string",
            lambda s: edit_json(s / "street.json", lambda d: d["shapes"][0].__setitem__("label", "")),
        ))
        cases.append((
            "missing imagePath", "missing or invalid 'imagePath'",
            lambda s: edit_json(s / "street.json", lambda d: _delete(d, "imagePath")),
        ))
        for name, fragment, mutate in cases:
            with self.subTest(case=name):
                self.assert_load_error("labelme", "labelme", mutate, fragment)

    def test_labelme_empty_directory_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            empty = Path(temp) / "empty"
            empty.mkdir()
            with self.assertRaises(InputError) as ctx:
                load_dataset("labelme", empty)
            self.assertIn("no .json annotation files", str(ctx.exception))

    # -------------------------------------------------------------------- COCO
    def test_coco_errors(self) -> None:
        rel = Path("annotations") / "instances.json"
        cases = [
            ("invalid JSON", "invalid JSON", lambda s: (s / rel).write_text("{bad", encoding="utf-8")),
            ("missing image file", "was not found", lambda s: (s / "images" / "street.png").unlink()),
            (
                "unknown image id", "unknown image_id",
                lambda s: edit_json(s / rel, lambda d: d["annotations"][0].__setitem__("image_id", 999)),
            ),
            (
                "unknown category id", "unknown category_id",
                lambda s: edit_json(s / rel, lambda d: d["annotations"][0].__setitem__("category_id", 999)),
            ),
            (
                "RLE segmentation", "RLE",
                lambda s: edit_json(
                    s / rel,
                    lambda d: d["annotations"][0].__setitem__("segmentation", {"counts": "abc", "size": [240, 320]}),
                ),
            ),
            (
                "multi-part polygon", "multi-part segmentation",
                lambda s: edit_json(
                    s / rel,
                    lambda d: d["annotations"][1].__setitem__("segmentation", [[10, 10, 20, 10, 15, 20], [1, 1, 2, 1, 2, 2]]),
                ),
            ),
            (
                "keypoints", "keypoints are not supported",
                lambda s: edit_json(s / rel, lambda d: d["annotations"][0].__setitem__("keypoints", [10, 20, 2])),
            ),
            (
                "odd polygon numbers", "flat list of x,y numbers",
                lambda s: edit_json(s / rel, lambda d: d["annotations"][1].__setitem__("segmentation", [[10, 20, 30]])),
            ),
            (
                "zero bbox width", "width and height must be > 0",
                lambda s: edit_json(s / rel, lambda d: d["annotations"][0]["bbox"].__setitem__(2, 0)),
            ),
            (
                "out-of-bounds bbox", "outside image bounds",
                lambda s: edit_json(s / rel, lambda d: d["annotations"][0].__setitem__("bbox", [300, 10, 50, 20])),
            ),
            (
                "duplicate image filename", "unique basenames",
                lambda s: edit_json(
                    s / rel, lambda d: d["images"].append({**d["images"][0], "id": len(d["images"]) + 1})
                ),
            ),
            (
                "duplicate category name", "duplicate category name",
                lambda s: edit_json(s / rel, lambda d: d["categories"][1].__setitem__("name", "person")),
            ),
            (
                "missing categories", "missing or invalid 'categories'",
                lambda s: edit_json(s / rel, lambda d: _delete(d, "categories")),
            ),
            (
                "invalid image size", "expected a positive integer",
                lambda s: edit_json(s / rel, lambda d: d["images"][0].__setitem__("width", 0)),
            ),
            (
                "non-object annotation", "expected a JSON object",
                lambda s: edit_json(s / rel, lambda d: d["annotations"].append("not-an-object")),
            ),
        ]
        for name, fragment, mutate in cases:
            with self.subTest(case=name):
                self.assert_load_error("coco", "coco", mutate, fragment)

    def test_coco_missing_annotation_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            src = copy_sample(Path(temp), "coco", "data")
            (src / "annotations" / "instances.json").unlink()
            with self.assertRaises(InputError) as ctx:
                load_dataset("coco", src)
            self.assertIn("has no annotation JSON", str(ctx.exception))

    # -------------------------------------------------------------------- YOLO
    def test_yolo_errors(self) -> None:
        street_labels = Path("labels") / "street.txt"
        cases = [
            ("missing classes.txt", "missing classes.txt", lambda s: (s / "classes.txt").unlink()),
            ("empty classes.txt", "classes file is empty", lambda s: (s / "classes.txt").write_text("\n\n", encoding="utf-8")),
            (
                "duplicate class label", "duplicate label",
                lambda s: (s / "classes.txt").write_text("person\nperson\ndog\n", encoding="utf-8"),
            ),
            ("missing labels folder", "missing the labels/", lambda s: shutil.rmtree(s / "labels")),
            (
                "extra label file without image", "no matching image",
                lambda s: (s / "images" / "street.png").unlink(),
            ),
            (
                "unreadable image header", "cannot read image dimensions",
                lambda s: (s / "images" / "street.png").write_bytes(b"not a png"),
            ),
            (
                "missing label file", "missing labels/yard.txt",
                lambda s: (s / "labels" / "yard.txt").unlink(),
            ),
            (
                "non-integer class id", "class id must be an integer",
                lambda s: (s / street_labels).write_text("cat 0.5 0.5 0.2 0.2\n", encoding="utf-8"),
            ),
            (
                "class id out of range", "out of range",
                lambda s: (s / street_labels).write_text("9 0.5 0.5 0.2 0.2\n", encoding="utf-8"),
            ),
            (
                "wrong value count", "got 3 values",
                lambda s: (s / street_labels).write_text("0 0.5 0.5 0.2\n", encoding="utf-8"),
            ),
            (
                "odd polygon value count", "got 7 values",
                lambda s: (s / street_labels).write_text("0 0.1 0.1 0.2 0.1 0.2 0.2 0.1\n", encoding="utf-8"),
            ),
            (
                "mixed rows in one label file", "mixes detection and segmentation",
                lambda s: (s / street_labels).write_text(
                    (s / street_labels).read_text(encoding="utf-8") + "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
                ),
            ),
            (
                "zero-area polygon", "zero area",
                lambda s: (s / street_labels).write_text("0 0.1 0.1 0.2 0.2 0.3 0.3\n", encoding="utf-8"),
            ),
            (
                "duplicate image stem", "collides",
                lambda s: (s / "images" / "street.jpg").write_bytes((s / "images" / "street.png").read_bytes()),
            ),
        ]
        for name, fragment, mutate in cases:
            with self.subTest(case=name):
                self.assert_load_error("yolo", "yolo-segment", mutate, fragment)

        with self.subTest(case="detect cx out of range"):
            self.assert_load_error(
                "yolo", "yolo-detect",
                lambda s: (s / street_labels).write_text("0 1.2 0.5 0.2 0.2\n1 0.5 0.5 0.2 0.2\n", encoding="utf-8"),
                "0<=cx,cy<=1",
            )
        with self.subTest(case="detect box outside image"):
            self.assert_load_error(
                "yolo", "yolo-detect",
                lambda s: (s / street_labels).write_text("0 0.1 0.5 0.8 0.5\n", encoding="utf-8"),
                "outside image bounds",
            )

    def test_yolo_closed_polygon_is_accepted_without_duplicate_vertex(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            src = copy_sample(Path(temp), "yolo-segment", "data")
            path = src / "labels" / "street.txt"
            lines = path.read_text(encoding="utf-8").splitlines()
            parts = lines[1].split()
            parts.extend(parts[1:3])  # append a copy of the first x,y point
            lines[1] = " ".join(parts)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            dataset = load_dataset("yolo", src)
            self.assertEqual(len(dataset.annotations), 4)
            car = dataset.annotations[1]
            self.assertIsInstance(car.geometry, Polygon)
            self.assertEqual(len(car.geometry.points), 5)

    # --------------------------------------------------------------------- VOC
    def test_voc_errors(self) -> None:
        street_xml = Path("Annotations") / "street.xml"
        cases = [
            ("invalid XML", "invalid VOC XML", lambda s: (s / street_xml).write_text("<annotation><broken", encoding="utf-8")),
            (
                "segmented masks", "<segmented>1</segmented>",
                lambda s: _xml_edit(s / street_xml, lambda r: r.find("segmented").__setattr__("text", "1")),
            ),
            (
                "missing bndbox", "missing <bndbox>",
                lambda s: _xml_edit(s / street_xml, lambda r: r.find("object").remove(r.find("object").find("bndbox"))),
            ),
            (
                "non-integer coordinate", "expected an integer",
                lambda s: _xml_edit(s / street_xml, lambda r: r.find("object").find("bndbox").find("xmin").__setattr__("text", "40.5")),
            ),
            (
                "zero-based xmin", "outside VOC pixel bounds",
                lambda s: _xml_edit(s / street_xml, lambda r: r.find("object").find("bndbox").find("xmin").__setattr__("text", "0")),
            ),
            (
                "xmax beyond width", "outside VOC pixel bounds",
                lambda s: _xml_edit(s / street_xml, lambda r: r.find("object").find("bndbox").find("xmax").__setattr__("text", "999")),
            ),
            (
                "reversed x range", "xmin<=xmax",
                lambda s: _xml_edit(
                    s / street_xml,
                    lambda r: (
                        r.find("object").find("bndbox").find("xmin").__setattr__("text", "100"),
                        r.find("object").find("bndbox").find("xmax").__setattr__("text", "20"),
                    ),
                ),
            ),
            (
                "missing filename", "missing or empty <filename>",
                lambda s: _xml_edit(s / street_xml, lambda r: r.remove(r.find("filename"))),
            ),
            (
                "missing size", "missing <size> element",
                lambda s: _xml_edit(s / street_xml, lambda r: r.remove(r.find("size"))),
            ),
            (
                "wrong root element", "root element must be <annotation>",
                lambda s: _xml_edit(s / street_xml, lambda r: setattr(r, "tag", "notannotation")),
            ),
            (
                "missing object name", "missing or empty <name>",
                lambda s: _xml_edit(
                    s / street_xml, lambda r: r.find("object").remove(r.find("object").find("name"))
                ),
            ),
            ("missing image file", "was not found in JPEGImages", lambda s: (s / "JPEGImages" / "street.png").unlink()),
            (
                "declared size mismatch", "disagrees with actual image size",
                lambda s: (s / "JPEGImages" / "street.png").write_bytes((s / "JPEGImages" / "yard.png").read_bytes()),
            ),
        ]
        for name, fragment, mutate in cases:
            with self.subTest(case=name):
                self.assert_load_error("voc", "voc", mutate, fragment)

    def test_voc_folder_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            src = copy_sample(Path(temp), "voc", "data")
            for item in (src / "Annotations").iterdir():
                item.unlink()
            with self.assertRaises(InputError) as ctx:
                load_dataset("voc", src)
            self.assertIn("no XML annotation files", str(ctx.exception))

            (src / "Annotations").rmdir()
            with self.assertRaises(InputError) as ctx:
                load_dataset("voc", src)
            self.assertIn("missing the Annotations/ folder", str(ctx.exception))


class CoreGeometryTests(unittest.TestCase):
    def test_validate_box(self) -> None:
        box = validate_box(Box(10, 20, 40, 60), 100, 100, "test")
        self.assertEqual(box, Box(10.0, 20.0, 40.0, 60.0))
        # Tiny floating noise just outside the bounds is clamped, not treated as out of bounds.
        clamped = validate_box(Box(-1e-10, 0, 100.00000000001, 100), 100, 100, "test")
        self.assertEqual(clamped, Box(0.0, 0.0, 100.0, 100.0))
        for bad in (
            Box(10, 10, 10, 20),
            Box(10, 10, 20, 10),
            Box(-1, 10, 20, 20),
            Box(10, 10, 101, 20),
            Box(float("nan"), 10, 20, 20),
            Box(10, 10, float("inf"), 20),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(InputError):
                    validate_box(bad, 100, 100, "test")

    def test_validate_polygon(self) -> None:
        closed = validate_polygon(Polygon(((10, 10), (30, 10), (30, 30), (10, 10))), 100, 100, "test")
        self.assertEqual(closed.points, ((10.0, 10.0), (30.0, 10.0), (30.0, 30.0)))
        with self.assertRaises(InputError):
            validate_polygon(Polygon(((10, 10), (20, 20))), 100, 100, "test")
        with self.assertRaises(InputError):
            validate_polygon(Polygon(((10, 10), (20, 20), (30, 30))), 100, 100, "test")
        with self.assertRaises(InputError):
            validate_polygon(Polygon(((10, 10), (20, 10), (200, 10), (20, 30))), 100, 100, "test")

    def test_geometry_helpers(self) -> None:
        box = Box(10, 20, 40, 60)
        poly = box_to_polygon(box)
        self.assertEqual(poly.points, ((10, 20), (40, 20), (40, 60), (10, 60)))
        self.assertEqual(geometry_bbox(poly), box)
        self.assertEqual(geometry_coords(box), (10, 20, 40, 60))
        self.assertEqual(len(geometry_coords(poly)), 8)
        self.assertEqual(polygon_area(poly.points), 1200.0)
        self.assertEqual(snap_integer(10.00000001), 10.0)
        self.assertEqual(snap_integer(10.0001), 10.0001)
        self.assertEqual(clean_file_name("C:\\data\\nested/cat.png", "file_name"), "cat.png")
        with self.assertRaises(InputError):
            clean_file_name("  ", "file_name")

    def test_image_size_headers(self) -> None:
        self.assertEqual(image_size(SAMPLES / "labelme" / "street.png"), (320, 240))
        self.assertIsNone(image_size(SAMPLES / "labelme" / "does-not-exist.png"))
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            gif = tmp / "x.gif"
            gif.write_bytes(b"GIF89a" + struct.pack("<HH", 12, 34) + b"\x00" * 10)
            self.assertEqual(image_size(gif), (12, 34))
            bmp = tmp / "x.bmp"
            bmp.write_bytes(b"BM" + b"\x00" * 12 + struct.pack("<I", 40) + struct.pack("<ii", -20, 15) + b"\x00" * 10)
            self.assertEqual(image_size(bmp), (20, 15))
            junk = tmp / "junk.png"
            junk.write_bytes(b"not an image")
            self.assertIsNone(image_size(junk))


if __name__ == "__main__":
    unittest.main()
