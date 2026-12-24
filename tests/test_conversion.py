"""End-to-end conversion, coordinate, report, safety, and CLI tests."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from unittest import mock

from cvdatasetconv.cli import main
from cvdatasetconv.core import (
    Annotation,
    Box,
    Category,
    Dataset,
    ImageInfo,
    InputError,
    OutputError,
    Polygon,
    StrictLossError,
    UsageError,
    VerificationError,
)
from cvdatasetconv.formats import load_dataset
from cvdatasetconv.pipeline import convert_dataset
from cvdatasetconv.verify import verify_datasets
from tests.support import SAMPLES, copy_sample, hash_tree, load_json, sample_facts

SOURCE_DIRS = {
    "labelme": "labelme",
    "coco": "coco",
    "yolo": "yolo-segment",
    "voc": "voc",
}

# (from, to) -> {loss kind: count}; verified by test_all_twelve_directed_pairs.
LOSS_TABLE = {
    ("labelme", "coco"): {},
    ("labelme", "yolo"): {},
    ("labelme", "voc"): {"polygon_to_box": 2, "rounded_coordinates": 3},
    ("coco", "labelme"): {"metadata_dropped": 1},
    ("coco", "yolo"): {"metadata_dropped": 1},
    ("coco", "voc"): {"metadata_dropped": 1, "polygon_to_box": 2, "rounded_coordinates": 3},
    ("yolo", "labelme"): {},
    ("yolo", "coco"): {},
    ("yolo", "voc"): {"polygon_to_box": 4, "rounded_coordinates": 3},
    ("voc", "labelme"): {},
    ("voc", "coco"): {},
    ("voc", "yolo"): {},
}
NOTE_COUNTS = {
    ("labelme", "yolo"): 2,
    ("coco", "yolo"): 2,
    ("voc", "yolo"): 1,
}
YOLO_TASKS = {
    ("labelme", "yolo"): "segment",
    ("coco", "yolo"): "segment",
    ("voc", "yolo"): "detect",
}


def close_list(test: unittest.TestCase, actual, expected, places: int = 5) -> None:
    test.assertEqual(len(actual), len(expected), f"length mismatch: {actual!r} vs {expected!r}")
    for a, b in zip(actual, expected):
        if isinstance(b, (list, tuple)):
            close_list(test, a, b, places)
        else:
            test.assertAlmostEqual(a, b, places=places)


def xml_objects(path: Path) -> list[tuple[str, tuple[int, int, int, int]]]:
    root = ET.parse(path).getroot()
    result = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        assert box is not None
        result.append(
            (
                obj.findtext("name"),
                tuple(int(box.findtext(tag)) for tag in ("xmin", "ymin", "xmax", "ymax")),
            )
        )
    return result


class ConversionMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.all_samples_before = hash_tree(SAMPLES)

    @classmethod
    def tearDownClass(cls) -> None:
        after = hash_tree(SAMPLES)
        if after != cls.all_samples_before:
            raise AssertionError("samples/ was modified during the test run")

    def test_all_twelve_directed_pairs(self) -> None:
        facts = sample_facts()
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            for source_format in ("labelme", "coco", "yolo", "voc"):
                for target_format in ("labelme", "coco", "yolo", "voc"):
                    if source_format == target_format:
                        continue
                    with self.subTest(source=source_format, target=target_format):
                        source = SAMPLES / SOURCE_DIRS[source_format]
                        out = tmp / f"{source_format}-to-{target_format}"
                        outcome = convert_dataset(
                            source,
                            out,
                            source_format=source_format,
                            target_format=target_format,
                        )
                        report = load_json(out / "conversion-report.json")
                        self.assertEqual(report, outcome.report)
                        self.assertEqual(outcome.report_path, out / "conversion-report.json")
                        self.assertEqual(report["schema"], "cvdatasetconv.conversion-report/1")
                        self.assertEqual(report["source_format"], source_format)
                        self.assertEqual(report["target_format"], target_format)
                        self.assertTrue(report["generated_at"].endswith("Z"))
                        verification = report["verification"]
                        self.assertTrue(verification["passed"])
                        self.assertTrue(verification["shape_count_match"])
                        self.assertEqual(verification["source_shape_count"], facts["shapes"])
                        self.assertEqual(verification["output_shape_count"], facts["shapes"])
                        self.assertEqual(verification["images_checked"], facts["images"])
                        self.assertEqual(verification["shape_counts_by_image"], {"street.png": 2, "yard.png": 2})
                        self.assertEqual(verification["shape_counts_by_label"], facts["labels"])
                        self.assertGreater(verification["coordinates_checked"], 0)
                        self.assertLessEqual(verification["max_abs_coordinate_delta_px"], 0.001)
                        self.assertEqual(verification["tolerance_px"], 0.001)

                        expected_losses = LOSS_TABLE[(source_format, target_format)]
                        actual_losses = dict(Counter(loss["kind"] for loss in report["losses"]))
                        self.assertEqual(actual_losses, expected_losses)
                        self.assertEqual(len(report["notes"]), NOTE_COUNTS.get((source_format, target_format), 0))
                        self.assertEqual(report.get("yolo_task"), YOLO_TASKS.get((source_format, target_format)))
                        self.assertEqual(
                            {entry["name"] for entry in report["category_mapping"]},
                            {"person", "car", "dog"},
                        )

                        actual = load_dataset(target_format, out)
                        self.assertEqual(len(actual.images), facts["images"])
                        self.assertEqual(len(actual.annotations), facts["shapes"])
                        actual_labels = Counter()
                        cat_name = {c.id: c.name for c in actual.categories}
                        for ann in actual.annotations:
                            actual_labels[cat_name[ann.category_id]] += 1
                        self.assertEqual(dict(actual_labels), facts["labels"])

    def test_known_coordinates_in_raw_outputs(self) -> None:
        facts = sample_facts()
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)

            # LabelMe -> COCO
            out = tmp / "labelme-to-coco"
            convert_dataset(SAMPLES / "labelme", out, source_format="labelme", target_format="coco")
            doc = load_json(out / "annotations" / "instances.json")
            self.assertEqual(len(doc["images"]), 3)
            self.assertEqual(len(doc["annotations"]), 4)
            self.assertEqual(len(doc["categories"]), 3)
            image_ids = {img["file_name"]: img["id"] for img in doc["images"]}
            category_names = {cat["id"]: cat["name"] for cat in doc["categories"]}
            anns = [
                (category_names[ann["category_id"]], ann)
                for ann in doc["annotations"]
                if ann["image_id"] == image_ids["street.png"]
            ]
            self.assertEqual([name for name, _ in anns], ["person", "car"])
            person, car = anns[0][1], anns[1][1]
            close_list(self, person["bbox"], [40.5, 30.25, 70.25, 190.25])
            self.assertEqual(person["segmentation"], [])
            self.assertEqual(person["iscrowd"], 0)
            self.assertAlmostEqual(person["area"], 70.25 * 190.25)
            flat_car = [value for point in facts["street_car_polygon"] for value in point]
            close_list(self, car["segmentation"], [flat_car])
            close_list(self, car["bbox"], [135.25, 110.0, 170.25, 95.75])
            self.assertEqual([ann["id"] for ann in doc["annotations"]], [1, 2, 3, 4])
            market_id = image_ids["market.png"]
            self.assertFalse([a for a in doc["annotations"] if a["image_id"] == market_id])

            # COCO -> LabelMe
            out = tmp / "coco-to-labelme"
            outcome = convert_dataset(SAMPLES / "coco", out, source_format="coco", target_format="labelme")
            street_doc = load_json(out / "street.json")
            self.assertEqual(street_doc["imagePath"], "street.png")
            self.assertEqual((street_doc["imageWidth"], street_doc["imageHeight"]), (320, 240))
            self.assertEqual([s["shape_type"] for s in street_doc["shapes"]], ["rectangle", "polygon"])
            close_list(self, street_doc["shapes"][0]["points"], [[40.5, 30.25], [110.75, 220.5]])
            close_list(self, street_doc["shapes"][1]["points"], facts["street_car_polygon"])
            self.assertEqual([loss["kind"] for loss in outcome.report["losses"]], ["metadata_dropped"])

            # YOLO (segmentation sample) -> LabelMe: boxes are already 4-corner polygons in YOLO
            out = tmp / "yolo-to-labelme"
            outcome = convert_dataset(
                SAMPLES / "yolo-segment", out, source_format="yolo", target_format="labelme"
            )
            street_shapes = load_json(out / "street.json")["shapes"]
            self.assertEqual([s["shape_type"] for s in street_shapes], ["polygon", "polygon"])
            close_list(
                self,
                street_shapes[0]["points"],
                [[40.5, 30.25], [110.75, 30.25], [110.75, 220.5], [40.5, 220.5]],
                places=4,
            )
            close_list(self, street_shapes[1]["points"], facts["street_car_polygon"], places=4)
            self.assertEqual(outcome.report["losses"], [])
            self.assertEqual(outcome.report["notes"], [])

            # YOLO detection sample -> COCO (independent raw YOLO fixture)
            out = tmp / "yolo-detect-to-coco"
            outcome = convert_dataset(
                SAMPLES / "yolo-detect", out, source_format="yolo", target_format="coco"
            )
            doc = load_json(out / "annotations" / "instances.json")
            image_ids = {img["file_name"]: img["id"] for img in doc["images"]}
            cat_names = {cat["id"]: cat["name"] for cat in doc["categories"]}
            street = [
                (cat_names[a["category_id"]], a) for a in doc["annotations"] if a["image_id"] == image_ids["street.png"]
            ]
            self.assertEqual([name for name, _ in street], ["person", "car"])
            close_list(self, street[0][1]["bbox"], [40.5, 30.25, 70.25, 190.25])
            close_list(self, street[1][1]["bbox"], [135.25, 110.0, 170.25, 95.75])
            self.assertEqual(outcome.report["losses"], [])

            # LabelMe -> VOC: polygons become enclosing boxes, rounding is explicit
            out = tmp / "labelme-to-voc"
            outcome = convert_dataset(SAMPLES / "labelme", out, source_format="labelme", target_format="voc")
            self.assertEqual(
                xml_objects(out / "Annotations" / "street.xml"),
                [("person", (41, 31, 111, 221)), ("car", (136, 111, 306, 206))],
            )
            self.assertEqual(
                xml_objects(out / "Annotations" / "yard.xml"),
                [("dog", (51, 71, 191, 200)), ("dog", (221, 101, 310, 220))],
            )
            self.assertEqual(xml_objects(out / "Annotations" / "market.xml"), [])
            losses = outcome.report["losses"]
            car_box = [x for x in losses if x["kind"] == "polygon_to_box" and x["image"] == "street.png"]
            self.assertEqual(len(car_box), 1)
            self.assertEqual(car_box[0]["label"], "car")
            self.assertEqual(car_box[0]["shape_index"], 2)
            self.assertEqual(car_box[0]["details"]["source_geometry"], "polygon")
            self.assertEqual(car_box[0]["details"]["target_geometry"], "box")
            close_list(self, car_box[0]["details"]["source_bbox_px"], [135.25, 110.0, 305.5, 205.75])
            self.assertEqual(car_box[0]["details"]["output_box_px"], [135.0, 110.0, 306.0, 206.0])
            self.assertEqual(car_box[0]["details"]["output_bbox_voc"], [136, 111, 306, 206])
            rounded = [x for x in losses if x["kind"] == "rounded_coordinates" and x["image"] == "street.png"]
            self.assertEqual(len(rounded), 2)
            person_round = [x for x in rounded if x["label"] == "person"][0]
            self.assertEqual(person_round["details"]["output_box_px"], [40.0, 30.0, 111.0, 221.0])
            self.assertEqual(person_round["details"]["max_abs_delta_px"], 0.5)
            self.assertEqual(person_round["details"]["output_bbox_voc"], [41, 31, 111, 221])

            # VOC -> YOLO: auto selects detection; no polygons exist in the VOC sample
            out = tmp / "voc-to-yolo"
            outcome = convert_dataset(SAMPLES / "voc", out, source_format="voc", target_format="yolo")
            self.assertEqual(outcome.report["yolo_task"], "detect")
            self.assertEqual((out / "classes.txt").read_text(encoding="utf-8"), "person\ncar\ndog\n")
            rows = (out / "labels" / "street.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 2)
            tokens = [row.split() for row in rows]
            self.assertTrue(all(len(row) == 5 for row in tokens))
            self.assertEqual((tokens[0][0], tokens[1][0]), ("0", "1"))
            close_list(self, [float(v) for v in tokens[0][1:]], [0.2359375, 0.5229166667, 0.221875, 0.7958333333])
            close_list(self, [float(v) for v in tokens[1][1:]], [0.6890625, 0.6583333333, 0.534375, 0.4])
            self.assertEqual((out / "labels" / "market.txt").read_text(encoding="utf-8"), "")
            self.assertEqual(outcome.report["losses"], [])
            self.assertEqual(outcome.report["notes"][0]["task"], "detect")

    def test_yolo_task_options_losses_notes_and_strict(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            # Auto picks segment for polygons, encodes boxes as 4-point polygons (not a loss).
            out = tmp / "auto"
            outcome = convert_dataset(
                SAMPLES / "labelme", out, source_format="labelme", target_format="yolo"
            )
            self.assertEqual(outcome.report["yolo_task"], "segment")
            self.assertEqual(outcome.report["losses"], [])
            self.assertEqual([n["kind"] for n in outcome.report["notes"]], ["yolo_task_selected", "boxes_encoded_as_polygons"])
            self.assertEqual(outcome.report["notes"][1]["count"], 2)
            rows = (out / "labels" / "street.txt").read_text(encoding="utf-8").splitlines()
            # Box -> 4-point polygon: 1 class + 8 coords. 5-point polygon: 1 + 10 coords.
            self.assertEqual([len(row.split()) for row in rows], [9, 11])

            # Forced detection downgrades both polygons to enclosing boxes.
            out = tmp / "detect"
            outcome = convert_dataset(
                SAMPLES / "labelme",
                out,
                source_format="labelme",
                target_format="yolo",
                yolo_task="detect",
            )
            losses = outcome.report["losses"]
            self.assertEqual(dict(Counter(loss["kind"] for loss in losses)), {"polygon_to_box": 2})
            self.assertEqual(
                [(loss["image"], loss["shape_index"], loss["label"]) for loss in losses],
                [("street.png", 2, "car"), ("yard.png", 1, "dog")],
            )
            car = losses[0]["details"]
            close_list(self, car["source_bbox_px"], [135.25, 110.0, 305.5, 205.75])
            close_list(self, car["output_box_px"], [135.25, 110.0, 305.5, 205.75])
            actual = load_dataset("yolo", out)
            self.assertTrue(all(isinstance(ann.geometry, Box) for ann in actual.annotations))
            self.assertEqual(len(actual.annotations), 4)
            self.assertTrue(all(len(row.split()) == 5 for row in (out / "labels" / "street.txt").read_text().splitlines()))

            # Strict refuses lossy YOLO detection before publishing anything.
            case = tmp / "strict-case"
            case.mkdir()
            strict_out = case / "out"
            with self.assertRaises(StrictLossError) as ctx:
                convert_dataset(
                    SAMPLES / "labelme",
                    strict_out,
                    source_format="labelme",
                    target_format="yolo",
                    yolo_task="detect",
                    strict=True,
                )
            self.assertIn("polygon_to_box", str(ctx.exception))
            self.assertFalse(strict_out.exists())
            self.assertEqual(list(case.iterdir()), [])

            # Strict succeeds when there are no losses.
            no_loss = convert_dataset(
                SAMPLES / "labelme",
                tmp / "strict-ok",
                source_format="labelme",
                target_format="coco",
                strict=True,
            )
            self.assertEqual(no_loss.report["losses"], [])

            # Explicit segment on a box-only dataset encodes boxes as polygons.
            out = tmp / "segment-boxes"
            outcome = convert_dataset(
                SAMPLES / "voc",
                out,
                source_format="voc",
                target_format="yolo",
                yolo_task="segment",
            )
            self.assertEqual(outcome.report["yolo_task"], "segment")
            self.assertEqual(outcome.report["losses"], [])
            kinds = [note["kind"] for note in outcome.report["notes"]]
            self.assertEqual(kinds, ["yolo_task_selected", "boxes_encoded_as_polygons"])
            self.assertEqual(outcome.report["notes"][1]["count"], 4)
            rows = (out / "labels" / "street.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual([len(row.split()) for row in rows], [9, 9])

    def test_invalid_task_options_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            with self.assertRaises(UsageError):
                convert_dataset(
                    SAMPLES / "labelme", tmp / "a", source_format="labelme", target_format="yolo", yolo_task="classify"
                )
            with self.assertRaises(UsageError):
                convert_dataset(
                    SAMPLES / "labelme", tmp / "b", source_format="labelme", target_format="coco", yolo_task="segment"
                )
            self.assertEqual(list(tmp.iterdir()), [])

    def test_chained_conversion_and_report_file_is_ignored_by_readers(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            coco_out = tmp / "coco-mid"
            convert_dataset(SAMPLES / "labelme", coco_out, source_format="labelme", target_format="coco")
            # coco_out contains conversion-report.json; COCO reader must pick annotations/instances.json.
            labelme_out = tmp / "labelme-end"
            outcome = convert_dataset(coco_out, labelme_out, source_format="coco", target_format="labelme")
            self.assertEqual(outcome.report["verification"]["output_shape_count"], 4)
            # labelme_out contains conversion-report.json; LabelMe reader must ignore it.
            loaded = load_dataset("labelme", labelme_out)
            self.assertEqual(len(loaded.annotations), 4)
            self.assertEqual(len(loaded.images), 3)
            labels = {c.id: c.name for c in loaded.categories}
            self.assertEqual(Counter(labels[a.category_id] for a in loaded.annotations), {"person": 1, "car": 1, "dog": 2})
            # YOLO reader also ignores a report sitting next to classes.txt.
            yolo_out = tmp / "yolo-end"
            outcome = convert_dataset(coco_out, yolo_out, source_format="coco", target_format="yolo")
            self.assertEqual(outcome.report["yolo_task"], "segment")
            self.assertEqual(len(load_dataset("yolo", yolo_out).annotations), 4)


class VerificationTests(unittest.TestCase):
    def _base(self) -> Dataset:
        return Dataset(
            images=[ImageInfo(1, "a.png", 100, 100)],
            categories=[Category(1, "cat")],
            annotations=[Annotation(1, 1, Box(10.0, 20.0, 40.0, 60.0))],
        )

    def test_matching_datasets_pass(self) -> None:
        stats = verify_datasets(self._base(), self._base())
        self.assertEqual(stats.annotations_checked, 1)
        self.assertEqual(stats.images_checked, 1)
        self.assertEqual(stats.coordinates_checked, 4)
        self.assertEqual(stats.max_abs_coordinate_delta_px, 0.0)

    def test_coordinate_mismatch_fails(self) -> None:
        actual = self._base()
        actual.annotations[0] = Annotation(1, 1, Box(10.01, 20.0, 40.0, 60.0))
        with self.assertRaises(VerificationError) as ctx:
            verify_datasets(self._base(), actual)
        self.assertIn("coordinate delta", str(ctx.exception))
        self.assertIn("a.png / cat shape 1", str(ctx.exception))

    def test_coordinate_delta_at_tolerance_passes(self) -> None:
        actual = self._base()
        actual.annotations[0] = Annotation(1, 1, Box(10.0009, 20.0, 40.0, 60.0))
        stats = verify_datasets(self._base(), actual)
        self.assertAlmostEqual(stats.max_abs_coordinate_delta_px, 0.0009)

    def test_shape_count_mismatch_fails(self) -> None:
        actual = self._base()
        actual.annotations.append(Annotation(1, 1, Box(50.0, 50.0, 70.0, 70.0)))
        with self.assertRaises(VerificationError) as ctx:
            verify_datasets(self._base(), actual)
        self.assertIn("shape count", str(ctx.exception))

    def test_label_count_mismatch_fails(self) -> None:
        actual = self._base()
        actual.categories = [Category(1, "cat"), Category(2, "dog")]
        with self.assertRaises(VerificationError) as ctx:
            verify_datasets(self._base(), actual)
        self.assertIn("unexpected categories", str(ctx.exception))

    def test_geometry_kind_mismatch_fails(self) -> None:
        actual = self._base()
        actual.annotations[0] = Annotation(1, 1, Polygon(((10.0, 20.0), (40.0, 20.0), (40.0, 60.0), (10.0, 60.0))))
        with self.assertRaises(VerificationError) as ctx:
            verify_datasets(self._base(), actual)
        self.assertIn("expected geometry box, got polygon", str(ctx.exception))

    def test_image_and_category_mismatches_fail(self) -> None:
        actual = self._base()
        actual.images = []
        with self.assertRaises(VerificationError) as ctx:
            verify_datasets(self._base(), actual)
        self.assertIn("missing images", str(ctx.exception))

        actual = self._base()
        actual.images[0] = ImageInfo(1, "a.png", 101, 100)
        with self.assertRaises(VerificationError) as ctx:
            verify_datasets(self._base(), actual)
        self.assertIn("expected size 100x100, got 101x100", str(ctx.exception))

    def test_polygon_coordinates_are_all_checked(self) -> None:
        ds = Dataset(
            images=[ImageInfo(1, "p.png", 100, 100)],
            categories=[Category(1, "triangle")],
            annotations=[Annotation(1, 1, Polygon(((10.0, 10.0), (50.0, 10.0), (30.0, 40.0))))],
        )
        stats = verify_datasets(ds, ds)
        self.assertEqual(stats.coordinates_checked, 6)
        self.assertEqual(stats.shape_counts_by_label, {"triangle": 1})


class SafetyAndCliTests(unittest.TestCase):
    def test_existing_output_and_output_inside_input_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            data = copy_sample(tmp, "labelme", "data")
            before = hash_tree(data)
            existing = tmp / "existing"
            existing.mkdir()
            marker = existing / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaises(OutputError) as ctx:
                convert_dataset(data, existing, source_format="labelme", target_format="coco")
            self.assertIn("already exists", str(ctx.exception))
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
            self.assertFalse((existing / "conversion-report.json").exists())

            inside = data / "nested-output"
            with self.assertRaises(OutputError) as ctx:
                convert_dataset(data, inside, source_format="labelme", target_format="coco")
            self.assertIn("must not be inside the input", str(ctx.exception))
            self.assertFalse(inside.exists())
            with self.assertRaises(OutputError):
                convert_dataset(data, data, source_format="labelme", target_format="coco")
            self.assertEqual(hash_tree(data), before)

    def test_missing_or_non_directory_input(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            with self.assertRaises(InputError):
                convert_dataset(tmp / "missing", tmp / "out", source_format="labelme", target_format="coco")
            file_input = tmp / "file.txt"
            file_input.write_text("x", encoding="utf-8")
            with self.assertRaises(InputError):
                convert_dataset(file_input, tmp / "out2", source_format="labelme", target_format="coco")

    def test_failed_verification_removes_staging_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            case = tmp / "case"
            case.mkdir()
            out = case / "out"
            with mock.patch(
                "cvdatasetconv.pipeline.verify_datasets", side_effect=VerificationError("forced mismatch")
            ):
                with self.assertRaises(VerificationError):
                    convert_dataset(SAMPLES / "labelme", out, source_format="labelme", target_format="coco")
            self.assertFalse(out.exists())
            self.assertEqual(list(case.iterdir()), [])

    def test_failed_writer_removes_staging_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            case = tmp / "case"
            case.mkdir()
            out = case / "out"
            with mock.patch("cvdatasetconv.pipeline.write_dataset", side_effect=OutputError("disk full")):
                with self.assertRaises(OutputError):
                    convert_dataset(SAMPLES / "labelme", out, source_format="labelme", target_format="coco")
            self.assertFalse(out.exists())
            self.assertEqual(list(case.iterdir()), [])

    def test_cli_exit_codes_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main([
                    "convert", str(SAMPLES / "labelme"), "--from", "labelme", "--to", "coco", "-o", str(tmp / "ok")
                ])
            self.assertEqual(code, 0)
            self.assertEqual(stderr.getvalue(), "")
            text = stdout.getvalue()
            self.assertIn("Converted labelme -> coco: 4 shape(s) across 3 image(s)", text)
            self.assertIn("Verified: 4 source shape(s) = 4 output shape(s)", text)
            self.assertIn("Losses reported: none", text)
            self.assertIn("conversion-report.json", text)

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main([
                    "convert", str(SAMPLES / "labelme"), "--from", "labelme", "--to", "coco", "-o", str(tmp / "ok")
                ])
            self.assertEqual(code, 2)
            self.assertIn("already exists", stderr.getvalue())

            strict_out = tmp / "strict"
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main([
                    "convert", str(SAMPLES / "labelme"), "--from", "labelme", "--to", "voc",
                    "-o", str(strict_out), "--strict",
                ])
            self.assertEqual(code, 1)
            self.assertIn("strict mode refused", stderr.getvalue())
            self.assertIn("polygon_to_box", stderr.getvalue())
            self.assertFalse(strict_out.exists())

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main([
                    "convert", str(tmp / "missing"), "--from", "labelme", "--to", "coco", "-o", str(tmp / "nope")
                ])
            self.assertEqual(code, 2)
            self.assertIn("does not exist", stderr.getvalue())

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main([
                    "convert", str(SAMPLES / "labelme"), "--from", "labelme", "--to", "coco",
                    "-o", str(tmp / "nope2"), "--yolo-task", "detect",
                ])
            self.assertEqual(code, 2)
            self.assertIn("--yolo-task only applies when --to yolo", stderr.getvalue())

            # argparse errors exit with code 2.
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                main(["convert", str(SAMPLES / "labelme"), "--from", "bogus", "--to", "coco", "-o", str(tmp / "x")])
            self.assertEqual(ctx.exception.code, 2)

            # --version exits 0 and prints the version.
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit) as ctx:
                main(["--version"])
            self.assertEqual(ctx.exception.code, 0)
            self.assertIn("0.1.0", stdout.getvalue())

    def test_summary_prints_losses_notes_and_yolo_task(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main([
                    "convert", str(SAMPLES / "labelme"), "--from", "labelme", "--to", "yolo",
                    "--yolo-task", "detect", "-o", str(tmp / "out"),
                ])
            self.assertEqual(code, 0)
            text = stdout.getvalue()
            self.assertIn("YOLO task: detect", text)
            self.assertIn("Losses reported: 2", text)
            self.assertIn("polygon_to_box: 2", text)
            self.assertIn("YOLO task detect: forced by --yolo-task detect", text)
            self.assertEqual(stderr.getvalue(), "")

    def test_staged_output_has_same_bytes_as_original_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "out"
            convert_dataset(SAMPLES / "coco", out, source_format="coco", target_format="labelme")
            for name in ("street.png", "yard.png", "market.png"):
                self.assertEqual((out / name).read_bytes(), (SAMPLES / "coco" / "images" / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
