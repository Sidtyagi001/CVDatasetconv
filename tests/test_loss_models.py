"""Loss-reporting tests for metadata, annotation attributes, unused categories, and strict mode."""

from __future__ import annotations

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from cvdatasetconv.core import StrictLossError
from cvdatasetconv.formats import load_dataset
from cvdatasetconv.pipeline import convert_dataset
from tests.support import SAMPLES, copy_sample, edit_json


def _edit_xml(path: Path, change) -> None:
    tree = ET.parse(path)
    root = tree.getroot()
    change(root)
    tree.write(path, encoding="utf-8", xml_declaration=True)


class LossReportingTests(unittest.TestCase):
    def test_labelme_document_metadata_and_shape_attributes_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            src = copy_sample(tmp, "labelme", "data")

            def mutate(doc) -> None:
                doc["flags"] = {"reviewed": True}
                doc["custom_note"] = "keep"
                doc["imageData"] = "aGVsbG8="
                shape = doc["shapes"][0]
                shape["group_id"] = 7
                shape["flags"] = {"occluded": True}
                shape["description"] = "partial"
                shape["extra"] = {"a": 1}

            edit_json(src / "street.json", mutate)
            outcome = convert_dataset(src, tmp / "out", source_format="labelme", target_format="coco")
            losses = outcome.report["losses"]
            self.assertEqual(len(losses), 7)
            metadata = {item["details"]["key"]: item for item in losses if item["kind"] == "metadata_dropped"}
            self.assertEqual(set(metadata), {"flags", "custom_note", "imageData"})
            self.assertEqual(metadata["flags"]["details"]["value"], {"reviewed": True})
            self.assertEqual(metadata["imageData"]["details"]["value"], "<embedded image data omitted>")

            attributes = [item for item in losses if item["kind"] == "attribute_dropped"]
            self.assertEqual(
                {item["details"]["attribute"]: item["details"]["value"] for item in attributes},
                {"group_id": 7, "flags": {"occluded": True}, "description": "partial", "extra": {"a": 1}},
            )
            for item in attributes:
                self.assertEqual(item["image"], "street.png")
                self.assertEqual(item["shape_index"], 1)
                self.assertEqual(item["label"], "person")

            # Dropped metadata/attributes do not affect geometry verification.
            self.assertTrue(outcome.report["verification"]["passed"])
            self.assertEqual(outcome.report["verification"]["output_shape_count"], 4)
            self.assertEqual(outcome.report["notes"], [])

    def test_coco_attributes_and_unused_category_reported_where_lost(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            src = copy_sample(tmp, "coco", "data")

            def mutate(doc) -> None:
                doc["annotations"][0]["iscrowd"] = 1
                doc["annotations"][0]["score"] = 0.87
                doc["annotations"][2]["extra_info"] = "keep?"
                doc["categories"].append({"id": 4, "name": "unused-thing", "supercategory": ""})

            edit_json(src / "annotations" / "instances.json", mutate)

            # LabelMe has no category list, so the unused category is reported lost.
            lm_out = convert_dataset(src, tmp / "labelme", source_format="coco", target_format="labelme")
            losses = lm_out.report["losses"]
            attr = {
                item["details"]["attribute"]: item
                for item in losses
                if item["kind"] == "attribute_dropped"
            }
            self.assertEqual(set(attr), {"iscrowd", "score", "extra_info"})
            self.assertEqual(attr["iscrowd"]["details"]["value"], 1)
            self.assertEqual(attr["score"]["details"]["value"], 0.87)
            self.assertEqual(attr["extra_info"]["image"], "yard.png")
            unused = [item for item in losses if item["kind"] == "unused_category_dropped"]
            self.assertEqual(len(unused), 1)
            self.assertEqual(unused[0]["details"]["category"], "unused-thing")
            self.assertEqual(
                sum(1 for item in losses if item["kind"] == "metadata_dropped"), 1
            )
            self.assertEqual(len(losses), 5)
            loaded = load_dataset("labelme", tmp / "labelme")
            self.assertEqual({c.name for c in loaded.categories}, {"person", "car", "dog"})
            self.assertTrue(lm_out.report["verification"]["passed"])

            # YOLO keeps the full classes.txt list, so the unused category is preserved as a class.
            yolo_out = convert_dataset(src, tmp / "yolo", source_format="coco", target_format="yolo")
            self.assertEqual(len(yolo_out.report["losses"]), 4)
            self.assertFalse(any(item["kind"] == "unused_category_dropped" for item in yolo_out.report["losses"]))
            self.assertEqual(
                (tmp / "yolo" / "classes.txt").read_text(encoding="utf-8"),
                "person\ncar\ndog\nunused-thing\n",
            )
            loaded_yolo = load_dataset("yolo", tmp / "yolo")
            self.assertEqual([c.name for c in loaded_yolo.categories], ["person", "car", "dog", "unused-thing"])
            self.assertEqual(len(loaded_yolo.annotations), 4)
            self.assertEqual(yolo_out.report["category_mapping"][-1]["output_id"], 3)
            self.assertTrue(yolo_out.report["verification"]["passed"])

    def test_voc_nondefault_object_attributes_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            src = copy_sample(tmp, "voc", "data")

            def mutate(root: ET.Element) -> None:
                obj = root.find("object")
                assert obj is not None
                obj.find("pose").text = "Left"
                obj.find("truncated").text = "1"
                obj.find("difficult").text = "1"

            _edit_xml(src / "Annotations" / "yard.xml", mutate)
            outcome = convert_dataset(src, tmp / "out", source_format="voc", target_format="coco")
            losses = outcome.report["losses"]
            self.assertEqual(len(losses), 3)
            self.assertTrue(all(item["kind"] == "attribute_dropped" for item in losses))
            self.assertEqual(
                {item["details"]["attribute"]: item["details"]["value"] for item in losses},
                {"pose": "Left", "truncated": 1, "difficult": 1},
            )
            for item in losses:
                self.assertEqual(item["image"], "yard.png")
                self.assertEqual(item["shape_index"], 1)
                self.assertEqual(item["label"], "dog")
            self.assertTrue(outcome.report["verification"]["passed"])
            output_doc = load_dataset("coco", tmp / "out")
            self.assertEqual(len(output_doc.annotations), 4)

    def test_strict_refuses_metadata_only_loss_without_publishing(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            case = tmp / "case"
            case.mkdir()
            out = case / "out"
            # The COCO sample has document-level info, which LabelMe output cannot carry.
            with self.assertRaises(StrictLossError) as ctx:
                convert_dataset(
                    SAMPLES / "coco", out, source_format="coco", target_format="labelme", strict=True
                )
            self.assertIn("metadata_dropped", str(ctx.exception))
            self.assertFalse(out.exists())
            self.assertEqual(list(case.iterdir()), [])

    def test_category_mapping_reports_yolo_zero_based_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            outcome = convert_dataset(SAMPLES / "coco", tmp / "out", source_format="coco", target_format="yolo")
            self.assertEqual(
                outcome.report["category_mapping"],
                [
                    {"source_id": 1, "name": "person", "output_id": 0},
                    {"source_id": 2, "name": "car", "output_id": 1},
                    {"source_id": 3, "name": "dog", "output_id": 2},
                ],
            )
            self.assertEqual(outcome.report["yolo_task"], "segment")
            self.assertEqual(
                (tmp / "out" / "classes.txt").read_text(encoding="utf-8"), "person\ncar\ndog\n"
            )


if __name__ == "__main__":
    unittest.main()
