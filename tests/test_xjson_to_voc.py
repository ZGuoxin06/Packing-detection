# -*- coding: utf-8 -*-
import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

import yaml

from src.data.xjson_to_voc import convert_directory


class XJsonToVocTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = self.temp.name
        self.dataset = os.path.join(self.root, "dataset")
        self.images = os.path.join(self.dataset, "images")
        self.input_dir = os.path.join(self.dataset, "labels_xanylabel")
        self.output_dir = os.path.join(self.dataset, "labels")
        os.makedirs(self.images)
        os.makedirs(self.input_dir)
        with open(os.path.join(self.dataset, "dataset.yaml"), "w",
                  encoding="utf-8") as handle:
            yaml.safe_dump({"names": {0: "alpha", 1: "beta"}}, handle)
        with open(os.path.join(self.images, "sample.jpg"), "wb") as handle:
            handle.write(b"image")

    def tearDown(self):
        self.temp.cleanup()

    def _write_json(self, shapes, **overrides):
        data = {
            "imagePath": "../../outside.jpg",
            "imageWidth": 100,
            "imageHeight": 80,
            "shapes": shapes,
        }
        data.update(overrides)
        path = os.path.join(self.input_dir, "sample.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        return path

    def test_rectangle_and_polygon_are_converted_and_clamped(self):
        self._write_json([
            {"label": "alpha", "shape_type": "rectangle",
             "points": [[-5, -2], [120, 90]]},
            {"label": "beta", "shape_type": "polygon",
             "points": [[10, 10], [20, 10], [20, 20]]},
            {"label": "alpha", "shape_type": "point", "points": [[1, 1]]},
        ])
        result = convert_directory(root=self.root)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.converted, 1)
        self.assertEqual(result.ignored_shapes, 1)
        self.assertEqual(result.clamped_shapes, 1)

        tree = ET.parse(os.path.join(self.output_dir, "sample.xml"))
        objects = tree.getroot().findall("object")
        self.assertEqual([obj.findtext("name") for obj in objects],
                         ["alpha", "beta"])

    def test_unknown_class_aborts_before_writing(self):
        self._write_json([
            {"label": "unknown", "shape_type": "rectangle",
             "points": [[1, 1], [10, 10]]},
        ])
        result = convert_directory(root=self.root)
        self.assertFalse(result.ok)
        self.assertIn("未知类别", result.errors[0])
        self.assertFalse(os.path.exists(
            os.path.join(self.output_dir, "sample.xml")))

    def test_ignore_unknown_keeps_only_project_classes(self):
        self._write_json([
            {"label": "alpha", "shape_type": "rectangle",
             "points": [[1, 1], [10, 10]]},
            {"label": "person", "shape_type": "rectangle",
             "points": [[2, 2], [20, 20]]},
        ])
        result = convert_directory(root=self.root, ignore_unknown=True)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.converted, 1)
        self.assertEqual(result.ignored_classes, 1)
        objects = ET.parse(
            os.path.join(self.output_dir, "sample.xml")).getroot().findall(
                "object")
        self.assertEqual([obj.findtext("name") for obj in objects], ["alpha"])

    def test_existing_xml_is_not_overwritten_by_default(self):
        self._write_json([
            {"label": "alpha", "shape_type": "rectangle",
             "points": [[1, 1], [10, 10]]},
        ])
        os.makedirs(self.output_dir)
        xml_path = os.path.join(self.output_dir, "sample.xml")
        with open(xml_path, "w", encoding="utf-8") as handle:
            handle.write("keep")
        result = convert_directory(root=self.root)
        self.assertEqual(result.skipped_existing, 1)
        with open(xml_path, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "keep")

        result = convert_directory(root=self.root, overwrite=True)
        self.assertEqual(result.converted, 1)

    def test_missing_image_is_reported(self):
        self._write_json([
            {"label": "alpha", "shape_type": "rectangle",
             "points": [[1, 1], [10, 10]]},
        ])
        os.remove(os.path.join(self.images, "sample.jpg"))
        result = convert_directory(root=self.root)
        self.assertFalse(result.ok)
        self.assertIn("缺少对应图片", result.errors[0])


if __name__ == "__main__":
    unittest.main()
