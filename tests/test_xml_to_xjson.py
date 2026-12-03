# -*- coding: utf-8 -*-
import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from src.data.xml_to_xjson import convert_directory


def _write_xml(path, filename, width, height, objects):
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = filename
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    for label, x1, y1, x2, y2 in objects:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = label
        bnd = ET.SubElement(obj, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(x1)
        ET.SubElement(bnd, "ymin").text = str(y1)
        ET.SubElement(bnd, "xmax").text = str(x2)
        ET.SubElement(bnd, "ymax").text = str(y2)
    ET.ElementTree(root).write(path, encoding="utf-8")


class XmlToXJsonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = self.temp.name
        self.dataset = os.path.join(self.root, "dataset")
        self.images = os.path.join(self.dataset, "images")
        self.labels = os.path.join(self.dataset, "labels")
        os.makedirs(self.images)
        os.makedirs(self.labels)
        with open(os.path.join(self.images, "sample.jpg"), "wb") as handle:
            handle.write(b"image")

    def tearDown(self):
        self.temp.cleanup()

    def test_converts_xml_to_labelme_json(self):
        _write_xml(os.path.join(self.labels, "sample.xml"), "sample.jpg",
                   100, 80, [("car", 10, 20, 30, 40)])
        result = convert_directory(root=self.root)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.converted, 1)
        path = os.path.join(self.dataset, "labels_xanylabel", "sample.json")
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        self.assertEqual(data["imageWidth"], 100)
        self.assertEqual(data["imageHeight"], 80)
        self.assertEqual(data["shapes"][0]["label"], "car")
        self.assertEqual(data["shapes"][0]["shape_type"], "rectangle")
        self.assertEqual(data["shapes"][0]["points"],
                         [[10.0, 20.0], [30.0, 40.0]])
        self.assertEqual(
            os.path.normpath(data["imagePath"]),
            os.path.normpath(os.path.join("..", "images", "sample.jpg")))

    def test_existing_json_is_skipped(self):
        _write_xml(os.path.join(self.labels, "sample.xml"), "sample.jpg",
                   100, 80, [("car", 1, 2, 3, 4)])
        out_dir = os.path.join(self.dataset, "labels_xanylabel")
        os.makedirs(out_dir)
        path = os.path.join(out_dir, "sample.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("keep")
        result = convert_directory(root=self.root)
        self.assertEqual(result.skipped_existing, 1)
        with open(path, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "keep")

    def test_missing_image_is_reported(self):
        _write_xml(os.path.join(self.labels, "gone.xml"), "gone.jpg",
                   100, 80, [("car", 1, 2, 3, 4)])
        result = convert_directory(root=self.root)
        self.assertFalse(result.ok)
        self.assertIn("缺少对应图片", result.errors[0])


if __name__ == "__main__":
    unittest.main()
