# -*- coding: utf-8 -*-
import os
import tempfile
import unittest

from src.data.import_dataset import import_dataset, plan_import


class ImportDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.source = os.path.join(self.temp.name, "source")
        self.dataset = os.path.join(self.temp.name, "dataset")
        os.makedirs(self.source)

    def tearDown(self):
        self.temp.cleanup()

    def _write(self, relative, data=b"x"):
        path = os.path.join(self.source, *relative.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data)
        return path

    def test_nested_layout_imports_images_labels_json(self):
        self._write("images/a.jpg")
        self._write("images/sub/b.png")
        self._write("labels/a.xml")
        self._write("labels_xanylabel/a.json")
        result = import_dataset(self.source, self.dataset)
        self.assertEqual(result.images, 2)
        self.assertEqual(result.xml, 1)
        self.assertEqual(result.json, 1)
        self.assertTrue(os.path.isfile(
            os.path.join(self.dataset, "images", "a.jpg")))
        self.assertTrue(os.path.isfile(
            os.path.join(self.dataset, "images", "b.png")))
        self.assertTrue(os.path.isfile(
            os.path.join(self.dataset, "labels", "a.xml")))
        self.assertTrue(os.path.isfile(
            os.path.join(self.dataset, "labels_xanylabel", "a.json")))

    def test_flat_layout(self):
        self._write("img1.jpg")
        self._write("img1.xml")
        self._write("img1.json")
        images, xmls, jsons, txts = plan_import(self.source)
        self.assertEqual((len(images), len(xmls), len(jsons), len(txts)),
                         (1, 1, 1, 0))
        result = import_dataset(self.source, self.dataset)
        self.assertEqual(result.images, 1)
        self.assertEqual(result.xml, 1)
        self.assertEqual(result.json, 1)

    def test_existing_files_are_skipped(self):
        dest = os.path.join(self.dataset, "images", "a.jpg")
        os.makedirs(os.path.dirname(dest))
        with open(dest, "wb") as handle:
            handle.write(b"keep")
        self._write("images/a.jpg", b"new")
        result = import_dataset(self.source, self.dataset)
        self.assertEqual(result.images, 0)
        self.assertEqual(result.skipped, 1)
        with open(dest, "rb") as handle:
            self.assertEqual(handle.read(), b"keep")

    def test_yolo_txt_is_copied_with_warning(self):
        self._write("labels/a.txt")
        result = import_dataset(self.source, self.dataset)
        self.assertEqual(result.txt, 1)
        self.assertIn("只读 XML", result.summary())


if __name__ == "__main__":
    unittest.main()
