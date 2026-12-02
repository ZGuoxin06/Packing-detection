# -*- coding: utf-8 -*-
"""无硬件紧凑布局回归。"""

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtWidgets import QAction, QApplication, QToolBar

from src.ui.camera_grid import AspectRatioPreview, CameraGrid, cv_to_pixmap
from src.ui.camera_tabs import CollectTab
from src.ui.workflow_tabs import TrainTab


ROOT = Path(__file__).resolve().parents[1]


class FakeCamera:
    def __init__(self):
        self.camera_id = "cam_a"
        self.connected = False
        self.width = 640
        self.height = 360
        self.calib_profile = "test"


class MemorySettings:
    def __init__(self):
        self.values = {}

    def value(self, key, default=None, **_kwargs):
        return self.values.get(key, default)

    def setValue(self, key, value):
        self.values[key] = value


class FakeHub:
    def list_2d_cameras(self):
        return [{
            "id": "cam_a", "label": "相机A", "driver": "hikvision",
            "kind": "2d", "connected": False, "width": 640, "height": 360,
            "last_error": "",
        }]

    def channel_state(self, camera_id):
        return {
            "connected": False, "has_image": False, "width": 640,
            "height": 360, "fps": 0.0, "age_s": None, "last_error": "",
        }

    def get_frame(self, camera_id):
        return None

    def camera_instance(self, camera_id):
        return None

    def connect(self, camera_id, owner="web"):
        return False

    def disconnect(self, camera_id, owner="web"):
        return False

    def disconnect_owned(self, owner):
        return None


class CompactLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def assert_aspect_ratio(self, preview, expected):
        pixmap = preview.pixmap()
        self.assertFalse(pixmap.isNull())
        self.assertAlmostEqual(pixmap.width() / pixmap.height(), expected,
                               places=2)
        self.assertLessEqual(pixmap.width(), preview.contentsRect().width())
        self.assertLessEqual(pixmap.height(), preview.contentsRect().height())

    def test_preview_keeps_ratio_across_wide_and_tall_containers(self):
        preview = AspectRatioPreview("等待画面")
        source = cv_to_pixmap(np.zeros((360, 640, 3), dtype=np.uint8))
        self.assertEqual(source.size(), QSize(640, 360))
        preview.set_image(np.zeros((360, 640, 3), dtype=np.uint8))
        preview.show()
        try:
            for width, height in ((320, 180), (500, 90), (180, 420),
                                  (1024, 200)):
                preview.resize(width, height)
                self.app.processEvents()
                self.assert_aspect_ratio(preview, 16 / 9)
            self.assertEqual(preview.minimumSizeHint(), QSize(1, 1))
            self.assertLess(preview.minimumHeight(), 100)
            preview.clear_image()
            preview.resize(200, 100)
            self.app.processEvents()
            self.assertIsNone(preview.pixmap())
        finally:
            preview.close()

    def test_camera_grid_and_train_page_keep_elastic_previews(self):
        camera = CameraGrid(FakeHub(), settings=MemorySettings())
        collection = CollectTab()
        training = TrainTab(FakeCamera())
        try:
            previews = [camera.cards[0].preview, training.demo_view]
            for preview in previews:
                self.assertIsInstance(preview, AspectRatioPreview)
                self.assertEqual(preview.minimumSizeHint(), QSize(1, 1))
                self.assertLess(preview.minimumWidth(), 100)
                self.assertLess(preview.minimumHeight(), 100)
            camera.resize(1024, 600)
            collection.resize(1024, 600)
            training.resize(1024, 600)
            self.app.processEvents()
            self.assertGreater(camera.cards[0].preview.width(), 200)
            self.assertLess(collection.sizeHint().height(), 100)
            self.assertFalse(hasattr(collection, "preview"))
            self.assertGreater(training.demo_view.height(), 150)
        finally:
            for widget in (camera, collection, training):
                widget.close()


    def test_embedded_labelimg_hides_docks_and_toolbar_size_does_not_grow(self):
        label_dir = ROOT / "tools" / "labelImg"
        with patch.object(sys, "path", [str(label_dir), *sys.path]):
            module = importlib.import_module("labelImg")
            toolbar_module = importlib.import_module("libs.toolBar")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "images"
            labels = root / "labels"
            images.mkdir()
            labels.mkdir()
            for index in range(2):
                cv2.imwrite(str(images / f"sample_{index:02d}.png"),
                            np.full((120, 160, 3), index * 40, dtype=np.uint8))
            with patch.object(module.Settings, "load"), \
                    patch.object(module.Settings, "save"):
                window = module.MainWindow(
                    str(images),
                    default_prefdef_class_file=str(
                        label_dir / "data" / "predefined_classes.txt"),
                    default_save_dir=str(labels), embedded=True)
                try:
                    window.resize(1024, 600)
                    window.show()
                    self.app.processEvents()
                    self.assertTrue(window.embedded)
                    self.assertTrue(window.menuBar().isHidden())
                    self.assertTrue(window.statusBar().isHidden())
                    self.assertTrue(window.file_dock.isHidden())
                    self.assertFalse(window.dock.isHidden())
                    self.assertEqual(window.toolBarArea(window.tools),
                                     Qt.TopToolBarArea)
                    buttons = window.tools.findChildren(toolbar_module.ToolButton)
                    self.assertGreaterEqual(len(buttons), 10)
                    original_sizes = [button.minimumSizeHint() for button in buttons]
                    for _ in range(5):
                        window.populate_mode_actions()
                        self.app.processEvents()
                    buttons = window.tools.findChildren(toolbar_module.ToolButton)
                    self.assertEqual(len(buttons), len(original_sizes))
                    for button, original in zip(buttons, original_sizes):
                        size = button.minimumSizeHint()
                        self.assertEqual(size, original)
                        self.assertGreaterEqual(size.width(), 32)
                        self.assertLessEqual(size.width(), 40)
                        self.assertGreaterEqual(size.height(), 32)
                        self.assertLessEqual(size.height(), 40)
                    self.assertEqual(window.file_list_widget.count(), 2)
                    for index in range(window.file_list_widget.count()):
                        item = window.file_list_widget.item(index)
                        self.assertFalse(os.path.isabs(item.text()))
                        self.assertTrue(os.path.isabs(item.toolTip()))
                        self.assertEqual(item.data(Qt.UserRole), item.toolTip())
                finally:
                    window.close()
                    self.app.processEvents()

    def test_standalone_toolbar_keeps_larger_legacy_button_size(self):
        label_dir = ROOT / "tools" / "labelImg"
        with patch.object(sys, "path", [str(label_dir), *sys.path]):
            module = importlib.import_module("libs.toolBar")
        toolbar = module.ToolBar("Legacy")
        action = QAction("Action", toolbar)
        toolbar.addAction(action)
        button = toolbar.findChildren(module.ToolButton)[0]
        size = button.minimumSizeHint()
        self.assertGreaterEqual(size.width(), 60)
        self.assertEqual(size.height(), 60)
        self.assertIsInstance(toolbar, QToolBar)
        toolbar.close()


if __name__ == "__main__":
    unittest.main()
