# -*- coding: utf-8 -*-
"""动态相机网格：布局、默认相机、采集源与所有权。"""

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
from PyQt5.QtWidgets import QApplication

from src.ui.camera_tabs import CameraWorkspace


class MemorySettings:
    def __init__(self):
        self.values = {}

    def value(self, key, default=None, **_kwargs):
        return self.values.get(key, default)

    def setValue(self, key, value):
        self.values[key] = value


class FakeDevice:
    def __init__(self, camera_id, color, connected=False):
        self.camera_id = camera_id
        self.color = color
        self.connected = connected
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.settings = []

    def connect(self):
        self.connect_calls += 1
        self.connected = True
        return True

    def disconnect(self):
        self.disconnect_calls += 1
        self.connected = False

    def apply_fixed_settings(self, **kwargs):
        self.settings.append(kwargs)

    def get_frame(self):
        if not self.connected:
            return None
        return np.full((48, 64, 3), self.color, dtype=np.uint8)


class FakeHub:
    def __init__(self):
        self.devices = {
            "cam_a": FakeDevice("cam_a", 10),
            "cam_b": FakeDevice("cam_b", 20),
            "cam_c": FakeDevice("cam_c", 30),
            "cam_d": FakeDevice("cam_d", 40),
        }
        self.defs = {
            "cam_a": {"id": "cam_a", "label": "相机A", "driver": "hikvision",
                      "kind": "2d", "width": 64, "height": 48},
            "cam_b": {"id": "cam_b", "label": "相机B", "driver": "realsense",
                      "kind": "depth", "width": 64, "height": 48},
            "cam_c": {"id": "cam_c", "label": "相机C", "driver": "hikvision",
                      "kind": "2d", "width": 64, "height": 48},
            "cam_d": {"id": "cam_d", "label": "相机D", "driver": "hikvision",
                      "kind": "2d", "width": 64, "height": 48},
        }
        self.owners = {}

    def list_2d_cameras(self):
        return [dict(item) for item in self.defs.values()
                if item["kind"] == "2d"]

    def list_cameras(self):
        return [dict(item) for item in self.defs.values()]

    def connect(self, camera_id, owner="web"):
        device = self.devices.get(camera_id)
        if device is None:
            return False
        if not device.connected:
            device.connect()
        self.owners[camera_id] = owner
        return True

    def disconnect(self, camera_id, owner="web"):
        if self.owners.get(camera_id) != owner:
            return False
        device = self.devices.get(camera_id)
        if device is None:
            return False
        device.disconnect()
        self.owners.pop(camera_id, None)
        return True

    def disconnect_owned(self, owner):
        for camera_id, current in list(self.owners.items()):
            if current == owner:
                self.disconnect(camera_id, owner)

    def camera_instance(self, camera_id):
        return self.devices.get(camera_id)

    def channel_state(self, camera_id):
        device = self.devices[camera_id]
        return {
            "connected": device.connected,
            "has_image": device.connected,
            "width": 64, "height": 48,
            "fps": 10.0, "age_s": 0.0, "last_error": "",
        }

    def get_frame(self, camera_id):
        return self.devices[camera_id].get_frame()

    def register_webcam(self, index, resolution=(640, 480)):
        camera_id = f"webcam_{index}"
        if camera_id not in self.devices:
            self.devices[camera_id] = FakeDevice(camera_id, 60 + int(index))
            self.defs[camera_id] = {
                "id": camera_id, "label": f"电脑摄像头 {index}",
                "driver": "webcam", "kind": "2d",
                "width": int(resolution[0]), "height": int(resolution[1]),
            }
        return camera_id


class CameraGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.hub = FakeHub()
        self.sdk_patch = patch(
            "src.ui.camera_grid.sdk_status",
            return_value={"available": True, "sdk_path": "", "dll_path": "",
                          "error": ""},
        )
        self.sdk_patch.start()
        self.addCleanup(self.sdk_patch.stop)

    def make_workspace(self, settings=None):
        with patch("src.ui.camera_grid.QSettings",
                   return_value=settings or MemorySettings()):
            return CameraWorkspace(self.hub)

    def test_default_is_hik_and_depth_camera_is_hidden(self):
        workspace = self.make_workspace()
        grid = workspace.camera_tab
        try:
            self.assertEqual(grid.active_camera_id(), "cam_a")
            self.assertEqual(grid._layout_count, 1)
            options = [grid.cards[0].combo.itemData(i)
                       for i in range(grid.cards[0].combo.count())]
            self.assertIn("cam_a", options)
            self.assertIn("cam_c", options)
            self.assertNotIn("cam_b", options)
            self.assertEqual(
                sum(d.connect_calls for d in self.hub.devices.values()), 0)
        finally:
            workspace.stop()
            workspace.close()

    def test_layout_1_2_4_and_active_source(self):
        workspace = self.make_workspace()
        grid = workspace.camera_tab
        try:
            grid.set_active(True)
            grid.layout_combo.setCurrentIndex(grid.layout_combo.findData(2))
            self.assertEqual(grid._layout_count, 2)
            self.assertFalse(grid.cards[0].isHidden())
            self.assertFalse(grid.cards[1].isHidden())
            self.assertTrue(grid.cards[2].isHidden())

            grid.layout_combo.setCurrentIndex(grid.layout_combo.findData(4))
            self.assertEqual(grid._layout_count, 4)
            self.assertFalse(any(card.isHidden() for card in grid.cards))

            grid.set_active_camera("cam_c")
            self.assertEqual(grid.active_camera_id(), "cam_c")
            self.assertEqual(workspace.collect_tab.camera_id, "cam_c")
        finally:
            workspace.stop()
            workspace.close()

    def test_duplicate_selection_swaps_slots(self):
        workspace = self.make_workspace()
        grid = workspace.camera_tab
        try:
            grid.layout_combo.setCurrentIndex(grid.layout_combo.findData(2))
            self.assertEqual(grid._assignments[:2], ["cam_a", "cam_c"])
            combo = grid.cards[1].combo
            combo.setCurrentIndex(combo.findData("cam_a"))
            self.assertEqual(grid._assignments[:2], ["cam_c", "cam_a"])
        finally:
            workspace.stop()
            workspace.close()

    def test_active_frame_feeds_collection_and_capture(self):
        temp = tempfile.TemporaryDirectory(prefix="geyolo-capture-")
        self.addCleanup(temp.cleanup)
        workspace = self.make_workspace()
        grid = workspace.camera_tab
        collect = workspace.collect_tab
        try:
            grid.layout_combo.setCurrentIndex(grid.layout_combo.findData(2))
            grid.connect_camera(0)
            grid.connect_camera(1)
            grid.refresh()
            self.assertEqual(collect.camera_id, "cam_a")
            self.assertEqual(int(collect._last_frame[0, 0, 0]), 10)
            grid.set_active_camera("cam_c")
            grid.refresh()
            self.assertEqual(collect.camera_id, "cam_c")
            self.assertEqual(int(collect._last_frame[0, 0, 0]), 30)

            with patch.dict(os.environ, {"GETYOLO_PROJECT_ROOT": temp.name}):
                collect.cls_edit.setText("part")
                collect._capture()
                saved = Path(temp.name) / "dataset" / "images" / "part_0000.jpg"
                self.assertTrue(saved.is_file())
                image = cv2.imread(str(saved))
                self.assertEqual(int(image[0, 0, 0]), 30)
        finally:
            workspace.stop()
            workspace.close()

    def test_shutdown_only_disconnects_page_owned_cameras(self):
        settings = MemorySettings()
        workspace = self.make_workspace(settings)
        grid = workspace.camera_tab
        try:
            grid.layout_combo.setCurrentIndex(grid.layout_combo.findData(2))
            grid.connect_camera(0)
            self.hub.devices["cam_c"].connected = True
            self.hub.owners["cam_c"] = "web"
            grid.shutdown()
            self.assertEqual(self.hub.devices["cam_a"].disconnect_calls, 1)
            self.assertEqual(self.hub.devices["cam_c"].disconnect_calls, 0)
        finally:
            workspace.stop()
            workspace.close()

    def test_webcam_scan_adds_camera_and_persists_without_connecting(self):
        settings = MemorySettings()
        workspace = self.make_workspace(settings)
        grid = workspace.camera_tab
        try:
            grid._webcams_found([(1, 640, 480)])
            self.assertIn("webcam_1", grid._camera_order)
            self.assertEqual(settings.values["webcams"], [1])
            self.assertEqual(
                sum(d.connect_calls for d in self.hub.devices.values()), 0)
            options = [grid.cards[0].combo.itemData(i)
                       for i in range(grid.cards[0].combo.count())]
            self.assertIn("webcam_1", options)
        finally:
            workspace.stop()
            workspace.close()

    def test_webcam_scan_selects_camera_when_current_source_unusable(self):
        settings = MemorySettings()
        unavailable = {"available": False, "sdk_path": "",
                       "dll_path": "", "error": "missing"}
        with patch("src.ui.camera_grid.sdk_status", return_value=unavailable):
            workspace = self.make_workspace(settings)
        grid = workspace.camera_tab
        try:
            self.assertEqual(grid.cards[0].camera_id, "cam_a")
            self.assertFalse(grid._sdk_available_for("cam_a"))
            grid._webcams_found([(1, 640, 480)])
            self.assertEqual(grid._assignments[0], "webcam_1")
            self.assertEqual(grid.cards[0].camera_id, "webcam_1")
            self.assertIn("已选择", grid.webcam_scan_status.text())
            self.assertIn("点击", grid.webcam_scan_status.text())
            self.assertEqual(
                sum(d.connect_calls for d in self.hub.devices.values()), 0)
        finally:
            workspace.stop()
            workspace.close()

    def test_saved_webcam_is_registered_without_probe(self):
        settings = MemorySettings()
        settings.values["webcams"] = ["2"]
        with patch("src.ui.camera_grid.probe_webcams") as probe:
            workspace = self.make_workspace(settings)
        try:
            self.assertIn("webcam_2", workspace.camera_tab._camera_order)
            probe.assert_not_called()
            self.assertEqual(
                sum(d.connect_calls for d in self.hub.devices.values()), 0)
        finally:
            workspace.stop()
            workspace.close()

    def test_layout_and_active_camera_persist(self):
        settings = MemorySettings()
        first = self.make_workspace(settings)
        try:
            first.camera_tab.layout_combo.setCurrentIndex(
                first.camera_tab.layout_combo.findData(4))
            first.camera_tab.set_active_camera("cam_c")
        finally:
            first.stop()
            first.close()
        second = self.make_workspace(settings)
        try:
            self.assertEqual(second.camera_tab._layout_count, 4)
            self.assertEqual(second.camera_tab.active_camera_id(), "cam_c")
        finally:
            second.stop()
            second.close()


if __name__ == "__main__":
    unittest.main()
