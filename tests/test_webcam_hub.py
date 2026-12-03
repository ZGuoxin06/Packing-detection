# -*- coding: utf-8 -*-
"""动态电脑摄像头在 CameraHub 中的注册与连接。"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.cameras.camera_hub import CameraHub
from src.cameras.camera_webcam import WebcamCamera


class WebcamHubTests(unittest.TestCase):
    def test_register_connect_and_disconnect_without_hardware(self):
        temp = tempfile.TemporaryDirectory(prefix="geyolo-webcam-hub-")
        self.addCleanup(temp.cleanup)
        hub = CameraHub(project_root=temp.name)
        connected = {"value": False}
        released = {"value": 0}

        def connect(camera):
            connected["value"] = True
            camera.connected = True
            return True

        def disconnect(camera):
            released["value"] += 1
            camera.connected = False

        with patch("src.cameras.camera_webcam.WebcamCamera.connect",
                   autospec=True, side_effect=connect), \
                patch("src.cameras.camera_webcam.WebcamCamera.disconnect",
                      autospec=True, side_effect=disconnect), \
                patch("src.cameras.camera_webcam.WebcamCamera.get_frame",
                      return_value=np.zeros((48, 64, 3), dtype=np.uint8)), \
                patch("src.cameras.camera_hub.create_camera_by_id",
                      side_effect=AssertionError("dynamic camera rebuilt")):
            camera_id = hub.register_webcam(3, resolution=(64, 48))
            self.assertEqual(camera_id, "webcam_3")
            info = next(item for item in hub.list_2d_cameras()
                        if item["id"] == camera_id)
            self.assertEqual(info["driver"], "webcam")
            self.assertIn("电脑摄像头", info["label"])
            self.assertFalse(connected["value"])
            self.assertIsInstance(hub.camera_instance(camera_id), WebcamCamera)

            self.assertTrue(hub.connect(camera_id, owner="camera_page"))
            self.assertTrue(connected["value"])
            self.assertTrue(hub.is_connected(camera_id))
            self.assertTrue(hub.disconnect(camera_id, owner="camera_page"))
            self.assertEqual(released["value"], 1)
            self.assertFalse(hub.is_connected(camera_id))
        hub.shutdown()

    def test_connect_failure_preserves_driver_error(self):
        temp = tempfile.TemporaryDirectory(prefix="geyolo-webcam-hub-")
        self.addCleanup(temp.cleanup)
        hub = CameraHub(project_root=temp.name)
        camera_id = hub.register_webcam(0)

        def fail(camera):
            camera.last_error = "无法打开电脑摄像头 0"
            return False

        with patch("src.cameras.camera_webcam.WebcamCamera.connect",
                   autospec=True, side_effect=fail):
            self.assertFalse(hub.connect(camera_id, owner="camera_page"))
        self.assertIn("无法打开", hub.channel_state(camera_id)["last_error"])
        hub.shutdown()

    def test_duplicate_registration_keeps_one_camera(self):
        temp = tempfile.TemporaryDirectory(prefix="geyolo-webcam-hub-")
        self.addCleanup(temp.cleanup)
        hub = CameraHub(project_root=temp.name)
        first = hub.register_webcam(1)
        camera = hub.camera_instance(first)
        second = hub.register_webcam(1)
        self.assertEqual(first, second)
        self.assertIs(hub.camera_instance(second), camera)
        hub.shutdown()


if __name__ == "__main__":
    unittest.main()
