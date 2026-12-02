# -*- coding: utf-8 -*-
"""内嵌 Web 标定页的无硬件 UI 回归。"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PyQt5.QtWidgets import QApplication, QPushButton
from PyQt5.QtWebEngineWidgets import QWebEngineView

from src.cameras.camera_hub import CameraHub
from src.ui.workflow_tabs import CalibrationTab


class FakeCamera:
    def __init__(self, camera_id="cam_a"):
        self.camera_id = camera_id
        self.connected = False
        self.width = 640
        self.height = 480
        self.connect_calls = 0
        self.disconnect_calls = 0

    def connect(self):
        self.connect_calls += 1
        self.connected = True
        return True

    def disconnect(self):
        self.disconnect_calls += 1
        self.connected = False

    def get_frame(self):
        if not self.connected:
            return None
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)


class CalibrationWebTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.camera = FakeCamera()
        self.hub = CameraHub({"cam_a": self.camera}, project_root=self.root)
        self.url_patch = patch("src.ui.workflow_tabs.QWebEngineView.setUrl")
        self.page_patch = patch("src.ui.workflow_tabs.QWebEngineView.page")
        self.stop_patch = patch("src.ui.workflow_tabs.QWebEngineView.stop")
        self.view_url_patch = patch("src.ui.workflow_tabs.QWebEngineView.url")
        self.set_url = self.url_patch.start()
        self.page_patch.start()
        self.stop_patch.start()
        self.view_url_patch.start()
        self.tab = CalibrationTab(camera_hub=self.hub, project_root=self.root)
        self.tab.resize(1280, 800)
        self.app.processEvents()

    def tearDown(self):
        self.tab.shutdown()
        self.tab.close()
        self.url_patch.stop()
        self.page_patch.stop()
        self.stop_patch.stop()
        self.view_url_patch.stop()
        self.tmp.cleanup()
        self.app.processEvents()

    def test_hosts_web_workbench_without_legacy_controls(self):
        self.assertIsInstance(self.tab.view, QWebEngineView)
        self.assertFalse(hasattr(self.tab, "handeye_page"))
        self.assertFalse(hasattr(self.tab, "_open_teach"))
        self.assertEqual(self.tab.findChildren(QPushButton), [])
        self.set_url.assert_called_once()
        url = self.set_url.call_args.args[0].toString()
        self.assertIn("?token=", url)
        with urlopen(url, timeout=5) as response:
            html = response.read().decode("utf-8")
        self.assertIn("GeYolo", html)
        self.assertIn("app.js", html)
        self.assertIn("style.css", html)

    def test_state_requires_token_and_motion_api_is_absent(self):
        base = self.tab._server.base_url
        with self.assertRaises(HTTPError) as missing:
            urlopen(base + "/api/state", timeout=5)
        self.assertEqual(missing.exception.code, 401)
        token = self.tab._server.token
        with urlopen(base + f"/api/state?token={token}", timeout=5) as response:
            state = json.loads(response.read().decode("utf-8"))
        self.assertIn("eye_in_hand", state["workflows"])
        self.assertFalse(state["arms"]["left"]["feedback_only"] is False)
        request = Request(
            base + f"/api/jog?token={token}", data=b"{}", method="POST",
            headers={"Content-Type": "application/json"})
        with self.assertRaises(HTTPError) as jog:
            urlopen(request, timeout=5)
        self.assertEqual(jog.exception.code, 404)

    def test_activation_never_connects_hardware(self):
        self.tab.set_active(True)
        self.tab.set_active(False)
        self.app.processEvents()
        self.assertEqual(self.camera.connect_calls, 0)
        self.assertEqual(self.camera.disconnect_calls, 0)

    def test_shutdown_stops_server_and_owned_camera(self):
        self.assertTrue(self.tab.core.camera_hub.connect("cam_a", owner="web"))
        self.assertEqual(self.camera.connect_calls, 1)
        base = self.tab._server.base_url
        self.tab.shutdown()
        self.assertIsNone(self.tab._server)
        self.assertEqual(self.camera.disconnect_calls, 1)
        with self.assertRaises(OSError):
            urlopen(base, timeout=1)

    def test_start_failure_stops_partial_server_and_clears_core(self):
        with patch("src.ui.workflow_tabs.LocalCalibrationServer") as server_type:
            server = server_type.return_value
            server.start.side_effect = OSError("bind failed")
            tab = CalibrationTab(camera_hub=self.hub, project_root=self.root)
            try:
                server.stop.assert_called_once_with()
                self.assertIsNone(tab._server)
                self.assertIsNone(tab.core)
                self.assertEqual(tab.server_url, "")
                self.assertFalse(tab.status_label.isHidden())
                self.assertIn("bind failed", tab.status_label.text())
            finally:
                tab.shutdown()
                tab.close()


if __name__ == "__main__":
    unittest.main()
