# -*- coding: utf-8 -*-
"""无硬件 UI 回归：显式连接、共享相机所有权与 TCP endpoint 持久化。"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PyQt5.QtNetwork import QTcpSocket
from PyQt5.QtWidgets import QApplication

from src.calibration.web_workbench.core import WorkbenchCore
from src.calibration.web_workbench.models import CalibrationError
from src.cameras.camera_hub import CameraHub
from src.ui.camera_tabs import CameraTab
from src.ui.main_window import MainWindow
from src.ui.process_runner import PROJECT_ROOT_ENV
from src.ui.tcp_tab import TCPTab
from src.ui.workflow_tabs import CalibrationTab, TrainTab


class FakeCamera:
    def __init__(self, connected=False, connect_result=True):
        self.camera_id = "cam_a"
        self.connected = connected
        self.connect_result = connect_result
        self.width = 640
        self.height = 480
        self.calib_profile = "test"
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.start_calls = 0
        self.stop_calls = 0

    def connect(self):
        self.connect_calls += 1
        self.connected = self.connect_result
        return self.connect_result

    def disconnect(self):
        self.disconnect_calls += 1
        self.connected = False

    def apply_fixed_settings(self, **_kwargs):
        pass

    def get_frame(self):
        if not self.connected:
            return None
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)


class FakeRealSense:
    def __init__(self):
        self.camera_id = "cam_b"
        self.pipeline = None
        self.rgb_res = (640, 480)
        self.start_calls = 0
        self.stop_calls = 0

    def start(self):
        self.start_calls += 1
        self.pipeline = object()

    def stop(self):
        self.stop_calls += 1
        self.pipeline = None

    def set_manual_exposure(self, **_kwargs):
        pass

    def tune_depth_exposure(self):
        return None

    def get_frames(self):
        return None, None


class ManualConnectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env_patch = patch.dict(os.environ, {PROJECT_ROOT_ENV: str(self.root)})
        self.env_patch.start()
        self.web_patches = [
            patch("src.ui.workflow_tabs.QWebEngineView.setUrl"),
            patch("src.ui.workflow_tabs.QWebEngineView.page"),
            patch("src.ui.workflow_tabs.QWebEngineView.stop"),
            patch("src.ui.workflow_tabs.QWebEngineView.url"),
        ]
        for web_patch in self.web_patches:
            web_patch.start()

    def tearDown(self):
        for web_patch in reversed(self.web_patches):
            web_patch.stop()
        self.env_patch.stop()
        self.tmp.cleanup()

    def test_main_window_constructs_and_switches_tabs_without_connections(self):
        cam = FakeCamera()
        d435 = FakeRealSense()
        with patch("src.ui.main_window.create_camera", return_value=cam) as create, \
                patch("src.ui.main_window.RealSenseCamera", return_value=d435), \
                patch("src.ui.main_window.PROJECT_ROOT", str(self.root)), \
                patch("src.ui.workflow_tabs.QWebEngineView.setUrl"), \
                patch("src.ui.workflow_tabs.QWebEngineView.page"), \
                patch.object(MainWindow, "_create_labelimg_tab", return_value=None):
            window = MainWindow()
            try:
                self.assertEqual(window.tabs.count(), 5)
                self.assertIs(window.train_tab.cam, cam)
                self.assertIs(window.calib_tab.camera_hub, window.camera_hub)
                for index in range(window.tabs.count()):
                    window.tabs.setCurrentIndex(index)
                    self.app.processEvents()
                self.assertEqual(create.call_count, 1)
                self.assertEqual(cam.connect_calls, 0)
                self.assertEqual(cam.disconnect_calls, 0)
                self.assertEqual(d435.start_calls, 0)
                self.assertEqual(d435.stop_calls, 0)
                self.assertEqual(window.tcp_tab.socket.state(), QTcpSocket.UnconnectedState)
            finally:
                window.close()

    def test_camera_pages_share_manual_connection_and_ownership(self):
        cam = FakeCamera()
        d435 = FakeRealSense()
        hub = CameraHub({"cam_a": cam, "cam_b": d435}, project_root=self.root)
        camera_tab = CameraTab(cam, d435)
        with patch("src.ui.workflow_tabs.QWebEngineView.setUrl"), \
                patch("src.ui.workflow_tabs.QWebEngineView.page"):
            calibration = CalibrationTab(camera_hub=hub, project_root=self.root)
        try:
            camera_tab.set_active(True)
            calibration.set_active(True)
            self.app.processEvents()
            self.assertEqual(cam.connect_calls, 0)
            self.assertEqual(d435.start_calls, 0)

            camera_tab.btn_hik_connect.click()
            self.assertTrue(camera_tab._owns_camera)
            self.assertEqual(cam.connect_calls, 1)
            self.assertTrue(calibration.core.camera_hub.connect("cam_a", owner="web"))
            self.assertEqual(cam.connect_calls, 1)

            camera_tab.set_active(False)
            calibration.set_active(False)
            self.assertTrue(cam.connected)
            self.assertEqual(cam.disconnect_calls, 0)

            self.assertFalse(calibration.core.camera_hub.disconnect("cam_a", owner="web"))
            self.assertTrue(cam.connected)
            self.assertEqual(cam.disconnect_calls, 0)

            camera_tab.btn_hik_disconnect.click()
            self.assertFalse(cam.connected)
            self.assertEqual(cam.disconnect_calls, 1)
        finally:
            calibration.shutdown()
            calibration.close()
            camera_tab.close()

    def test_web_camera_connect_becomes_owner_and_disconnects(self):
        cam = FakeCamera()
        hub = CameraHub({"cam_a": cam}, project_root=self.root)
        with patch("src.ui.workflow_tabs.QWebEngineView.setUrl"), \
                patch("src.ui.workflow_tabs.QWebEngineView.page"):
            calibration = CalibrationTab(camera_hub=hub, project_root=self.root)
        try:
            self.assertTrue(hub.connect("cam_a", owner="web"))
            self.assertTrue(cam.connected)
            self.assertEqual(cam.connect_calls, 1)
            self.assertFalse(hub.disconnect("cam_a", owner="other"))
            self.assertEqual(cam.disconnect_calls, 0)
            calibration.shutdown()
            self.assertFalse(cam.connected)
            self.assertEqual(cam.disconnect_calls, 1)
        finally:
            calibration.shutdown()
            calibration.close()

    def test_web_robot_uses_only_feedback_connection_and_cleans_failure(self):
        core = WorkbenchCore(CameraHub(project_root=self.root), self.root)

        class FakeRobot:
            def __init__(self, result):
                self.result = result
                self.feedback_calls = 0
                self.control_calls = 0
                self.disconnect_calls = 0

            def connect_feedback_only(self):
                self.feedback_calls += 1
                return self.result

            def connect(self):
                self.control_calls += 1
                return True

            def disconnect(self):
                self.disconnect_calls += 1

        failed = FakeRobot(False)
        with patch("src.robot.create_robot", return_value=failed):
            with self.assertRaises(CalibrationError):
                core.connect_robot("left", "10.1.2.3")
        self.assertEqual(failed.feedback_calls, 1)
        self.assertEqual(failed.control_calls, 0)
        self.assertEqual(failed.disconnect_calls, 1)

        robot = FakeRobot(True)
        with patch("src.robot.create_robot", return_value=robot) as create:
            core.connect_robot("left", "10.1.2.3")
            create.assert_called_once_with("primary_arm", ip="10.1.2.3")
        self.assertEqual(robot.feedback_calls, 1)
        self.assertEqual(robot.control_calls, 0)
        core.shutdown()
        self.assertEqual(robot.disconnect_calls, 1)

    def test_train_demo_reuses_connected_camera_and_stop_never_disconnects(self):
        cam = FakeCamera(connected=True)

        class FakeDetector:
            def __init__(self, model_path):
                self.model_path = model_path

        with patch("src.ui.workflow_tabs.YOLODetector", FakeDetector):
            tab = TrainTab(cam)
            try:
                self.assertIs(tab.cam, cam)
                tab._start_demo()
                self.assertIs(tab._demo_cam, cam)
                self.assertTrue(tab._demo_timer.isActive())
                self.assertEqual(cam.connect_calls, 0)
                tab._stop_demo()
                self.assertIsNone(tab._demo_cam)
                self.assertFalse(tab._demo_timer.isActive())
                self.assertTrue(cam.connected)
                self.assertEqual(cam.disconnect_calls, 0)
            finally:
                tab._stop_demo()
                tab.close()

        disconnected = FakeCamera(connected=False)
        with patch("src.ui.workflow_tabs.QMessageBox.warning") as warning:
            tab = TrainTab(disconnected)
            try:
                tab._start_demo()
                warning.assert_called_once()
                self.assertIsNone(tab._demo_cam)
                self.assertEqual(disconnected.connect_calls, 0)
                self.assertEqual(disconnected.disconnect_calls, 0)
            finally:
                tab._stop_demo()
                tab.close()

    def test_tcp_constructor_validation_and_successful_endpoint_persistence(self):
        with patch("src.ui.tcp_tab.QTcpSocket.connectToHost") as connect_host:
            tab = TCPTab()
            try:
                self.assertEqual(tab.socket.state(), QTcpSocket.UnconnectedState)
                self.assertEqual(tab.ip_edit.text(), "")
                self.assertEqual(tab.port_edit.text(), "")
                self.assertEqual(tab.trigger_edit.text(), "")
                connect_host.assert_not_called()

                with patch("src.ui.tcp_tab.QMessageBox.warning"):
                    tab._connect()
                connect_host.assert_not_called()

                for port in ("0", "65536", "abc"):
                    tab.port_edit.setText(port)
                    with patch("src.ui.tcp_tab.QMessageBox.warning"):
                        tab._connect()
                connect_host.assert_not_called()

                tab.ip_edit.setText("10.20.30.40")
                tab.port_edit.setText("2345")
                tab._connect()
                connect_host.assert_called_once_with("10.20.30.40", 2345)
                endpoint = self.root / "config" / "tcp_settings.json"
                self.assertFalse(endpoint.exists())

                tab._on_connected()
                self.assertEqual(
                    json.loads(endpoint.read_text(encoding="utf-8")),
                    {"address": "10.20.30.40", "port": 2345})

                connect_host.reset_mock()
                tab._field_rows[0]["name"].setText("width")
                tab._field_rows[0]["value"].setText("12.5")
                with patch("src.ui.tcp_tab.QMessageBox.information"):
                    tab._save()
                connect_host.assert_not_called()
                results = self.root / "calibration_data" / "tcp_fields.json"
                self.assertEqual(json.loads(results.read_text(encoding="utf-8"))["fields"][0]["value"],
                                 12.5)
            finally:
                tab._stop()
                tab.close()

    def test_tcp_restores_saved_endpoint_without_connecting(self):
        endpoint = self.root / "config" / "tcp_settings.json"
        endpoint.parent.mkdir(parents=True, exist_ok=True)
        endpoint.write_text(json.dumps({"address": "10.0.0.8", "port": 4001}),
                            encoding="utf-8")
        with patch("src.ui.tcp_tab.QTcpSocket.connectToHost") as connect_host:
            tab = TCPTab()
            try:
                self.assertEqual(tab.ip_edit.text(), "10.0.0.8")
                self.assertEqual(tab.port_edit.text(), "4001")
                self.assertEqual(tab.socket.state(), QTcpSocket.UnconnectedState)
                connect_host.assert_not_called()
            finally:
                tab._stop()
                tab.close()

    def test_child_process_environment_uses_only_getyolo_root(self):
        from src.ui.process_runner import _child_env

        env = _child_env()
        self.assertEqual(env[PROJECT_ROOT_ENV], str(self.root))
        self.assertNotIn("DOBOT_PROJECT_ROOT", env)


if __name__ == "__main__":
    unittest.main()
