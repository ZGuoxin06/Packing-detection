# -*- coding: utf-8 -*-
"""Hardware-free regression tests for the local Web calibration workbench."""

import contextlib
import io
import json
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.calibrate_handeye import save_se3_result  # noqa: E402
from src.calibration.web_workbench.algorithms.auto_calibration_preview import (  # noqa: E402
    recorded_pose_preview,
)
from src.calibration.web_workbench.algorithms.auto_calibration_sim import (  # noqa: E402
    OfflineCalibrationTask,
)
from src.calibration.web_workbench.algorithms.board_detect import (  # noqa: E402
    grid_symmetry_permutations,
    orientation_candidates,
)
from src.calibration.web_workbench.algorithms.config import (  # noqa: E402
    BOARD_PITCH_MM,
    DUAL_ARM,
    EYE_IN_HAND,
    EYE_TO_HAND,
    STEREO,
)
from src.calibration.web_workbench.algorithms.handeye_solver import (  # noqa: E402
    _refine_fixed_board,
    _resolve_orientation_candidates,
    reject_inconsistent_samples,
    rotation_axis_coverage,
    solve_handeye,
    validate_handeye_holdout,
)
from src.calibration.web_workbench.algorithms.pnp import (  # noqa: E402
    _matrix_from_pose,
    board_object_points,
    pnp_candidates,
    pnp_pose,
)
from src.calibration.web_workbench.algorithms.quality_gate import (  # noqa: E402
    handeye_write_block_reason,
)
from src.calibration.web_workbench.algorithms.stereo_solver import (  # noqa: E402
    compose_external_bridge,
    compose_external_pair,
    compose_wrist_stereo,
    solve_stereo_from_camera_board_poses,
    solve_stereo_with_orientation_candidates,
)
from src.calibration.web_workbench.core import (  # noqa: E402
    WorkbenchCore,
    _pose_dict,
)
from src.calibration.web_workbench.models import CalibrationError  # noqa: E402
from src.calibration.web_workbench.server import LocalCalibrationServer  # noqa: E402
from src.cameras.camera_hub import CameraHub  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "calibration" / "web_assets"
K = np.array([[900.0, 0.0, 320.0], [0.0, 900.0, 240.0], [0.0, 0.0, 1.0]])
D = np.zeros(5, dtype=np.float64)
OBJECT_POINTS = board_object_points(25.0)


def transform(euler_deg=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0)):
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_euler(
        "xyz", euler_deg, degrees=True).as_matrix()
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix


def project(T_cam_board):
    rvec = cv2.Rodrigues(T_cam_board[:3, :3])[0]
    centers, _ = cv2.projectPoints(
        OBJECT_POINTS, rvec, T_cam_board[:3, 3], K, D)
    return centers.reshape(49, 2)


def all_board_depths_positive(T_cam_board):
    depths = (T_cam_board[:3, :3] @ OBJECT_POINTS.T
              + T_cam_board[:3, 3, None])[2]
    return bool(np.all(depths > 0.0))


def encoded_png(color=17):
    image = np.full((64, 80, 3), color, dtype=np.uint8)
    image[:, :, 1] = color + 5
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise AssertionError("could not encode fixture PNG")
    return data.tobytes()


def pose_json(T_base_tcp):
    return json.dumps(_pose_dict(T_base_tcp)).encode("utf-8")


def wait_for_frame(hub, camera_id, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = hub.get_frame(camera_id)
        if frame is not None:
            return frame
        time.sleep(0.02)
    raise AssertionError(f"no cached frame from {camera_id}")


def multipart(fields, files):
    boundary = "----GetYoloRegression7x7Boundary"
    chunks = []
    for name, value in fields.items():
        chunks.extend([
            f"--{boundary}\r\n".encode("ascii"),
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("ascii"),
            str(value).encode("utf-8"), b"\r\n",
        ])
    for field_name, filename, content_type, data in files:
        chunks.extend([
            f"--{boundary}\r\n".encode("ascii"),
            (f'Content-Disposition: form-data; name="{field_name}"; '
             f'filename="{filename}"\r\n').encode("utf-8"),
            f"Content-Type: {content_type}\r\n\r\n".encode("ascii"),
            data, b"\r\n",
        ])
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class Fake2D:
    """A frame-producing 2D device; no SDK, network, or Qt objects."""

    def __init__(self, camera_id="cam_a", connected=False):
        self.camera_id = camera_id
        self.connected = connected
        self.width = 80
        self.height = 64
        self.calib_profile = "default"
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.get_frame_calls = 0
        self.color = 17

    def connect(self):
        self.connect_calls += 1
        self.connected = True
        return True

    def disconnect(self):
        self.disconnect_calls += 1
        self.connected = False

    def get_frame(self):
        self.get_frame_calls += 1
        if not self.connected:
            return None
        return np.full((self.height, self.width, 3), self.color, dtype=np.uint8)


class FakeD435(Fake2D):
    """A RealSense-shaped fake using start/stop/get_frames instead of connect."""

    def __init__(self, camera_id="cam_b", connected=False):
        super().__init__(camera_id, connected)
        self.pipeline = object() if connected else None
        self.rgb_res = (80, 64)
        self.start_calls = 0
        self.stop_calls = 0

    def start(self):
        self.start_calls += 1
        self.pipeline = object()
        return object()

    def stop(self):
        self.stop_calls += 1
        self.pipeline = None

    def get_frames(self):
        self.get_frame_calls += 1
        if self.pipeline is None:
            return None, None
        image = np.full((self.height, self.width, 3), self.color,
                        dtype=np.uint8)
        return image, None


class FakeRobot:
    def __init__(self):
        self.feedback_calls = 0
        self.disconnect_calls = 0
        self.pose = [350.0, 400.0, 420.0, 6.0, 0.0, 0.0]

    def connect_feedback_only(self):
        self.feedback_calls += 1
        return True

    def connect(self):
        raise AssertionError("the workbench must not request motion control")

    def get_pose(self):
        return list(self.pose)

    def disconnect(self):
        self.disconnect_calls += 1


class WorkbenchTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="getyolo-web-test-")
        self.root = Path(self.temp.name)
        self.hubs = []

    def tearDown(self):
        for hub in self.hubs:
            hub.shutdown()
        self.temp.cleanup()

    def make_hub(self):
        # A real temporary cameras.json prevents fallback to repository config.
        config = self.root / "config" / "cameras.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps({"cameras": [
            {"id": "cam_a", "driver": "test2d", "label": "2D",
             "resolution": [80, 64], "calib_profile": "test_a"},
            {"id": "cam_b", "driver": "realsense", "label": "D435",
             "resolution": [80, 64], "calib_profile": "test_b"},
        ]}), encoding="utf-8")
        self.cam_a = Fake2D()
        self.cam_b = FakeD435()
        hub = CameraHub({"cam_a": self.cam_a, "cam_b": self.cam_b},
                        project_root=self.root)
        self.hubs.append(hub)
        return hub

    def make_core(self):
        hub = self.make_hub()
        return WorkbenchCore(hub, project_root=self.root), hub

    def start_server(self, core):
        server = LocalCalibrationServer(core, ASSETS)
        self.addCleanup(server.stop)
        server.start()
        return server

    @staticmethod
    def request(server, path, method="GET", body=None, headers=None):
        merged = {"X-GetYolo-Token": server.token}
        merged.update(headers or {})
        if isinstance(body, dict):
            body = json.dumps(body).encode("utf-8")
            merged.setdefault("Content-Type", "application/json")
        request = Request(server.base_url + path, data=body, headers=merged,
                          method=method)
        with urlopen(request, timeout=5.0) as response:
            return response.status, response.headers, response.read()

    def http_status(self, url, method="GET", body=None, headers=None):
        try:
            with urlopen(Request(url, data=body, headers=headers or {},
                                 method=method), timeout=5.0) as response:
                return response.status, response.read()
        except HTTPError as exc:
            return exc.code, exc.read()

    def import_images(self, core, images, poses=b"", workflow=EYE_IN_HAND,
                      camera_a="cam_a", camera_b="", side="left",
                      intrinsics=None):
        files = []
        if workflow == STEREO:
            for name, data in images:
                field = "files_a" if name.lower().startswith("a_") else "files_b"
                files.append((field, name, "image/png", data))
        else:
            files = [("files", name, "image/png", data) for name, data in images]
        if poses:
            files.append(("pose", "poses.json", "application/json", poses))
        if intrinsics is not None:
            raw = json.dumps(intrinsics).encode("utf-8")
            files.append(("intrinsics", "intrinsics.json", "application/json", raw))
        return core.import_offline(
            [(name, data) for name, data in images], poses or None,
            intrinsics, selection={"workflow": workflow, "camera_a": camera_a,
                                   "camera_b": camera_b, "side": side},
            pitch_mm=25.0)

    def synthetic_eye_in_hand(self, count=11):
        T_tcp_cam = transform((-8.0, 4.0, 20.0), (0.04, -0.02, 0.09))
        T_base_board = transform((0.0, 0.0, 0.0), (0.0, 0.0, 0.6))
        eulers = [[6, 0, 0], [0, 8, 0], [0, 0, 10], [8, 6, -5],
                  [-10, 4, 6], [5, -8, -8], [-7, -7, 10], [10, 5, 7],
                  [-5, 8, -6], [7, -6, 4], [-9, -4, -7]]
        samples = []
        for i in range(count):
            euler = eulers[i % len(eulers)]
            xyz = (0.035 + 0.002 * np.sin(i),
                   0.040 + 0.002 * np.cos(0.7 * i), 0.42 + 0.003 * i)
            T_base_tcp = transform(euler, xyz)
            T_cam_board = np.linalg.inv(T_base_tcp @ T_tcp_cam) @ T_base_board
            self.assertTrue(all_board_depths_positive(T_cam_board))
            samples.append((T_base_tcp, T_cam_board))
        return samples, T_tcp_cam

    def solved_core(self, workflow=EYE_IN_HAND):
        core, hub = self.make_core()
        samples, _ = self.synthetic_eye_in_hand()
        images = [(f"board_{i:02d}.png", encoded_png(10 + i))
                  for i in range(len(samples))]
        poses = json.dumps({"poses": [
            {"image": name, "xyz_m": T_base_tcp[:3, 3].tolist(),
             "quat_xyzw": Rotation.from_matrix(
                 T_base_tcp[:3, :3]).as_quat().tolist()}
            for (T_base_tcp, _), (name, _) in zip(samples, images)
        ]}).encode("utf-8")
        intrinsics = {"fx": 900.0, "fy": 900.0, "cx": 40.0, "cy": 32.0,
                      "width": 80, "height": 64, "D": D.tolist()}
        saved_centers = project(samples[0][1]).copy()
        wrong = transform((12.0, -8.0, 5.0), (0.20, 0.15, -0.12))

        candidate_call = 0

        def deterministic_candidates(_centers, _K, _distortion, _pitch):
            nonlocal candidate_call
            if candidate_call >= len(samples):
                raise AssertionError("PnP fixture called more times than samples")
            actual = samples[candidate_call][1]
            candidate_call += 1
            return [{
                "candidate_index": 0,
                "T_cam_board": actual,
                "reprojection_error_px": 0.0,
                "method": "fixture",
            }, {
                "candidate_index": 1,
                "T_cam_board": wrong,
                "reprojection_error_px": 20.0,
                "method": "fixture",
            }]

        with patch.object(core, "_detect", return_value=(saved_centers, "ok")), \
                patch("src.calibration.web_workbench.core.pnp_candidates",
                      side_effect=deterministic_candidates):
            self.import_images(core, images, poses, workflow,
                               intrinsics=intrinsics)
            npy_path = self.root / f"{workflow}_archive.npy"
            with patch("src.calibration.web_workbench.core.resolve_output_file",
                       return_value=str(npy_path)):
                solved = core.solve()
        self.assertTrue(hub.connect("cam_a", owner="web"))
        wait_for_frame(hub, "cam_a")
        return core, hub, solved, npy_path

    def good_quality_result(self):
        methods = {name: {"translation_from_park_mm": 0.0,
                          "rotation_from_park_deg": 0.0}
                   for name in ("Tsai", "Park", "Horaud", "Andreff",
                                "Daniilidis")}
        return {
            "orientation_ambiguous": False,
            "tf_timestamp_unverified_samples": [],
            "mean_reprojection_error_px": 0.1,
            "max_reprojection_error_px": 0.2,
            "translation_xyz_m": [0.04, -0.02, 0.09],
            "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "translation_deviation_mm": 0.01,
            "translation_residual_p95_mm": 0.02,
            "rotation_deviation_deg": 0.01,
            "rotation_residual_p95_deg": 0.02,
            "independent_validation": {
                "available": True, "passed": True, "ambiguous_positions": [],
                "translation_median_mm": 0.01, "translation_p95_mm": 0.02,
                "rotation_p95_deg": 0.02,
            },
            "rotation_axis_coverage": {
                "pair_count": 10, "minimum_fraction": 0.25,
                "dominant_fraction": 0.35,
                "eigenvalue_fractions": [0.25, 0.4, 0.35],
            },
            "solver_method_crosscheck": methods,
        }


class WebAssetContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (ASSETS / "index.html").read_text(encoding="utf-8")
        cls.js = (ASSETS / "app.js").read_text(encoding="utf-8")
        cls.css = (ASSETS / "style.css").read_text(encoding="utf-8")

    def test_literal_js_element_ids_exist_in_html(self):
        html_ids = set(re.findall(r'\bid="([^"]+)"', self.html))
        js_ids = set(re.findall(r"\$\(\s*(['\"])(.*?)\1\s*\)", self.js))
        referenced = {item[1] for item in js_ids}
        self.assertGreaterEqual(len(referenced), 70)
        self.assertEqual(set(), referenced - html_ids)

    def test_stage_camera_controls_are_present_and_wired(self):
        for element_id in ("stage-camera-bar", "stage-site-a", "stage-site-b",
                           "stage-cam-a-state", "stage-cam-b-state",
                           "stage-connect-btn", "stage-error"):
            self.assertIn(f'id="{element_id}"', self.html)
        self.assertIn("connectSelectedCameras", self.js)
        self.assertIn("/api/cameras/connect", self.js)
        self.assertIn("connectSelectedCameras(true)", self.js)
        self.assertIn("renderStageCameraControls();", self.js)

    def test_compact_workbench_keeps_controls_without_redundant_polling(self):
        for element_id in ("camera-count-options", "site-count-options", "site-list",
                           "site-a-select", "site-b-select", "open-data-folder",
                           "viewers", "capture-btn", "solve-btn", "write-btn",
                           "dual-panel"):
            self.assertIn(f'id="{element_id}"', self.html)
        for removed in ("inspector", "inspector-toggle", "advanced-binding-list",
                        "binding-list", "apply-btn", "safety-list", "joint-rows",
                        "pollJoints", "JOINTS_POLL_MS", "/api/joints"):
            self.assertNotIn(removed, self.html)
            self.assertNotIn(removed, self.js)
        for workflow in ("eye_in_hand", "eye_to_hand", "stereo", "dual_arm"):
            self.assertIn(f"{workflow}:", self.js)
        self.assertIn("document.activeElement !== node.ip", self.js)
        self.assertIn("input.dataset.dirty !== '1'", self.js)
        self.assertNotIn("Site 表示相机安装位置", self.html)
        self.assertIn("/api/sites", self.js)
        self.assertIn("/api/intrinsics/auto", self.js)
        self.assertIn("/api/open-folder", self.js)
        self.assertIn("打开标定数据", self.html)
        for count in ('data-count="1"', 'data-count="2"', 'data-count="4"'):
            self.assertGreaterEqual(self.html.count(count), 2)

    def test_board_pitch_limit_matches_backend(self):
        pitch_inputs = re.findall(
            r'<input\b[^>]*id="(?:board-pitch|import-pitch)"[^>]*>', self.html)
        self.assertEqual(len(pitch_inputs), 2)
        for tag in pitch_inputs:
            self.assertIn('max="500"', tag)
        self.assertIn("pitch > 500", self.js)

    def test_stereo_layout_keeps_ratio_and_scrolls_narrow_columns(self):
        compact_css = re.sub(r"\s+", " ", self.css)
        self.assertIn(".viewers.pair .viewer-frame { flex: none; aspect-ratio: 16 / 9; }",
                      compact_css)
        self.assertIn("grid-auto-rows: max-content", compact_css)
        self.assertIn(".viewers.pair { grid-template-columns: minmax(0, 1fr);",
                      compact_css)
        self.assertNotIn("inspector", compact_css)
        self.assertIn("grid-template-columns: clamp(360px, 27vw, 520px) minmax(0, 1fr);",
                      compact_css)
        self.assertIn(".sidebar {\n  display: flex;", self.css)
        mobile_css = self.css.split("@media (max-width: 760px)", 1)[1]
        self.assertRegex(mobile_css, r"\.stage\s*\{[^}]*order:\s*1")
        self.assertRegex(mobile_css, r"\.sidebar\s*\{[^}]*order:\s*2")

    def test_dual_arm_preview_and_write_remain_separate(self):
        compose_call = self.js.split("api('/api/compose'", 1)[1].split("}));", 1)[0]
        self.assertIn("confirm_write: false", compose_call)
        self.assertNotIn("confirm_write: true", self.js)
        self.assertIn("api('/api/write'", self.js)
        self.assertIn("const written = await writeCalibration()", self.js)
        self.assertIn("data.solution_stale", self.js.split(
            "async function writeCalibration()", 1)[1].split("async function openModal", 1)[0])

    def test_confirmation_token_is_never_rendered_as_raw_text(self):
        self.assertIn("const tokenStatus =", self.js)
        self.assertIn("$('token-status').textContent = tokenStatus", self.js)
        self.assertNotRegex(self.js, r"\$\('token-status'\)\.textContent\s*=\s*token\b")
        for status in ("未签发", "需要确认", "已过期"):
            self.assertIn(status, self.js)


class ConstructionAndOwnershipTests(WorkbenchTestCase):
    def test_constructs_with_fake_devices_without_connections(self):
        hub = self.make_hub()
        core = WorkbenchCore(hub, project_root=self.root)
        self.assertEqual([item["id"] for item in hub.list_cameras()],
                         ["cam_a", "cam_b"])
        self.assertEqual([item["kind"] for item in hub.list_cameras()],
                         ["2d", "depth"])
        self.assertEqual(core.board_pitch_mm, BOARD_PITCH_MM)
        self.assertEqual(core.state()["active_cameras"], ["cam_a"])
        self.assertEqual(self.cam_a.connect_calls, 0)
        self.assertEqual(self.cam_b.start_calls, 0)
        self.assertTrue((self.root / "calibration_data/web_sessions").is_dir())
        self.assertTrue((self.root / "config/calibration_results").is_dir())
        self.assertFalse(any(name.startswith(("PyQt", "PySide"))
                             for name in WorkbenchCore.__init__.__globals__))

    def test_connect_cameras_reports_partial_failure(self):
        core, _hub = self.make_core()
        with patch.object(self.cam_b, "start", return_value=False):
            result = core.connect_cameras(["cam_a", "cam_b", "missing"])
        self.assertFalse(result["ok"])
        self.assertTrue(result["results"]["cam_a"]["ok"])
        self.assertFalse(result["results"]["cam_b"]["ok"])
        self.assertIn("未知相机", result["results"]["missing"]["error"])
        self.assertTrue(self.cam_a.connected)

    def test_connect_cameras_http_route(self):
        core, _hub = self.make_core()
        server = self.start_server(core)
        status, _headers, body = self.request(
            server, "/api/cameras/connect", method="POST",
            body={"camera_ids": ["cam_a"]})
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["results"]["cam_a"]["ok"])

    def test_shared_devices_keep_ownership_but_hub_owned_devices_do_not(self):
        hub = self.make_hub()
        # Register already-connected external devices: no start/connect call.
        external_a = Fake2D(connected=True)
        external_b = FakeD435(connected=True)
        hub.register_shared("cam_a", external_a)
        hub.register_shared("cam_b", external_b)
        self.assertTrue(hub.connect("cam_a", owner="web"))
        self.assertTrue(hub.connect("cam_b", owner="web"))
        wait_for_frame(hub, "cam_a")
        wait_for_frame(hub, "cam_b")
        self.assertEqual(external_a.connect_calls, 0)
        self.assertEqual(external_b.start_calls, 0)
        self.assertFalse(hub.disconnect("cam_a", owner="other"))
        self.assertFalse(hub.disconnect("cam_b", owner="other"))
        hub.shutdown()
        self.assertTrue(external_a.connected)
        self.assertTrue(external_b.pipeline is not None)
        self.assertEqual(external_a.disconnect_calls, 0)
        self.assertEqual(external_b.stop_calls, 0)

        disconnected_a = Fake2D()
        disconnected_b = FakeD435()
        hub.register_shared("cam_a", disconnected_a)
        hub.register_shared("cam_b", disconnected_b)
        self.assertTrue(hub.connect("cam_a", owner="owner-a"))
        self.assertTrue(hub.connect("cam_b", owner="owner-b"))
        wait_for_frame(hub, "cam_a")
        wait_for_frame(hub, "cam_b")
        self.assertFalse(hub.disconnect("cam_a", owner="owner-b"))
        self.assertTrue(disconnected_a.connected)
        self.assertTrue(hub.disconnect("cam_a", owner="owner-a"))
        self.assertFalse(disconnected_a.connected)
        self.assertEqual(disconnected_a.disconnect_calls, 1)
        hub.shutdown()
        self.assertIsNone(disconnected_b.pipeline)
        self.assertEqual(disconnected_b.stop_calls, 1)

    def test_failed_disconnect_retains_ownership_and_resumes_capture(self):
        hub = self.make_hub()
        self.assertTrue(hub.connect("cam_a", owner="web"))
        wait_for_frame(hub, "cam_a")
        before = hub.channel_state("cam_a")["frame_index"]
        with patch.object(self.cam_a, "disconnect",
                          side_effect=RuntimeError("device busy")):
            self.assertFalse(hub.disconnect("cam_a", owner="web"))
        self.assertTrue(hub.is_connected("cam_a"))
        self.assertFalse(hub.disconnect("cam_a", owner="other"))
        deadline = time.monotonic() + 2.0
        while (hub.channel_state("cam_a")["frame_index"] <= before
               and time.monotonic() < deadline):
            time.sleep(0.02)
        self.assertGreater(hub.channel_state("cam_a")["frame_index"], before)
        self.assertTrue(hub.disconnect("cam_a", owner="web"))
        self.assertFalse(self.cam_a.connected)


class SiteModelTests(WorkbenchTestCase):
    def make_custom_core(self, entries, devices):
        config = self.root / "config" / "cameras.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps({"cameras": entries}), encoding="utf-8")
        hub = CameraHub(devices, project_root=self.root)
        self.hubs.append(hub)
        return WorkbenchCore(hub, project_root=self.root), hub

    def test_sites_default_to_hikvision_and_counts_validate(self):
        core, _hub = self.make_custom_core([
            {"id": "cam_w", "driver": "webcam", "label": "电脑摄像头",
             "resolution": [80, 64], "calib_profile": "default"},
            {"id": "cam_h", "driver": "hikvision", "label": "海康相机",
             "resolution": [80, 64], "calib_profile": "default"},
        ], {"cam_w": Fake2D("cam_w"), "cam_h": Fake2D("cam_h")})
        state = core.state()
        self.assertEqual(state["camera_count"], 2)
        self.assertEqual(state["site_count"], 2)
        self.assertEqual(state["visible_cameras"], ["cam_h", "cam_w"])
        self.assertEqual(state["sites"]["site_1"], "cam_h")
        self.assertEqual(state["sites"]["site_2"], "cam_w")
        self.assertEqual(state["applied"]["camera_a"], "cam_h")
        for bad in (0, 3, 5):
            with self.assertRaisesRegex(CalibrationError, "只能是"):
                core.set_sites(camera_count=bad)
            with self.assertRaisesRegex(CalibrationError, "只能是"):
                core.set_sites(site_count=bad)
        core.set_sites(camera_count=1)
        state = core.state()
        self.assertEqual(state["visible_cameras"], ["cam_h"])
        self.assertEqual(state["sites"]["site_2"], "")
        core.set_sites(camera_count=4, site_count=4)
        state = core.state()
        self.assertEqual(state["camera_count"], 4)
        self.assertEqual(state["site_count"], 4)
        self.assertEqual(state["visible_cameras"], ["cam_h", "cam_w"])
        self.assertEqual(state["sites"]["site_3"], "")
        self.assertEqual(state["sites"]["site_4"], "")

    def test_workflow_selects_site_camera_and_side_is_independent(self):
        core, _hub = self.make_core()
        core.set_sites(sites={"site_1": "cam_b", "site_2": "cam_a"})
        core.select(EYE_TO_HAND, "cam_b", side="right")
        state = core.state()
        self.assertEqual(state["applied"]["camera_a"], "cam_b")
        self.assertEqual(state["applied"]["site_a"], "site_1")
        self.assertEqual(state["applied"]["side"], "right")
        core.select(EYE_IN_HAND, "cam_b", side="left")
        state = core.state()
        self.assertEqual(state["applied"]["side"], "left")
        core.set_sites(sites={"site_1": "cam_a"})
        state = core.state()
        self.assertEqual(state["applied"]["camera_a"], "cam_a")
        self.assertEqual(state["applied"]["side"], "left")

    def test_stereo_requires_two_sites_and_http_sites_route(self):
        core, _hub = self.make_core()
        server = self.start_server(core)
        status, _headers, body = self.request(
            server, "/api/sites", method="POST",
            body={"sites": {"site_1": "cam_a", "site_2": "cam_b"}})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body.decode("utf-8"))["sites"]["site_2"], "cam_b")
        core.select(STEREO, "cam_a", "cam_b")
        state = core.state()
        self.assertEqual(state["applied"]["camera_a"], "cam_a")
        self.assertEqual(state["applied"]["camera_b"], "cam_b")
        self.assertEqual(state["applied"]["site_b"], "site_2")
        with self.assertRaisesRegex(CalibrationError, "不同相机"):
            core.select(STEREO, "cam_a", "cam_a")
        with self.assertRaisesRegex(CalibrationError, "两个 Site"):
            core.set_sites(site_count=1)
        self.assertEqual(core.site_count, 2)
        status, body = self.http_status(
            server.base_url + "/api/sites", "POST",
            json.dumps({"camera_count": 3}).encode("utf-8"),
            {"X-GetYolo-Token": server.token, "Content-Type": "application/json"})
        self.assertEqual(status, 400)
        self.assertIn("只能是", json.loads(body.decode("utf-8"))["error"])


class AutoIntrinsicsTests(WorkbenchTestCase):
    def test_realsense_driver_and_manual_precedence(self):
        core, hub = self.make_core()
        self.cam_b.intrinsics = {
            "fx": 910.0, "fy": 920.0, "cx": 41.0, "cy": 33.0,
            "width": 80, "height": 64, "distortion": [],
        }
        self.assertTrue(hub.connect("cam_b", owner="web"))
        result = core.auto_intrinsics("cam_b")
        self.assertEqual(result["source"], "driver")
        self.assertAlmostEqual(result["intrinsics"]["camera_matrix"][0][0], 910.0)
        state = core.state()
        self.assertEqual(state["channels"]["cam_b"]["intrinsics_source"], "driver")
        core.set_intrinsics("cam_b", {
            "fx": 800.0, "fy": 801.0, "cx": 40.0, "cy": 32.0,
            "width": 80, "height": 64, "distortion": [],
        })
        again = core.auto_intrinsics("cam_b")
        self.assertEqual(again["source"], "manual")
        self.assertAlmostEqual(again["intrinsics"]["camera_matrix"][1][1], 801.0)
        self.assertEqual(core.state()["channels"]["cam_b"]["intrinsics_source"], "manual")

    def test_saved_profile_is_used(self):
        core, _hub = self.make_core()
        profile_dir = self.root / "calibration_data" / "handeye"
        profile_dir.mkdir(parents=True, exist_ok=True)
        (profile_dir / "test_a.json").write_text(json.dumps({
            "intrinsics": {
                "camera_matrix": [[700.0, 0.0, 40.0],
                                  [0.0, 705.0, 32.0],
                                  [0.0, 0.0, 1.0]],
                "distortion": [0.01, -0.02, 0.0, 0.0, 0.0],
                "width": 80, "height": 64,
            }
        }), encoding="utf-8")
        result = core.auto_intrinsics("cam_a")
        self.assertEqual(result["source"], "profile")
        self.assertAlmostEqual(result["intrinsics"]["camera_matrix"][0][0], 700.0)
        self.assertEqual(core.state()["channels"]["cam_a"]["intrinsics_source"], "profile")

    def test_hikvision_without_profile_reports_explicit_error_and_http_400(self):
        config = self.root / "config" / "cameras.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps({"cameras": [
            {"id": "cam_h", "driver": "hikvision", "label": "海康相机",
             "resolution": [80, 64], "calib_profile": "hik_missing"},
        ]}), encoding="utf-8")
        hub = CameraHub({"cam_h": Fake2D("cam_h")}, project_root=self.root)
        self.hubs.append(hub)
        core = WorkbenchCore(hub, project_root=self.root)
        with self.assertRaisesRegex(CalibrationError, "海康"):
            core.auto_intrinsics("cam_h")
        server = self.start_server(core)
        status, body = self.http_status(
            server.base_url + "/api/intrinsics/auto", "POST",
            json.dumps({"camera_id": "cam_h"}).encode("utf-8"),
            {"X-GetYolo-Token": server.token, "Content-Type": "application/json"})
        self.assertEqual(status, 400)
        self.assertIn("海康", json.loads(body.decode("utf-8"))["error"])


class ServerTests(WorkbenchTestCase):
    def test_static_token_security_absent_jog_and_post_error(self):
        core, hub = self.make_core()
        server = self.start_server(core)
        self.assertGreaterEqual(len(server.token), 32)
        self.assertEqual(server.url.count(server.token), 1)
        self.assertNotEqual(server.token, "")
        for path, marker in (("/", b"<html"), ("/index.html", b"<html"),
                             ("/app.js", b"fetch"), ("/style.css", b"body")):
            status, headers, data = self.request(server, path)
            self.assertEqual(status, 200)
            self.assertIn(marker.lower(), data.lower())
            self.assertIn("no-store", headers["Cache-Control"])

        status, _, _ = self.request(server, "/api/state")
        self.assertEqual(status, 200)
        cases = [
            (f"{server.base_url}/api/state", {"Host": "evil.example"}, 403),
            (f"{server.base_url}/api/state", {
                "Host": f"127.0.0.1:{server.port + 1}"}, 403),
            (f"{server.base_url}/api/state", {
                "Origin": "http://evil.example"}, 403),
            (f"{server.base_url}/api/state", {
                "Origin": f"https://127.0.0.1:{server.port}"}, 403),
            (f"{server.base_url}/api/state", {
                "Origin": f"http://127.0.0.1:{server.port + 1}"}, 403),
            (f"{server.base_url}/api/state", {"Host": "127.0.0.1:bad"}, 403),
            (f"{server.base_url}/api/state", {
                "Origin": f"http://127.0.0.1:bad"}, 403),
            (f"{server.base_url}/api/state", {
                "Origin": f"http://user@127.0.0.1:{server.port}"}, 403),
        ]
        for url, headers, expected in cases:
            status, _ = self.http_status(url, headers=headers)
            self.assertEqual(status, expected)
        status, _ = self.http_status(
            server.base_url + "/api/state", headers={"X-GetYolo-Token": "bad"})
        self.assertEqual(status, 401)
        for method in ("GET", "POST"):
            status, body = self.http_status(
                server.base_url + "/api/jog", method=method,
                body=b"{}" if method == "POST" else None,
                headers={"X-GetYolo-Token": server.token,
                         "Content-Type": "application/json"})
            self.assertEqual(status, 404)
            self.assertIn("接口不存在".encode(), body)
        status, _, _ = self.request(
            server, "/api/state", headers={"Origin": f"http://localhost:{server.port}"})
        self.assertEqual(status, 200)
        server.stop()
        server.stop()
        self.assertTrue(server._stopped.is_set())
        self.assertFalse(server._thread.is_alive())
        self.assertEqual(server.socket.fileno(), -1)

    def test_stop_is_safe_when_start_failed(self):
        core, _ = self.make_core()
        server = LocalCalibrationServer(core, ASSETS)
        with patch.object(server, "start", side_effect=OSError("start failed")):
            with self.assertRaisesRegex(OSError, "start failed"):
                server.start()
        server.stop()
        self.assertTrue(server._stopped.is_set())
        self.assertEqual(server.socket.fileno(), -1)

    def test_open_data_folder_route(self):
        core, _hub = self.make_core()
        server = self.start_server(core)
        with patch("src.calibration.web_workbench.core.open_in_file_manager") as opener:
            status, _headers, raw = self.request(
                server, "/api/open-folder", method="POST", body={})
        self.assertEqual(status, 200)
        payload = json.loads(raw.decode("utf-8"))
        expected = self.root / "calibration_data"
        self.assertEqual(Path(payload["path"]), expected)
        self.assertEqual(Path(payload["results_path"]),
                         self.root / "config" / "calibration_results")
        self.assertTrue(expected.is_dir())
        opener.assert_called_once_with(expected)

    def test_http_offline_import_and_state_routes(self):
        core, hub = self.make_core()
        self.assertTrue(hub.connect("cam_a", owner="web"))
        wait_for_frame(hub, "cam_a")
        samples, _ = self.synthetic_eye_in_hand(5)
        images = [(f"board_{i}.png", encoded_png(20 + i)) for i in range(5)]
        poses = json.dumps({"poses": [
            {"image": name, "xyz_m": A[:3, 3].tolist(),
             "quat_xyzw": Rotation.from_matrix(A[:3, :3]).as_quat().tolist()}
            for (A, _), (name, _) in zip(samples, images)
        ]}).encode("utf-8")
        intrinsics = {"fx": 900.0, "fy": 900.0, "cx": 40.0, "cy": 32.0,
                      "width": 80, "height": 64, "D": D.tolist()}
        files = [("files", name, "image/png", data) for name, data in images]
        files.extend([
            ("pose", "poses.json", "application/json", poses),
            ("intrinsics", "intrinsics.json", "application/json",
             json.dumps(intrinsics).encode("utf-8")),
        ])
        body, content_type = multipart({
            "workflow": EYE_IN_HAND, "camera_a": "cam_a", "side": "left",
            "pitch_mm": "25",
        }, files)
        server = self.start_server(core)
        with patch.object(core, "_detect", return_value=(
                np.zeros((49, 2), dtype=np.float64), "ok")):
            status, _, raw = self.request(
                server, "/api/import", method="POST", body=body,
                headers={"Content-Type": content_type})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["samples"], 5)
        status, _, raw = self.request(server, "/api/sessions")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(raw)["sessions"]), 1)
        status, _, raw = self.request(server, "/api/state")
        state = json.loads(raw)
        self.assertEqual(state["session"]["records"], 5)
        self.assertFalse(state["safety"]["motion_enabled"])

    def test_mjpeg_contains_real_decodable_jpeg(self):
        core, hub = self.make_core()
        self.assertTrue(hub.connect("cam_a", owner="web"))
        frame = wait_for_frame(hub, "cam_a")
        self.assertEqual(frame.shape, (64, 80, 3))
        server = self.start_server(core)
        request = Request(server.base_url + "/stream/cam_a?token=" + server.token)
        with urlopen(request, timeout=5.0) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("multipart/x-mixed-replace", response.headers["Content-Type"])
            boundary = response.readline()
            self.assertEqual(boundary, b"--frame\r\n")
            headers = {}
            while True:
                line = response.readline()
                if line == b"\r\n":
                    break
                key, value = line.decode("ascii").split(":", 1)
                headers[key.lower()] = value.strip()
            self.assertEqual(headers["content-type"], "image/jpeg")
            jpeg = response.read(int(headers["content-length"]))
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        self.assertTrue(jpeg.endswith(b"\xff\xd9"))
        decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8),
                               cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, (64, 80, 3))


class SessionImportTests(WorkbenchTestCase):
    def test_session_select_sites_and_duplicate_binding_is_atomic(self):
        core, _ = self.make_core()
        self.assertEqual(core.state()["sites"]["site_1"], "cam_a")
        self.assertEqual(core.state()["sites"]["site_2"], "cam_b")
        core.select(EYE_IN_HAND, "cam_a", side="left")
        created = core.new_session()
        session_path = Path(created["session"]["dir"])
        self.assertTrue((session_path / "images").is_dir())
        self.assertTrue((session_path / "results").is_dir())
        before = dict(core.sites)
        swapped = core.set_sites(sites={"site_1": "cam_b", "site_2": "cam_a"})
        self.assertEqual(swapped["sites"]["site_1"], "cam_b")
        self.assertEqual(swapped["sites"]["site_2"], "cam_a")
        before = dict(core.sites)
        with self.assertRaisesRegex(CalibrationError, "未知相机"):
            core.set_sites(sites={"site_1": "missing"})
        self.assertEqual(core.sites, before)
        with self.assertRaisesRegex(CalibrationError, "显示范围"):
            core.set_sites(camera_count=1, sites={"site_2": "cam_b"})
        self.assertEqual(core.sites, before)
        core.set_sites(sites={"site_1": "cam_a", "site_2": "cam_b"})
        opened = core.open_session(str(session_path))
        self.assertEqual(opened["session"]["name"], session_path.name)
        self.assertEqual(core.state()["session"]["records"], 0)
        with self.assertRaisesRegex(CalibrationError, "流程不一致|样本集"):
            core.select(STEREO, "cam_a", "cam_b")
            core.capture()

    def test_single_offline_import_requires_pose_and_keeps_intrinsics(self):
        core, _ = self.make_core()
        samples, _ = self.synthetic_eye_in_hand(3)
        images = [(f"single_{i}.png", encoded_png(30 + i)) for i in range(3)]
        with patch.object(core, "_detect", return_value=(
                project(samples[0][1]), "ok")):
            with self.assertRaisesRegex(CalibrationError, "需要位姿"):
                self.import_images(core, images)
            poses = json.dumps({"poses": [
                {"image": name, "xyz_m": A[:3, 3].tolist(),
                 "quat_xyzw": Rotation.from_matrix(A[:3, :3]).as_quat().tolist()}
                for (A, _), (name, _) in zip(samples, images)
            ]}).encode("utf-8")
            result = self.import_images(
                core, images, poses,
                intrinsics={"fx": 900.0, "fy": 900.0, "cx": 40.0, "cy": 32.0,
                            "width": 80, "height": 64, "D": D.tolist()})
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["missing_poses"], 0)
        records = core._session.records()
        self.assertEqual([item["index"] for item in records], [1, 2, 3])
        for record in records:
            self.assertEqual(np.asarray(record["image_points_px"]).shape, (49, 2))
            np.testing.assert_allclose(
                record["camera_matrix"],
                [[900.0, 0.0, 40.0], [0.0, 900.0, 32.0], [0.0, 0.0, 1.0]])
            self.assertEqual(record["pose_source"], "offline_import")
            self.assertFalse(record["timing_verified"])
            self.assertEqual(record["tf_check"], "not_available")
            self.assertIsNone(record["image_timestamp_ns"])
            self.assertEqual(record["image_clock_domain"], "unknown")
            self.assertEqual(record["pose_clock_domain"], "unknown")
            self.assertIsNone(record["image_pose_skew_ms"])
            self.assertEqual(record["timestamp_source"], "unknown")
            self.assertEqual(record["intrinsics_source"], "offline_import")
            self.assertTrue((core._session.images_dir / record["image"]).is_file())
        with patch.object(core, "_detect", return_value=(
                project(samples[0][1]), "ok")):
            with self.assertRaisesRegex(CalibrationError, "分辨率.*不匹配"):
                self.import_images(
                    core, images[:1], poses,
                    intrinsics={"fx": 900.0, "fy": 900.0, "cx": 40.0, "cy": 32.0,
                                "width": 81, "height": 64, "D": D.tolist()})

    def test_stereo_offline_import_pairs_images_without_poses(self):
        core, _ = self.make_core()
        images = []
        for i in range(3):
            images.extend([(f"a_{i:03d}.png", encoded_png(40 + i)),
                           (f"b_{i:03d}.png", encoded_png(60 + i))])
        with patch.object(core, "_detect", return_value=(
                np.zeros((49, 2), dtype=np.float64), "ok")):
            result = self.import_images(
                core, images, workflow=STEREO,
                camera_a="cam_a", camera_b="cam_b",
                intrinsics={"cameras": {
                    "cam_a": {"fx": 900.0, "fy": 900.0, "cx": 40.0, "cy": 32.0,
                              "width": 80, "height": 64},
                    "cam_b": {"fx": 900.0, "fy": 900.0, "cx": 40.0, "cy": 32.0,
                              "width": 80, "height": 64},
                }})
        self.assertEqual(result["samples"], 3)
        for record in core._session.records():
            self.assertEqual(record["kind"], "stereo")
            self.assertEqual(set(record["images"]), {"cam_a", "cam_b"})
            self.assertEqual(record["tcp_poses"], {})
            self.assertFalse(record["timing_verified"])
            self.assertEqual(record["tf_check"], "not_available")


class PnPTests(unittest.TestCase):
    def test_ordinary_pose_and_all_point_positive_depth_filter(self):
        truth = transform((-7.0, 5.0, 12.0), (0.06, -0.04, 0.72))
        centers = project(truth)
        pose, error = pnp_pose(centers, K, D, 25.0)
        np.testing.assert_allclose(pose, truth, atol=1e-7)
        self.assertLess(error, 1e-4)
        self.assertTrue(all_board_depths_positive(pose))
        # The board origin may remain in front while its far corners are
        # behind; filtering must inspect all 49 points, not only the origin.
        tilted = transform((179.0, 90.0, 0.0), (0.0, 0.0, 0.1))
        self.assertGreater(tilted[2, 3], 0.0)
        self.assertFalse(all_board_depths_positive(tilted))
        self.assertIsNone(_matrix_from_pose(
            Rotation.from_matrix(tilted[:3, :3]).as_rotvec(),
            tilted[:3, 3], OBJECT_POINTS))

    def test_d4_candidates_match_their_labeled_reprojections(self):
        truth = transform((3.0, -5.0, 15.0), (0.04, -0.02, 0.09))
        board = transform((0.0, 0.0, 0.0), (0.0, 0.0, 0.6))
        T_cam_board = np.linalg.inv(
            transform((8.0, 12.0, -6.0), (0.035, 0.04, 0.42))
            @ truth) @ board
        self.assertTrue(all_board_depths_positive(T_cam_board))
        centers = project(T_cam_board)
        candidates = pnp_candidates(centers, K, D, 25.0)
        self.assertGreaterEqual(len(candidates), 8)
        labelings = orientation_candidates(centers)
        for candidate in candidates:
            matrix = candidate["T_cam_board"]
            self.assertTrue(all_board_depths_positive(matrix))
            rvec = cv2.Rodrigues(matrix[:3, :3])[0]
            projected = cv2.projectPoints(
                OBJECT_POINTS, rvec, matrix[:3, 3], K, D)[0].reshape(49, 2)
            error = float(np.mean(np.linalg.norm(
                projected - labelings[candidate["candidate_index"]], axis=1)))
            self.assertAlmostEqual(error, candidate["reprojection_error_px"],
                                   places=8)
        permutations = grid_symmetry_permutations()
        self.assertEqual(len(permutations), 8)
        self.assertEqual(len({tuple(item) for item in permutations}), 8)

    def test_insufficient_candidates_raise(self):
        degenerate = np.column_stack((np.zeros(49), np.zeros(49)))
        with self.assertRaisesRegex(ValueError, "候选|PnP"):
            pnp_candidates(degenerate, K, D, 25.0)


class HandEyeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples, cls.truth = WorkbenchTestCase().synthetic_eye_in_hand()

    def test_park_soft_l1_holdout_and_3d_axis_coverage(self):
        for T_base_tcp, T_cam_board in self.samples:
            self.assertTrue(all_board_depths_positive(T_cam_board))
        result = solve_handeye(self.samples, EYE_IN_HAND)
        self.assertEqual(result["refinement"], "robust fixed-board SE(3) soft-L1")
        self.assertLess(np.linalg.norm(
            np.asarray(result["translation_xyz_m"]) - self.truth[:3, 3]), 1e-6)
        self.assertLess(result["translation_deviation_mm"], 1e-4)
        self.assertLess(result["rotation_deviation_deg"], 1e-4)
        self.assertGreaterEqual(
            sum("error" not in value for value in
                result["solver_method_crosscheck"].values()), 3)
        validation = validate_handeye_holdout(self.samples, EYE_IN_HAND)
        self.assertTrue(validation["available"])
        self.assertTrue(validation["passed"])
        self.assertEqual(validation["validation_positions"], [4, 9])
        self.assertLess(validation["translation_p95_mm"], 1e-4)
        coverage = rotation_axis_coverage(
            [item[0] for item in self.samples])
        self.assertGreater(coverage["pair_count"], 10)
        self.assertGreater(coverage["minimum_fraction"], 0.1)
        self.assertLess(coverage["dominant_fraction"], 0.7)
        self.assertAlmostEqual(sum(coverage["eigenvalue_fractions"]), 1.0)
        single_axis = [transform((0, 0, angle)) for angle in range(0, 60, 5)]
        self.assertGreater(
            rotation_axis_coverage(single_axis)["dominant_fraction"], 0.95)

        # Exercise the actual robust fixed-board objective used after Park.
        refined = _refine_fixed_board(self.samples, self.truth, EYE_IN_HAND)
        np.testing.assert_allclose(refined, self.truth, atol=1e-6)

    def test_direction_candidate_disambiguation(self):
        options = []
        for _T_base_tcp, T_cam_board in self.samples:
            candidates = [T_cam_board]
            wrong = transform((12.0, -8.0, 5.0), (0.20, 0.15, -0.12))
            candidates.append(wrong)
            options.append(candidates)
        samples = [(A, options[i][0]) for i, (A, _C) in enumerate(self.samples)]
        assignment, score, ambiguous = _resolve_orientation_candidates(
            [item[0] for item in samples], options, EYE_IN_HAND)
        self.assertEqual(assignment, [0] * len(samples))
        self.assertLess(score, 1e-5)
        self.assertFalse(ambiguous)
        result = solve_handeye(samples, EYE_IN_HAND, options)
        self.assertFalse(result["orientation_ambiguous"])
        self.assertEqual(result["orientation_candidate_indices"],
                         [0] * len(samples))
        self.assertLess(np.linalg.norm(
            np.asarray(result["translation_xyz_m"]) - self.truth[:3, 3]), 1e-6)

    def test_real_pnp_candidates_support_independent_handeye_holdout(self):
        candidate_sets, samples = [], []
        for T_base_tcp, T_cam_board in self.samples:
            candidates = pnp_candidates(project(T_cam_board), K, D, 25.0)
            self.assertGreaterEqual(len(candidates), 8)
            samples.append((T_base_tcp, T_cam_board))
            candidate_sets.append([item["T_cam_board"] for item in candidates])
        validation = validate_handeye_holdout(
            samples, EYE_IN_HAND, candidate_sets)
        self.assertTrue(validation["available"])
        self.assertTrue(validation["passed"])
        self.assertEqual(validation["ambiguous_positions"], [])
        self.assertLess(validation["translation_p95_mm"], 1e-3)
        self.assertLess(validation["rotation_p95_deg"], 1e-3)
        solved = solve_handeye(samples, EYE_IN_HAND, candidate_sets)
        self.assertFalse(solved["orientation_ambiguous"])
        self.assertLess(np.linalg.norm(
            np.asarray(solved["translation_xyz_m"]) - self.truth[:3, 3]), 1e-5)
        kept, rejected = reject_inconsistent_samples(samples)
        self.assertEqual(len(kept), len(samples))
        self.assertEqual(rejected, [])


class StereoAndCompositionTests(unittest.TestCase):
    def test_stereo_relative_pose_and_orientation_candidates(self):
        truth = transform((4.0, -7.0, 3.0), (-0.12, 0.01, 0.02))
        T_cam_a_board = transform((8.0, 4.0, -3.0), (0.02, -0.01, 0.65))
        T_cam_b_board = np.linalg.inv(truth) @ T_cam_a_board
        pairs = [(T_cam_a_board, T_cam_b_board) for _ in range(4)]
        result = solve_stereo_from_camera_board_poses(pairs)
        np.testing.assert_allclose(result["T_parent_child"], truth, atol=1e-10)
        self.assertAlmostEqual(result["baseline_m"], np.linalg.norm(truth[:3, 3]))
        self.assertLess(result["translation_deviation_mm"], 1e-8)
        wrong = transform((-5.0, 8.0, 2.0), (0.15, -0.13, 0.04))
        wrong_b = np.linalg.inv(wrong) @ T_cam_a_board
        candidates = []
        for i in range(6):
            if i == 0:
                # Different hypotheses exist, so ambiguity must be reported
                # rather than silently selecting one from repeated geometry.
                candidates.append([
                    (0, T_cam_a_board, T_cam_b_board),
                    (1, T_cam_a_board, wrong_b),
                ])
            else:
                # Later pairs strongly reject the wrong alternative.
                candidates.append([
                    (0, T_cam_a_board, T_cam_b_board),
                    (1, T_cam_a_board, wrong_b + transform(
                        translation=(1.0 + i * 0.1, 0.0, 0.0))),
                ])
        resolved = solve_stereo_with_orientation_candidates(candidates)
        self.assertFalse(resolved["orientation_ambiguous"])
        self.assertEqual(resolved["orientation_candidate_indices"], [0] * 6)
        np.testing.assert_allclose(resolved["T_parent_child"], truth, atol=1e-10)
        ambiguous = solve_stereo_with_orientation_candidates([
            [(0, T_cam_a_board, T_cam_b_board),
             (1, T_cam_a_board, wrong_b)] for _ in range(3)])
        self.assertTrue(ambiguous["orientation_ambiguous"])

    def test_three_dual_arm_composition_modes(self):
        left_base_right_base = transform((12.0, -5.0, 8.0),
                                         (0.55, -0.12, 0.08))
        left_base_left_cam = transform((-6.0, 3.0, 4.0), (-0.2, 0.1, 0.4))
        right_base_right_cam = transform((7.0, -2.0, -5.0), (0.3, 0.2, 0.5))
        composed = compose_external_pair(left_base_left_cam,
                                         right_base_right_cam)
        expected = left_base_left_cam @ np.linalg.inv(right_base_right_cam)
        np.testing.assert_allclose(composed, expected, atol=1e-12)
        self.assertTrue(np.allclose(np.linalg.det(composed[:3, :3]), 1.0))

        left_tcp_left_cam = transform((5.0, -3.0, 8.0), (0.04, -0.02, 0.09))
        right_tcp_right_cam = transform((-4.0, 6.0, 3.0), (0.03, 0.01, 0.08))
        left_base_left_tcp = transform((9.0, 2.0, -4.0), (0.3, -0.1, 0.4))
        right_base_right_tcp = transform((-7.0, 5.0, 6.0), (0.4, 0.2, 0.5))
        left_cam_right_cam = (np.linalg.inv(left_tcp_left_cam)
                              @ np.linalg.inv(left_base_left_tcp)
                              @ left_base_right_base
                              @ right_base_right_tcp
                              @ right_tcp_right_cam)
        wrist = compose_wrist_stereo(
            left_tcp_left_cam, right_tcp_right_cam, left_cam_right_cam,
            left_base_left_tcp, right_base_right_tcp)
        np.testing.assert_allclose(wrist, left_base_right_base, atol=1e-10)

        base_tcp = transform((3.0, -6.0, 9.0), (0.25, 0.1, 0.35))
        base_external = transform((-8.0, 4.0, 2.0), (-0.4, 0.15, 0.6))
        tcp_wrist_cam = transform((6.0, 2.0, -7.0), (0.04, -0.02, 0.09))
        wrist_external = (np.linalg.inv(base_tcp @ tcp_wrist_cam)
                          @ base_external)
        bridge = compose_external_bridge(
            base_tcp, tcp_wrist_cam, wrist_external)
        np.testing.assert_allclose(bridge, base_external, atol=1e-10)


class QualityAndPersistenceTests(WorkbenchTestCase):
    def test_strict_and_relaxed_quality_gates(self):
        result = self.good_quality_result()
        self.assertEqual(handeye_write_block_reason(result), "")
        self.assertEqual(handeye_write_block_reason(result, policy="relaxed"), "")
        relaxed = dict(result)
        relaxed["independent_validation"] = {
            **result["independent_validation"], "passed": False,
            "translation_median_mm": 1.5, "translation_p95_mm": 4.0,
            "rotation_p95_deg": 1.0,
        }
        self.assertIn("留出", handeye_write_block_reason(relaxed))
        self.assertEqual(handeye_write_block_reason(relaxed, policy="relaxed"), "")
        timestamp = dict(result)
        timestamp["tf_timestamp_unverified_samples"] = [3]
        self.assertIn("TF", handeye_write_block_reason(timestamp))
        self.assertIn("TF", handeye_write_block_reason(timestamp, policy="relaxed"))
        ambiguous = dict(result)
        ambiguous["orientation_ambiguous"] = True
        self.assertIn("歧义", handeye_write_block_reason(ambiguous))
        missing = dict(result)
        missing["independent_validation"] = {"available": False}
        self.assertIn("留出", handeye_write_block_reason(missing))
        excessive_mean = dict(result, mean_reprojection_error_px=1.1)
        excessive_max = dict(result, max_reprojection_error_px=2.1)
        self.assertIn("重投影", handeye_write_block_reason(excessive_mean))
        self.assertIn("重投影", handeye_write_block_reason(excessive_mean, policy="relaxed"))
        self.assertIn("重投影", handeye_write_block_reason(excessive_max))
        self.assertIn("重投影", handeye_write_block_reason(excessive_max, policy="relaxed"))

    def test_solve_write_confirmation_stale_backup_and_archive_keys(self):
        core, hub, solved, npy_path = self.solved_core()
        target = Path(solved["config_path"])
        self.assertFalse(solved["written"])
        self.assertFalse(target.exists())
        np.save(npy_path, {
            "transform_matrix": [[1.0, 0.0], [0.0, 1.0]],
            "pixel_to_mm_scale": 0.25,
            "custom": {"keep": True},
            "meta": {"width": 80},
        })
        old_yaml = "type: old\ncustom: preserve-me\n"
        target.write_text(old_yaml, encoding="utf-8")
        with self.assertRaisesRegex(CalibrationError, "确认|令牌"):
            core.write_result(False, "")
        state = core.state()
        self.assertTrue(state["solution_write_warnings"])
        token = state["solution_write_confirmation_token"]
        self.assertEqual(state["solution_write_policy"],
                         "operator_confirmed_warning")
        with self.assertRaisesRegex(CalibrationError, "确认|令牌"):
            core.write_result(True, "wrong-token")
        written = core.write_result(True, token)
        self.assertTrue(written["written"])
        self.assertTrue(Path(written["backup_path"]).is_file())
        backups = list(target.parent.glob(target.name + ".*.bak"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), old_yaml)
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        self.assertFalse(data["timing_verified"])
        self.assertEqual(data["tf_check"], "not_available")
        self.assertEqual(data["write_quality_policy"], "operator_confirmed_warning")
        self.assertEqual(data["strict_quality_gate"], "failed")
        self.assertIn("se3", data)
        archive = np.load(npy_path, allow_pickle=True).item()
        self.assertEqual(archive["transform_matrix"], [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(archive["pixel_to_mm_scale"], 0.25)
        self.assertEqual(archive["custom"], {"keep": True})
        self.assertEqual(archive["meta"]["width"], 80)
        self.assertFalse(archive["meta"]["timing_verified"])
        self.assertTrue(list(npy_path.parent.glob(npy_path.name + ".*.bak")))

        with patch.object(core, "_detect", return_value=(
                np.zeros((49, 2), dtype=np.float64), "ok")):
            core.capture()
        self.assertTrue(core.state()["solution_stale"])
        with self.assertRaisesRegex(CalibrationError, "重新求解"):
            core.write_result(True, token)

    def test_save_se3_result_preserves_every_existing_non_se3_key(self):
        archive = self.root / "preserve.npy"
        original = {
            "transform_matrix": [[0.2, 0.3], [0.4, 0.5]],
            "pixel_to_mm_scale": 0.125,
            "custom": {"nested": [1, 2, 3]},
            "camera_matrix": K.tolist(),
            "meta": {"profile": "fixture", "width": 80},
        }
        np.save(archive, original)
        with contextlib.redirect_stdout(io.StringIO()):
            save_se3_result(str(archive), {
                "method": "Park", "T_cam2arm": np.eye(4).tolist(),
                "mounting": EYE_IN_HAND,
            }, {"source": "web_test", "timing_verified": False})
        saved = np.load(archive, allow_pickle=True).item()
        for key, value in original.items():
            if key != "meta":
                self.assertEqual(saved[key], value)
        self.assertEqual(saved["meta"], {**original["meta"],
                                       "source": "web_test",
                                       "timing_verified": False})
        self.assertEqual(saved["se3"]["mounting"], EYE_IN_HAND)


class DualArmCoreTests(WorkbenchTestCase):
    def test_core_composes_all_sources_from_written_yaml(self):
        core, _ = self.make_core()
        left_base_right_base = transform((12.0, -5.0, 8.0),
                                         (0.55, -0.12, 0.08))
        left_base_left_cam = transform((-6.0, 3.0, 4.0), (-0.2, 0.1, 0.4))
        right_base_right_cam = transform((7.0, -2.0, -5.0), (0.3, 0.2, 0.5))
        left_tcp_left_cam = transform((5.0, -3.0, 8.0), (0.04, -0.02, 0.09))
        right_tcp_right_cam = transform((-4.0, 6.0, 3.0), (0.03, 0.01, 0.08))
        left_base_left_tcp = transform((9.0, 2.0, -4.0), (0.3, -0.1, 0.4))
        right_base_right_tcp = transform((-7.0, 5.0, 6.0), (0.4, 0.2, 0.5))
        left_cam_right_cam = (np.linalg.inv(left_tcp_left_cam)
                              @ np.linalg.inv(left_base_left_tcp)
                              @ left_base_right_base
                              @ right_base_right_tcp
                              @ right_tcp_right_cam)
        left_pose = _pose_dict(left_base_left_tcp)
        right_pose = _pose_dict(right_base_right_tcp)

        def write_yaml(name, kind, side, matrix, **extra):
            data = {"type": kind, "side": side, "written_utc": "2026-01-01",
                    "translation_xyz_m": matrix[:3, 3].tolist(),
                    "rotation_xyzw": Rotation.from_matrix(
                        matrix[:3, :3]).as_quat().tolist(), **extra}
            path = core.results_root / name
            path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
            return path

        write_yaml("left_external.yaml", EYE_TO_HAND, "left", left_base_left_cam,
                   written_utc="2026-01-01T00:00:10Z", camera_id="cam_a")
        write_yaml("right_external.yaml", EYE_TO_HAND, "right", right_base_right_cam,
                   written_utc="2026-01-01T00:00:20Z", camera_id="cam_a")
        write_yaml("left_wrist.yaml", EYE_IN_HAND, "left", left_tcp_left_cam,
                   written_utc="2026-01-01T00:00:30Z", camera_id="cam_a")
        write_yaml("right_wrist.yaml", EYE_IN_HAND, "right", right_tcp_right_cam,
                   written_utc="2026-01-01T00:00:40Z", camera_id="cam_b")
        write_yaml("stereo.yaml", STEREO, "", left_cam_right_cam,
                   written_utc="2026-01-01T00:00:50Z",
                   camera_a="cam_a", camera_b="cam_b",
                   camera_arm_sides={"cam_a": "left", "cam_b": "right"},
                   reference_arm_poses={"left": left_pose, "right": right_pose})
        core.select(DUAL_ARM)
        expected = {
            "external_pair": left_base_left_cam @ np.linalg.inv(right_base_right_cam),
            "wrist_stereo": left_base_right_base,
            "external_bridge": left_base_left_tcp @ left_tcp_left_cam
            @ left_cam_right_cam,
        }
        for source, matrix in expected.items():
            preview = core.compose(source)
            if source == "external_bridge":
                selected = next(item for item in preview["result"]["inputs"]
                                if item["type"] == EYE_IN_HAND)
                if selected["side"] == "right":
                    matrix = (right_base_right_tcp @ right_tcp_right_cam
                              @ np.linalg.inv(left_cam_right_cam))
            self.assertFalse(preview["written"])
            self.assertFalse(Path(preview["config_path"]).exists())
            token = core.state()["solution_write_confirmation_token"]
            written = core.write_result(True, token)
            self.assertTrue(written["written"])
            saved = yaml.safe_load(Path(preview["config_path"]).read_text(
                encoding="utf-8"))
            result_matrix = transform(
                Rotation.from_quat(saved["rotation_xyzw"]).as_euler("xyz", degrees=True),
                saved["translation_xyz_m"])
            np.testing.assert_allclose(result_matrix, matrix, atol=1e-8)
            self.assertFalse(saved["timing_verified"])
            self.assertEqual(saved["tf_check"], "not_available")

        stereo_path = core.results_root / "stereo.yaml"
        reversed_stereo = yaml.safe_load(stereo_path.read_text(encoding="utf-8"))
        reversed_matrix = np.linalg.inv(core._result_matrix(reversed_stereo))
        reversed_stereo["camera_a"], reversed_stereo["camera_b"] = (
            reversed_stereo["camera_b"], reversed_stereo["camera_a"])
        reversed_stereo["translation_xyz_m"] = reversed_matrix[:3, 3].tolist()
        reversed_stereo["rotation_xyzw"] = Rotation.from_matrix(
            reversed_matrix[:3, :3]).as_quat().tolist()
        stereo_path.write_text(yaml.safe_dump(reversed_stereo, allow_unicode=True),
                               encoding="utf-8")
        preview = core.compose("wrist_stereo")
        preview_matrix = core._result_matrix(preview["result"])
        np.testing.assert_allclose(preview_matrix, left_base_right_base, atol=1e-8)
        token = core.state()["solution_write_confirmation_token"]

        left_wrist_path = core.results_root / "left_wrist.yaml"
        with left_wrist_path.open("a", encoding="utf-8") as stream:
            stream.write("# changed after preview\n")
        self.assertIn("已变化", core.state()["solution_write_block_reason"])
        with self.assertRaisesRegex(CalibrationError, "已变化"):
            core.write_result(True, token)


class PreviewAndLifecycleTests(unittest.TestCase):
    def test_tcp_pose_preview_normalizes_deduplicates_and_marks_nonexecutable(self):
        quat = Rotation.from_euler("xyz", [10.0, 20.0, 30.0],
                                   degrees=True).as_quat()
        records = [
            {"index": 1, "kind": "single", "side": "left",
             "camera_id": "cam_a", "workflow": EYE_IN_HAND,
             "pose_source": "offline_import", "pose": {
                 "xyz_m": [0.1, 0.2, 0.3], "quat_xyzw": (quat * 2.0).tolist(),
                 "native_xyz_mm": [100.0, 200.0, 300.0],
                 "native_rx_ry_rz_deg": [11.0, 22.0, 33.0],
                 "euler_convention": "ZYZ", "timestamp_ns": None,
                 "timing_verified": False}},
            {"index": 2, "kind": "single", "side": "left",
             "camera_id": "cam_a", "workflow": EYE_IN_HAND,
             "pose_source": "offline_import", "pose": {
                 "xyz_m": [0.1, 0.2, 0.3], "quat_xyzw": (-quat).tolist(),
                 "euler_convention": "quat_xyzw"}},
            {"index": 3, "kind": "single", "side": "left",
             "camera_id": "cam_a", "workflow": EYE_IN_HAND,
             "pose_source": "offline_import", "pose": {
                 "xyz_m": [0.11, 0.2, 0.3], "quat_xyzw": quat.tolist(),
                 "euler_convention": "matrix"}},
            {"index": 4, "kind": "single", "side": "left",
             "camera_id": "cam_a", "workflow": EYE_IN_HAND,
             "pose_source": "legacy_joint_record", "joints_rad": [0.1] * 6},
        ]
        preview = recorded_pose_preview(records, "left", "cam_a")
        self.assertFalse(preview["executable"])
        self.assertEqual(len(preview["targets"]), 3)
        tcp = preview["targets"][0]
        self.assertEqual(tcp["kind"], "tcp_pose")
        self.assertEqual(tcp["euler_convention"], "xyz_extrinsic_deg")
        self.assertEqual(tcp["source_euler_convention"], "ZYZ")
        self.assertEqual(tcp["native_rx_ry_rz_deg"], [11.0, 22.0, 33.0])
        self.assertAlmostEqual(np.linalg.norm(tcp["quat_xyzw"]), 1.0)
        self.assertFalse(tcp["timing_verified"])
        self.assertEqual(preview["targets"][-1]["kind"], "joint_pose")
        self.assertEqual(preview, recorded_pose_preview(records, "left", "cam_a"))

    def test_synthetic_task_shutdown_joins_worker_and_prevents_restart(self):
        task = OfflineCalibrationTask()
        task.start("synthetic")
        task.shutdown()
        task.shutdown()
        self.assertIsNone(task._thread)
        with self.assertRaisesRegex(ValueError, "已关闭"):
            task.start("synthetic")
        with self.assertRaisesRegex(ValueError, "真实运动未开放"):
            OfflineCalibrationTask().start("real")


if __name__ == "__main__":
    unittest.main()
