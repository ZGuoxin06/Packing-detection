# -*- coding: utf-8 -*-
"""main_system 的无硬件回归测试：不加载权重，不连接真实相机。"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import main_system


class FakeCamera:
    def __init__(self, frame=None, connect_result=True):
        self.frame = frame
        self.connect_result = connect_result
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.settings = []
        self.default_exposure_us = 18000
        self.default_gain_db = 10.0
        self.width = 320
        self.height = 240

    def connect(self):
        self.connect_calls += 1
        return self.connect_result

    def disconnect(self):
        self.disconnect_calls += 1

    def apply_fixed_settings(self, **kwargs):
        self.settings.append(kwargs)

    def get_frame(self):
        return self.frame


class FakeDetector:
    def __init__(self, detections, noisy=False):
        self.detections = detections
        self.images = []
        self.noisy = noisy

    def detect(self, image):
        self.images.append(image)
        if self.noisy:
            print("fake detector diagnostic")
        return self.detections


class FakeCalibrator:
    def __init__(self, matrix=None, scale=0.5, loaded=False):
        if matrix is None and loaded:
            matrix = np.array([[0.5, 0.0, 10.0], [0.0, 0.5, 20.0]])
        self.transform_matrix = (None if matrix is None
                                 else np.asarray(matrix, dtype=float))
        self.pixel_to_mm_scale = scale
        self.load_calls = []
        self.loaded = loaded

    def load_calibration(self, path, cam=None):
        self.load_calls.append((path, cam))
        self.loaded = True
        if self.transform_matrix is None:
            self.transform_matrix = np.array([[0.5, 0.0, 10.0],
                                              [0.0, 0.5, 20.0]])
        self.pixel_to_mm_scale = 0.5

    def pixel_to_robot(self, u, v):
        if not self.loaded or self.transform_matrix is None:
            raise RuntimeError("未标定")
        matrix = self.transform_matrix
        x = matrix[0, 0] * u + matrix[0, 1] * v
        y = matrix[1, 0] * u + matrix[1, 1] * v
        x += matrix[0, 2] if matrix.shape[1] > 2 else 0.0
        y += matrix[1, 2] if matrix.shape[1] > 2 else 0.0
        return float(x), float(y)

    def pixel_size_to_mm(self, size):
        if not self.loaded or self.transform_matrix is None:
            raise RuntimeError("未标定")
        return float(size) * self.pixel_to_mm_scale


class FakePatternClassifier:
    def __init__(self, path):
        self.path = path
        self.crops = []

    def classify(self, crop):
        self.crops.append(crop)
        return "star", 0.875


class FakeCalibratorModule:
    """代替惰性标定包，确保测试不加载标定脚本或硬件驱动。"""

    def __init__(self, calibrator):
        self.calibrator = calibrator
        self.calls = 0
        self.__dict__["HandEyeCalibrator"] = lambda: self._create()

    def _create(self):
        self.calls += 1
        return self.calibrator


class CompetitionSystemTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((240, 320, 3), 127, dtype=np.uint8)
        self.detections = [{
            "bbox": [20, 30, 120, 130],
            "center": (70.0, 80.0),
            "class_id": 0,
            "class_name": "blue_cube",
            "confidence": 0.91,
        }]

    def system(self, **kwargs):
        options = {"detector": FakeDetector(self.detections)}
        options.update(kwargs)
        return main_system.CompetitionSystem(**options)

    def test_constructor_only_saves_configuration(self):
        self.assertNotIn("YOLODetector", vars(main_system))
        with mock.patch.object(main_system, "create_camera") as factory, \
                mock.patch.dict("sys.modules", {
                    "src.vision": mock.Mock(),
                    "src.vision.pattern_classifier": mock.Mock(),
                }):
            system = main_system.CompetitionSystem(
                model_path="missing.pt", calibration_file="missing.npy",
                pattern_classifier_path="missing.pth")

        self.assertIsNone(system.cam_2d)
        self.assertIsNone(system.detector)
        self.assertIsNone(system.handeye_calibrator)
        self.assertIsNone(system.pattern_classifier)
        self.assertFalse(system.handeye_loaded)
        self.assertEqual(system.model_path, "missing.pt")
        self.assertEqual(system.calibration_file, "missing.npy")
        factory.assert_not_called()
        system.close()

    def test_connect_camera_uses_registry_defaults_and_close_is_idempotent(self):
        camera = FakeCamera(self.frame)
        system = self.system()
        with mock.patch.object(main_system, "create_camera",
                               return_value=camera) as factory:
            self.assertIs(system.connect_camera(), camera)
            self.assertIs(system.connect_camera(), camera)
            system.close()
            system.close()

        factory.assert_called_once_with("primary_2d")
        self.assertEqual(camera.connect_calls, 1)
        self.assertEqual(camera.disconnect_calls, 1)
        self.assertEqual(camera.settings, [{"exposure_us": 18000, "gain_db": 10.0}])
        self.assertIsNone(system.cam_2d)
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            system.connect_camera()

    def test_explicit_camera_settings_override_registry_defaults(self):
        camera = FakeCamera(self.frame)
        system = self.system(exposure_us=25000, gain=3.5, color_boost=1.25)
        with mock.patch.object(main_system, "create_camera",
                               return_value=camera) as factory:
            system.connect_camera()
            system.close()

        factory.assert_called_once_with(
            "primary_2d", exposure_us=25000.0, gain_db=3.5, color_boost=1.25)
        self.assertEqual(camera.settings, [{"exposure_us": 25000.0, "gain_db": 3.5}])

    def test_failed_camera_connection_cleans_up(self):
        camera = FakeCamera(connect_result=False)
        system = self.system()
        with mock.patch.object(main_system, "create_camera", return_value=camera):
            with self.assertRaisesRegex(RuntimeError, "连接失败"):
                system.connect_camera()
        self.assertIsNone(system.cam_2d)
        self.assertEqual(camera.disconnect_calls, 1)
        system.close()

    def test_interrupted_camera_connection_cleans_up(self):
        camera = FakeCamera(self.frame)
        camera.connect = mock.Mock(side_effect=KeyboardInterrupt)
        system = self.system()
        with mock.patch.object(main_system, "create_camera", return_value=camera):
            with self.assertRaises(KeyboardInterrupt):
                system.connect_camera()
        self.assertIsNone(system.cam_2d)
        self.assertEqual(camera.disconnect_calls, 1)
        system.close()

    def test_uncalibrated_detection_has_no_fabricated_coordinates(self):
        system = self.system()
        result = system.detect_image(self.frame)
        obj = result["objects"][0]
        self.assertIsNone(obj["robot_position"])
        self.assertEqual(obj["center_2d"], [70.0, 80.0])
        self.assertNotIn("grasp_poses", result)
        self.assertNotIn("grasp_poses", obj)

    def test_handeye_outputs_only_two_robot_coordinates(self):
        system = self.system(calibrator=FakeCalibrator(
            np.array([[0.5, 0.0, 10.0], [0.0, 0.5, 20.0]]), scale=0.5,
            loaded=True))
        result = system.detect_image(self.frame)
        self.assertEqual(result["objects"][0]["robot_position"], [45.0, 60.0])
        system.close()

    def test_calibrator_requires_matrix_and_finite_positive_scale(self):
        matrix = np.array([[0.5, 0.0, 10.0], [0.0, 0.5, 20.0]])
        candidates = (
            (FakeCalibrator(scale=0.5), False),
            (FakeCalibrator(matrix, scale=1.0, loaded=True), True),
            (FakeCalibrator(matrix, scale=0.0, loaded=True), False),
            (FakeCalibrator(matrix, scale=float("nan"), loaded=True), False),
            (FakeCalibrator(np.full((2, 3), np.nan), scale=0.5, loaded=True), False),
        )
        for candidate, expected in candidates:
            with self.subTest(expected=expected, scale=candidate.pixel_to_mm_scale):
                system = self.system(calibrator=candidate)
                self.assertEqual(system.handeye_loaded, expected)

    def test_removed_execution_and_depth_entrypoints_are_absent(self):
        for name in ("confirm_target_removed", "setup_tasks", "run_flow",
                     "measure_target_z"):
            self.assertFalse(hasattr(main_system.CompetitionSystem, name))


class CliTests(unittest.TestCase):
    def invoke(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main_system.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_help_does_not_instantiate_system_or_load_models(self):
        for argv in (["--help"], ["-h"], ["offline", "--help"],
                     ["detect", "--help"], ["measure", "--help"]):
            with self.subTest(argv=argv), \
                    mock.patch.object(main_system, "CompetitionSystem") as system, \
                    mock.patch.object(main_system, "create_camera") as camera, \
                    mock.patch.dict("sys.modules", {"src.vision": mock.Mock()}):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    with self.assertRaises(SystemExit) as raised:
                        main_system.main(argv)
                self.assertEqual(raised.exception.code, 0)
                self.assertIn("usage:", stdout.getvalue())
                system.assert_not_called()
                camera.assert_not_called()

    def test_subcommands_are_mutually_exclusive_and_offline_requires_image(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["offline", "detect"], ["offline"]):
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit) as raised:
                        main_system.parse_cli_args(argv)
                    self.assertEqual(raised.exception.code, 2)

    def test_realtime_modes_require_explicit_camera_connection(self):
        with mock.patch.object(main_system, "CompetitionSystem") as system_type:
            for mode in ("detect", "measure"):
                with self.subTest(mode=mode):
                    code, stdout, stderr = self.invoke([mode])
                    self.assertNotEqual(code, 0)
                    self.assertEqual(stdout, "")
                    self.assertIn("--connect-camera", stderr)
            system_type.return_value.connect_camera.assert_not_called()
            system_type.return_value.close.assert_called()

    def test_measure_without_handeye_gives_clear_warning_before_connecting(self):
        with mock.patch.object(main_system, "CompetitionSystem") as system_type:
            code, stdout, stderr = self.invoke(["measure", "--connect-camera"])
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertIn("--handeye", stderr)
        self.assertIn("毫米", stderr)
        system_type.return_value.connect_camera.assert_not_called()
        system_type.return_value.close.assert_called_once()

    def test_measure_with_invalid_handeye_fails_before_detection(self):
        with mock.patch.object(main_system.CompetitionSystem, "connect_camera"), \
                mock.patch.object(main_system.CompetitionSystem, "load_detector") \
                as load_detector:
            code, stdout, stderr = self.invoke([
                "measure", "--connect-camera", "--handeye", "broken.npy"])
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertIn("无法加载有效的二维平面标定", stderr)
        load_detector.assert_not_called()

    def test_missing_offline_image_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = os.path.join(directory, "missing.png")
            code, stdout, stderr = self.invoke([
                "offline", "--image", missing, "--model", "missing.pt"])
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertIn("无法读取图片", stderr)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.image_path = os.path.join(self.temp.name, "sample.png")
        self.frame = np.full((240, 320, 3), 127, dtype=np.uint8)
        self.assertTrue(cv2.imwrite(self.image_path, self.frame))
        self.detections = [{
            "bbox": [20, 30, 120, 130],
            "center": (70.0, 80.0),
            "class_id": 0,
            "class_name": "blue_cube",
            "confidence": 0.91,
        }]

    def test_offline_fake_detector_outputs_consumable_json(self):
        detector = FakeDetector(self.detections, noisy=True)
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["offline", "--image", self.image_path, "--model", "missing.pt"]
        with mock.patch.object(main_system, "CompetitionSystem",
                               return_value=main_system.CompetitionSystem(
                                   detector=detector)), \
                mock.patch.object(main_system, "create_camera") as camera, \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main_system.main(argv)

        self.assertEqual(code, 0, stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["mode"], "offline")
        self.assertFalse(payload["handeye_loaded"])
        self.assertEqual(len(payload["objects"]), 1)
        self.assertIsNone(payload["objects"][0]["robot_position"])
        serialized = json.dumps(payload)
        for field in ("grasp_poses", "grasp_planner", "pick_z", "robot_controller"):
            self.assertNotIn(field, serialized)
        self.assertEqual(len(detector.images), 1)
        self.assertIn("fake detector diagnostic", stderr.getvalue())
        camera.assert_not_called()

    def test_offline_handeye_and_pattern_model_outputs_2d_and_pattern(self):
        calibrator = FakeCalibrator()
        calibrator_module = FakeCalibratorModule(calibrator)
        classifier = FakePatternClassifier("pattern.pth")
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["offline", "--image", self.image_path, "--model", "missing.pt",
                "--handeye", "calibration.npy", "--pattern-model", "pattern.pth"]
        with mock.patch.object(main_system.CompetitionSystem, "load_detector",
                               return_value=FakeDetector(self.detections)), \
                mock.patch.object(main_system.CompetitionSystem,
                                  "load_pattern_classifier",
                                  return_value=classifier), \
                mock.patch.dict("sys.modules", {
                    "src.calibration": calibrator_module}), \
                mock.patch.object(main_system, "create_camera") as camera, \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main_system.main(argv)

        self.assertEqual(code, 0, stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        obj = payload["objects"][0]
        self.assertTrue(payload["handeye_loaded"])
        self.assertEqual(calibrator_module.calls, 1)
        self.assertEqual(calibrator.load_calls, [("calibration.npy", None)])
        self.assertEqual(obj["robot_position"], [45.0, 60.0])
        self.assertEqual(len(obj["robot_position"]), 2)
        self.assertEqual(obj["pattern"], {"class_name": "star", "confidence": 0.875})
        self.assertEqual(len(classifier.crops), 1)
        self.assertNotIn("grasp_poses", json.dumps(payload))
        camera.assert_not_called()

    def test_invalid_handeye_does_not_fabricate_robot_position(self):
        invalid_calibrator = mock.Mock()
        invalid_calibrator.transform_matrix = None
        invalid_calibrator.pixel_to_mm_scale = -0.5
        invalid_calibrator.load_calibration.side_effect = RuntimeError("损坏的标定")
        calibrator_module = FakeCalibratorModule(invalid_calibrator)
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["offline", "--image", self.image_path, "--model", "missing.pt",
                "--handeye", "broken.npy"]
        with mock.patch.object(main_system.CompetitionSystem, "load_detector",
                               return_value=FakeDetector(self.detections)), \
                mock.patch.dict("sys.modules", {
                    "src.calibration": calibrator_module}), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main_system.main(argv)
        self.assertEqual(code, 0)
        self.assertEqual(calibrator_module.calls, 1)
        invalid_calibrator.load_calibration.assert_called_once_with("broken.npy", cam=None)
        payload = json.loads(stdout.getvalue())
        self.assertFalse(payload["handeye_loaded"])
        self.assertIsNone(payload["objects"][0]["robot_position"])


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((240, 320, 3), 127, dtype=np.uint8)
        self.detector = FakeDetector([{
            "bbox": [20, 30, 220, 180],
            "center": (120.0, 105.0),
            "class_id": 0,
            "class_name": "blue_cube",
            "confidence": 0.9,
        }])
        self.system = main_system.CompetitionSystem(detector=self.detector)
        self.addCleanup(self.system.close)

    def test_mm_measurement_requires_calibration(self):
        self.system.cam_2d = FakeCamera(self.frame)
        with self.assertRaisesRegex(RuntimeError, "真实毫米"):
            self.system.measure_2d_sizes()

    def test_subpixel_measurement_returns_length_and_width_only(self):
        calibrator = FakeCalibrator(loaded=True)
        self.system.handeye_calibrator = calibrator
        self.system.cam_2d = FakeCamera(self.frame)
        corners = np.array([[30, 40], [190, 40], [190, 120], [30, 120]],
                           dtype=np.float32)
        with mock.patch("src.measure.length_measure.detect_square_corners",
                        return_value=corners) as detect_corners:
            result = self.system.measure_2d_sizes()

        detect_corners.assert_called_once()
        self.assertEqual(detect_corners.call_args.kwargs["min_area"],
                         int(200 * 150 * 0.15))
        self.assertEqual(result, [{
            "class": "blue_cube",
            "class_name": "blue_cube",
            "size_mm": [60.0, 60.0],
            "method": "subpixel_corners",
        }])
        self.assertEqual(len(result[0]["size_mm"]), 2)
        self.assertNotIn("height", result[0])

    def test_bbox_fallback_returns_length_and_width_only(self):
        self.system.handeye_calibrator = FakeCalibrator(loaded=True)
        self.system.cam_2d = FakeCamera(self.frame)
        with mock.patch("src.measure.length_measure.detect_square_corners",
                        return_value=None):
            result = self.system.measure_2d_sizes()
        self.assertEqual(result[0]["size_mm"], [100.0, 75.0])
        self.assertEqual(result[0]["method"], "bbox")
        self.assertEqual(len(result[0]["size_mm"]), 2)

    def test_measurement_rejects_empty_camera_frame(self):
        self.system.handeye_calibrator = FakeCalibrator(loaded=True)
        self.system.cam_2d = FakeCamera(None)
        with self.assertRaisesRegex(RuntimeError, "有效帧"):
            self.system.measure_2d_sizes()


class RealtimeTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((240, 320, 3), 127, dtype=np.uint8)
        self.camera = FakeCamera(self.frame)
        self.detector = FakeDetector([{
            "bbox": [20, 30, 120, 130],
            "class_id": 0,
            "class_name": "blue_cube",
            "confidence": 0.91,
        }])

    def system(self, calibrator=None):
        return main_system.CompetitionSystem(detector=self.detector,
                                             calibrator=calibrator)

    def test_detect_prints_json_per_frame_and_ctrl_c_exits_cleanly(self):
        system = self.system()
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(main_system, "CompetitionSystem",
                               return_value=system), \
                mock.patch.object(main_system, "create_camera",
                                  return_value=self.camera), \
                mock.patch.object(main_system, "print_json",
                                  side_effect=[None, KeyboardInterrupt]) as output, \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main_system.main(["detect", "--connect-camera"])

        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(output.call_count, 2)
        for call in output.call_args_list:
            self.assertEqual(call.args[0]["mode"], "detect")
            self.assertNotIn("grasp_poses", json.dumps(call.args[0]))
        self.assertEqual(self.camera.connect_calls, 1)
        self.assertEqual(self.camera.disconnect_calls, 1)

    def test_measure_prints_per_frame_length_width_and_calibration(self):
        calibrator = FakeCalibrator(scale=0.5, loaded=True)
        system = self.system(calibrator)
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(main_system, "CompetitionSystem",
                               return_value=system), \
                mock.patch.object(main_system, "create_camera",
                                  return_value=self.camera), \
                mock.patch("src.measure.length_measure.detect_square_corners",
                           return_value=None), \
                mock.patch.object(main_system, "print_json",
                                  side_effect=[None, KeyboardInterrupt]) as output, \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main_system.main([
                "measure", "--connect-camera", "--handeye", "unused.npy"])

        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(output.call_count, 2)
        for call in output.call_args_list:
            payload = call.args[0]
            self.assertEqual(payload["mode"], "measure")
            self.assertTrue(payload["handeye_loaded"])
            self.assertEqual(len(payload["measurements"][0]["size_mm"]), 2)
            self.assertNotIn("height", payload["measurements"][0])
        self.assertEqual(self.camera.disconnect_calls, 1)

    def test_realtime_frame_failure_returns_nonzero_and_disconnects(self):
        self.camera.frame = None
        system = self.system()
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(main_system, "CompetitionSystem",
                               return_value=system), \
                mock.patch.object(main_system, "create_camera",
                                  return_value=self.camera), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main_system.main(["detect", "--connect-camera"])
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("有效帧", stderr.getvalue())
        self.assertEqual(self.camera.disconnect_calls, 1)


if __name__ == "__main__":
    unittest.main()
