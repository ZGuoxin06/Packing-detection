# -*- coding: utf-8 -*-
"""主题、合并页、AI 启动配置、训练模型与入口参数回归。"""

import json
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from main_ui import _split_ui_args
from src.data.xjson_to_voc import convert_directory
from src.cameras.camera_hub import CameraHub
from src.ui import theme
from src.ui.camera_tabs import CameraWorkspace
from src.ui.workflow_tabs import TRAIN_MODEL_GROUPS, TrainTab
from src.ui.xanylabel_tab import XAnyLabelTab
from src.ui.xanylabeling import prepare_launch


class FakeCamera:
    def __init__(self):
        self.camera_id = "cam_a"
        self.connected = False
        self.width = 640
        self.height = 360
        self.calib_profile = "test"

    def get_frame(self):
        return None


class FakeRealSense:
    def __init__(self):
        self.camera_id = "cam_b"
        self.pipeline = None
        self.rgb_res = (640, 360)

    def get_frames(self):
        return None, None


class MemorySettings:
    def __init__(self):
        self.values = {}

    def value(self, key, default=None, **_kwargs):
        return self.values.get(key, default)

    def setValue(self, key, value):
        self.values[key] = value


class EntryAndThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_ai_flag_is_removed_before_child_dispatch(self):
        cleaned, start_ai = _split_ui_args(
            ["--ai-labeling", "-m", "src.data.train", "--model", "yolo26n.pt"])
        self.assertTrue(start_ai)
        self.assertEqual(cleaned, ["-m", "src.data.train", "--model", "yolo26n.pt"])

        cleaned, start_ai = _split_ui_args(
            ["-m", "src.data.train", "--model", "yolo11n.pt"])
        self.assertFalse(start_ai)
        self.assertEqual(cleaned, ["-m", "src.data.train", "--model", "yolo11n.pt"])

    def test_theme_contains_blue_white_tokens_and_readable_font(self):
        theme.apply(self.app)
        qss = theme.build_stylesheet()
        for color in ("#eef4fc", "#2563eb", "#ffffff", "#dfe8f5"):
            self.assertIn(color, qss)
        self.assertGreaterEqual(self.app.font().pointSizeF(), 10.0)


class CameraWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_workspace_stacks_bottom_collection_bar_under_grid(self):
        temp = tempfile.TemporaryDirectory(prefix="geyolo-workspace-")
        self.addCleanup(temp.cleanup)
        cam = FakeCamera()
        d435 = FakeRealSense()
        hub = CameraHub({"cam_a": cam, "cam_b": d435}, project_root=temp.name)
        with patch("src.ui.camera_grid.QSettings",
                   return_value=MemorySettings()):
            workspace = CameraWorkspace(hub)
        try:
            self.assertFalse(hasattr(workspace, "splitter"))
            self.assertIs(workspace.camera_tab.parent(), workspace)
            self.assertIs(workspace.collect_tab.parent(), workspace)
            self.assertEqual(workspace.collect_tab.camera_id, "cam_a")
            self.assertLess(workspace.collect_tab.sizeHint().height(), 100)
            self.assertFalse(hasattr(workspace.collect_tab, "preview"))
            workspace.set_active(True)
            self.assertTrue(workspace.camera_tab.timer.isActive())
            workspace.set_active(False)
            self.assertFalse(workspace.camera_tab.timer.isActive())
        finally:
            workspace.stop()
            hub.shutdown()
            workspace.close()


class TrainModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_yolo11_and_yolo26_full_sizes_are_available(self):
        expected = {
            f"yolo{family}{size}.pt"
            for family in ("11", "26")
            for size in ("n", "s", "m", "l", "x")
        }
        for family in ("YOLO11", "YOLO26"):
            sizes = {f"yolo{'11' if family == 'YOLO11' else '26'}{size}.pt"
                     for size in ("n", "s", "m", "l", "x")}
            self.assertTrue(sizes.issubset(set(TRAIN_MODEL_GROUPS[family])))
        tab = TrainTab(FakeCamera())
        try:
            items = {tab.model_combo.itemText(i)
                     for i in range(tab.model_combo.count())}
            self.assertTrue(expected.issubset(items))
            self.assertEqual(tab.model_combo.currentText(), "yolo26n.pt")
            tab.model_combo.setCurrentText("yolo11x.pt")
            with patch("src.ui.workflow_tabs.ProcessLogger") as logger_cls:
                logger = logger_cls.return_value
                logger.is_running = False
                tab._start_train()
                args = logger.start.call_args.args[0]
                model_arg = args[args.index("--model") + 1]
                # 本地已有 yolo11x.pt 时解析为绝对路径，避免子进程 cwd 漂移
                self.assertEqual(os.path.basename(model_arg), "yolo11x.pt")
                self.assertTrue(os.path.isfile(model_arg))
                data_yaml = args[3]
                self.assertTrue(os.path.isabs(data_yaml))
                self.assertTrue(data_yaml.endswith(
                    os.path.join("dataset", "dataset.yaml")))
        finally:
            tab.close()

    def test_open_weights_folder_creates_and_opens_directory(self):
        with tempfile.TemporaryDirectory(prefix="getyolo-weights-test-") as tmp:
            with patch("src.ui.workflow_tabs._root", return_value=tmp), \
                    patch("src.ui.workflow_tabs.QDesktopServices.openUrl") as open_url:
                tab = TrainTab(FakeCamera())
                try:
                    tab.btn_open_weights.click()
                    expected = Path(tmp) / "weights"
                    self.assertTrue(expected.is_dir())
                    open_url.assert_called_once()
                    self.assertEqual(
                        Path(open_url.call_args.args[0].toLocalFile()), expected)
                finally:
                    tab.close()

    def test_imported_pretrained_weight_is_used_for_training(self):
        with tempfile.TemporaryDirectory(prefix="getyolo-pretrained-") as tmp:
            weight = Path(tmp) / "vehicle_coco.pt"
            weight.write_bytes(b"pt")
            tab = TrainTab(FakeCamera())
            try:
                with patch("src.ui.workflow_tabs.QFileDialog.getOpenFileName",
                           return_value=(str(weight), "")):
                    tab.btn_pretrained.click()
                self.assertEqual(tab.model_combo.currentData(), str(weight))
                self.assertIn("vehicle_coco.pt", tab.model_combo.currentText())
                with patch("src.ui.workflow_tabs.ProcessLogger") as logger_cls:
                    logger = logger_cls.return_value
                    logger.is_running = False
                    tab._start_train()
                    args = logger.start.call_args.args[0]
                    self.assertEqual(args[args.index("--model") + 1], str(weight))
            finally:
                tab.close()

    def test_image_validation_renders_selected_picture(self):
        class FakeDetector:
            def __init__(self, model_path):
                self.model_path = model_path

            def detect(self, image):
                return [{
                    "bbox": [1, 2, 10, 12],
                    "center": (5.5, 7.0),
                    "class_id": 0,
                    "class_name": "alpha",
                    "confidence": 0.9,
                }]

            def draw_detections(self, image, detections,
                                font_scale=0.6, thickness=2):
                return image.copy()

        with tempfile.TemporaryDirectory(prefix="getyolo-image-demo-") as tmp:
            image_path = Path(tmp) / "sample.png"
            self.assertTrue(cv2.imwrite(
                str(image_path),
                np.full((32, 48, 3), 90, dtype=np.uint8)))
            tab = TrainTab(FakeCamera())
            try:
                with patch("src.ui.workflow_tabs.QFileDialog.getOpenFileName",
                           return_value=(str(image_path), "")), \
                        patch("src.ui.workflow_tabs.YOLODetector", FakeDetector):
                    tab._start_image_demo()
                self.assertIn("sample.png", tab.image_status.text())
                self.assertIn("1 个目标", tab.image_status.text())
                log = tab.log.toPlainText()
                self.assertIn("[图片验证] sample.png: 1 个目标", log)
                self.assertIn("alpha×1", log)
                self.assertFalse(tab.demo_view._source.isNull())
            finally:
                tab.close()


class XAnyLaunchConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="getyolo-ai-test-")
        self.root = Path(self.temp.name)
        (self.root / "dataset").mkdir()
        (self.root / "dataset" / "dataset.yaml").write_text(
            yaml.safe_dump({"names": {0: "alpha", 1: "beta"}}),
            encoding="utf-8",
        )
        self.exe = self.root / "anylabeling.exe"
        self.exe.write_bytes(b"exe")
        self.model = self.root / "weights" / "run1" / "best.onnx"
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"onnx")

    def tearDown(self):
        self.temp.cleanup()

    def test_manual_mode_has_no_custom_model(self):
        config = prepare_launch(str(self.exe), None, root=str(self.root),
                               work_dir=str(self.root / "xanylabeling"))
        self.assertEqual(config.display_name, "纯手工标注（无预标注模型）")
        self.assertEqual(config.model_config_path, "")
        app_config = yaml.safe_load(Path(config.app_config_path).read_text(
            encoding="utf-8"))
        self.assertEqual(app_config["custom_models"], [])
        self.assertEqual(Path(config.labels_path).read_text(
            encoding="utf-8").splitlines(), ["alpha", "beta"])
        self.assertIn("--config", config.args)

    def test_onnx_mode_registers_newest_model(self):
        config = prepare_launch(str(self.exe), str(self.model),
                               root=str(self.root),
                               work_dir=str(self.root / "xanylabeling"))
        self.assertIn("GeYolo run1", config.display_name)
        model = yaml.safe_load(Path(config.model_config_path).read_text(
            encoding="utf-8"))
        self.assertEqual(model["model_path"], str(self.model))
        self.assertEqual(model["classes"], ["alpha", "beta"])

    def test_prepare_launch_merges_user_settings(self):
        work = self.root / "xanylabeling"
        home = work / "home"
        home.mkdir(parents=True)
        (home / ".anylabelingrc").write_text(
            yaml.safe_dump({
                "language": "zh_CN",
                "theme": "dark",
                "custom_models": [{"name": "stale"}],
            }), encoding="utf-8")
        config = prepare_launch(str(self.exe), None, root=str(self.root),
                                work_dir=str(work))
        app = yaml.safe_load(Path(config.app_config_path).read_text(
            encoding="utf-8"))
        self.assertEqual(app["language"], "zh_CN")
        self.assertEqual(app["theme"], "dark")
        self.assertEqual(app["custom_models"], [])


class XAnyLabelTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_starts_without_onnx_model(self):
        temp = tempfile.TemporaryDirectory(prefix="getyolo-ai-ui-")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "dataset").mkdir()
        (root / "dataset" / "dataset.yaml").write_text(
            yaml.safe_dump({"names": {0: "alpha"}}), encoding="utf-8")
        exe = root / "anylabeling.exe"
        exe.write_bytes(b"exe")
        config = prepare_launch(str(exe), None, root=str(root),
                               work_dir=str(root / "xanylabeling"))
        proc = MagicMock()
        proc.poll.return_value = None
        settings = MagicMock()
        settings.value.return_value = ""
        with patch("src.ui.xanylabel_tab.QSettings", return_value=settings), \
                patch("src.ui.xanylabel_tab.list_onnx_models", return_value=[]), \
                patch("src.ui.xanylabel_tab.prepare_launch",
                      return_value=config) as prepare, \
                patch("src.ui.xanylabel_tab.launch_gui",
                      return_value=proc) as launch, \
                patch("src.ui.xanylabel_tab.QMessageBox.warning") as warning, \
                patch("src.ui.xanylabel_tab.QMessageBox.critical") as critical:
            tab = XAnyLabelTab()
            try:
                tab.exe_edit.setText(str(exe))
                tab.start_xanylabeling()
                prepare.assert_called_once()
                self.assertIsNone(prepare.call_args.args[1])
                warning.assert_not_called()
                critical.assert_not_called()
                launch.assert_called_once()
            finally:
                tab.shutdown()
                tab.close()


class JsonToVocTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="getyolo-json-test-")
        self.root = Path(self.temp.name)
        dataset = self.root / "dataset"
        (dataset / "images").mkdir(parents=True)
        (dataset / "labels_xanylabel").mkdir()
        (dataset / "dataset.yaml").write_text(
            yaml.safe_dump({"names": {0: "alpha", 1: "beta"}}), encoding="utf-8")
        (dataset / "images" / "sample.jpg").write_bytes(b"image")

    def tearDown(self):
        self.temp.cleanup()

    def write_json(self, shapes):
        data = {
            "imagePath": "../../outside.jpg",
            "imageWidth": 100,
            "imageHeight": 80,
            "shapes": shapes,
        }
        (self.root / "dataset" / "labels_xanylabel" / "sample.json").write_text(
            json.dumps(data), encoding="utf-8")

    def test_rectangle_polygon_clamping_and_existing_xml(self):
        self.write_json([
            {"label": "alpha", "shape_type": "rectangle",
             "points": [[-5, -2], [120, 90]]},
            {"label": "beta", "shape_type": "polygon",
             "points": [[10, 10], [20, 10], [20, 20]]},
            {"label": "alpha", "shape_type": "point", "points": [[1, 1]]},
        ])
        result = convert_directory(root=str(self.root))
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.converted, 1)
        self.assertEqual(result.ignored_shapes, 1)
        self.assertEqual(result.clamped_shapes, 1)
        xml = self.root / "dataset" / "labels" / "sample.xml"
        root = ET.parse(xml).getroot()
        self.assertEqual([obj.findtext("name") for obj in root.findall("object")],
                         ["alpha", "beta"])
        self.assertEqual(root.findall("object")[0].findtext("bndbox/xmax"), "100")
        xml.write_text("keep", encoding="utf-8")
        result = convert_directory(root=str(self.root))
        self.assertEqual(result.skipped_existing, 1)
        self.assertEqual(xml.read_text(encoding="utf-8"), "keep")

    def test_unknown_class_aborts_before_writing(self):
        self.write_json([
            {"label": "missing", "shape_type": "rectangle",
             "points": [[1, 1], [10, 10]]},
        ])
        result = convert_directory(root=str(self.root))
        self.assertFalse(result.ok)
        self.assertFalse((self.root / "dataset" / "labels" / "sample.xml").exists())


if __name__ == "__main__":
    unittest.main()
