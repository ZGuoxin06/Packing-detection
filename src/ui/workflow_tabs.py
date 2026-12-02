# -*- coding: utf-8 -*-
"""流程类 Tab：手眼标定入口与 YOLO 训练。"""

import os
import sys
from pathlib import Path

import cv2
from PyQt5.QtCore import QSettings, Qt, QTimer, QUrl
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import (QComboBox, QGroupBox,
                             QHBoxLayout, QLabel,
                             QMessageBox, QPushButton, QSizePolicy,
                             QSpinBox, QTextEdit, QVBoxLayout, QWidget)
from PyQt5.QtWebEngineWidgets import QWebEngineSettings, QWebEngineView

from config import PROJECT_ROOT
from src.calibration.web_workbench import LocalCalibrationServer, WorkbenchCore
from src.cameras.camera_hub import CameraHub
from src.ui.camera_grid import AspectRatioPreview
from src.ui.process_runner import launch_console, ProcessLogger, project_root_from_env
from src.vision import YOLODetector


def _root():
    return project_root_from_env() or PROJECT_ROOT


def _list_best_pt():
    root = os.path.join(_root(), "weights")
    out = []
    if os.path.isdir(root):
        for d in os.listdir(root):
            p = os.path.join(root, d, "best.pt")
            if os.path.isfile(p):
                out.append((os.path.getmtime(p), os.path.relpath(p, _root())))
    out.sort(key=lambda t: -t[0])
    return [p for _, p in out]


def _make_log():
    log = QTextEdit()
    log.setReadOnly(True)
    log.setMinimumHeight(96)
    return log


TRAIN_MODEL_GROUPS = {
    "YOLO26": ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt",
               "yolo26l.pt", "yolo26x.pt"),
    "YOLO11": ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt",
               "yolo11l.pt", "yolo11x.pt"),
    "YOLOv8": ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"),
}


class CalibrationTab(QWidget):
    def __init__(self, cam=None, d435=None, parent=None, camera_hub=None,
                 project_root=None):
        super().__init__(parent)
        self.cam = cam
        self.d435 = d435
        self.project_root = Path(project_root or PROJECT_ROOT).resolve()
        shared = {}
        if cam is not None:
            shared[str(getattr(cam, "camera_id", "cam_a"))] = cam
        if d435 is not None:
            shared[str(getattr(d435, "camera_id", "cam_b"))] = d435
        self.camera_hub = camera_hub or CameraHub(
            shared_cameras=shared, project_root=self.project_root)
        self._server = None
        self.core = None
        self.server_url = ""
        self._setup_ui()
        self._start_workbench()

    def _setup_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.view = QWebEngineView(self)
        settings = self.view.page().settings()
        settings.setAttribute(QWebEngineSettings.LocalContentCanAccessFileUrls, False)
        settings.setAttribute(QWebEngineSettings.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.JavascriptCanOpenWindows, False)
        settings.setAttribute(QWebEngineSettings.PluginsEnabled, False)
        self.view.loadFinished.connect(self._on_load_finished)
        outer.addWidget(self.view, 1)

        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("padding: 8px; color: #b42318;")
        self.status_label.hide()
        outer.addWidget(self.status_label)

    def _start_workbench(self):
        if self._server is not None:
            return
        assets = Path(__file__).resolve().parents[1] / "calibration" / "web_assets"
        server = None
        try:
            self.core = WorkbenchCore(self.camera_hub, self.project_root)
            server = LocalCalibrationServer(self.core, assets)
            self._server = server
            self.server_url = server.start()
            self.view.setUrl(QUrl(self.server_url))
        except Exception as exc:
            if server is not None:
                server.stop()
            self._server = None
            self.core = None
            self.server_url = ""
            self.status_label.setText(f"标定工作台启动失败：{exc}")
            self.status_label.show()

    def _on_load_finished(self, ok):
        if ok:
            self.status_label.hide()
        else:
            self.status_label.setText(
                "标定页面加载失败，请确认 PyQtWebEngine 已安装后重启程序。")
            self.status_label.show()

    def set_active(self, active):
        self._active = bool(active)

    def shutdown(self):
        server, self._server = self._server, None
        if server is not None:
            server.stop()
        self.view.stop()
        if not self.view.url().toString().startswith("about:"):
            self.view.setUrl(QUrl("about:blank"))
        self.server_url = ""

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)


class TrainTab(QWidget):
    def __init__(self, cam=None, parent=None, camera_hub=None):
        super().__init__(parent)
        self.cam = cam
        self.camera_hub = camera_hub
        self._demo_busy = False
        self._demo_cam = None
        self._demo_hub = None
        self._demo_camera_id = ""
        self._setup_ui()
        self._refresh_camera_choices()
        self._proc_train = None
        self._proc_build = None
        self._demo_detector = None
        self._demo_timer = QTimer(self)
        self._demo_timer.setInterval(80)
        self._demo_timer.timeout.connect(self._demo_tick)

    def set_active(self, active):
        if active:
            self._refresh_camera_choices()
            if self._demo_detector is not None:
                connected = bool(
                    self._demo_cam is not None
                    and getattr(self._demo_cam, "connected", False)
                )
                if self._demo_hub is not None and self._demo_camera_id:
                    connected = self._demo_hub.is_connected(
                        self._demo_camera_id)
                if connected:
                    self._demo_timer.start()
        else:
            self._demo_timer.stop()

    def _refresh_camera_choices(self):
        if self.camera_hub is None:
            self.demo_camera_label.hide()
            self.demo_camera.hide()
            return
        self.demo_camera_label.show()
        self.demo_camera.show()
        cameras = self.camera_hub.list_2d_cameras()
        current = self.demo_camera.currentData()
        if not current:
            current = str(QSettings("GeYolo", "CameraPage").value("active", ""))
        self.demo_camera.blockSignals(True)
        self.demo_camera.clear()
        for item in cameras:
            self.demo_camera.addItem(
                f"{item.get('label') or item['id']} ({item['id']})",
                item["id"],
            )
        if not cameras:
            self.demo_camera.addItem("无可用 2D 相机", "")
        else:
            index = self.demo_camera.findData(current)
            if index < 0:
                hik_index = next(
                    (i for i, item in enumerate(cameras)
                     if item.get("driver") == "hikvision"), 0)
                index = hik_index
            self.demo_camera.setCurrentIndex(index)
        self.demo_camera.blockSignals(False)

    def _setup_ui(self):
        root = QVBoxLayout(self)

        box = QGroupBox("YOLO 训练")
        lay = QVBoxLayout(box)
        lay.setSpacing(4)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("模型:"))
        self.model_combo = QComboBox()
        for index, models in enumerate(TRAIN_MODEL_GROUPS.values()):
            if index:
                self.model_combo.insertSeparator(self.model_combo.count())
            self.model_combo.addItems(models)
        self.model_combo.setCurrentText("yolo26n.pt")
        self.model_combo.setToolTip(
            "YOLO26 / YOLO11 / YOLOv8；l/x 在 6GB 显存上请降低 batch 或 imgsz。")
        r1.addWidget(self.model_combo)
        r1.addWidget(QLabel("轮数:"))
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 2000)
        self.epochs_spin.setValue(100)
        r1.addWidget(self.epochs_spin)
        r1.addWidget(QLabel("批量:"))
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(16)
        r1.addWidget(self.batch_spin)
        r1.addWidget(QLabel("imgsz:"))
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(32, 2560)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(640)
        r1.addWidget(self.imgsz_spin)
        r1.addStretch(1)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        self.btn_train = QPushButton("启动训练")
        self.btn_train.clicked.connect(self._start_train)
        self.btn_stop = QPushButton("停止训练")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_train)
        self.btn_build = QPushButton("整理数据集")
        self.btn_build.clicked.connect(self._run_build)
        r2.addWidget(self.btn_train)
        r2.addWidget(self.btn_stop)
        r2.addWidget(self.btn_build)
        r2.addStretch(1)
        lay.addLayout(r2)

        r3 = QHBoxLayout()
        r3.addWidget(QLabel("权重:"))
        self.demo_model = QComboBox()
        self.demo_model.addItems(_list_best_pt() or ["yolo26n.pt"])
        r3.addWidget(self.demo_model, 1)
        self.demo_camera_label = QLabel("相机:")
        self.demo_camera = QComboBox()
        self.demo_camera.setMinimumWidth(150)
        r3.addWidget(self.demo_camera_label)
        r3.addWidget(self.demo_camera)
        self.btn_demo = QPushButton("启动验证")
        self.btn_demo.clicked.connect(self._start_demo)
        self.btn_demo_stop = QPushButton("停止")
        self.btn_demo_stop.setEnabled(False)
        self.btn_demo_stop.clicked.connect(self._stop_demo)
        r3.addWidget(self.btn_demo)
        r3.addWidget(self.btn_demo_stop)
        lay.addLayout(r3)

        self.demo_view = AspectRatioPreview("实时验证画面")
        lay.addWidget(self.demo_view, 1)

        hint = QLabel("验证复用所选已连接相机，不自动连接或断开。")
        hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(hint)

        self.log = _make_log()
        self.log.setMinimumHeight(120)
        lay.addWidget(self.log)

        root.addWidget(box)

    def _start_train(self):
        if self._proc_train and self._proc_train.is_running:
            self._append_log("训练已在运行中\n")
            return
        self.log.clear()
        self._append_log("启动训练...\n")
        args = [sys.executable, "-m", "src.data.train",
                "dataset/dataset.yaml",
                "--model", self.model_combo.currentText(),
                "--epochs", str(self.epochs_spin.value()),
                "--batch", str(self.batch_spin.value()),
                "--imgsz", str(self.imgsz_spin.value())]
        self._proc_train = ProcessLogger(self)
        self._proc_train.output.connect(self._append_log)
        self._proc_train.finished.connect(self._on_train_finished)
        self._proc_train.start(args, cwd=_root())
        self.btn_train.setEnabled(False)
        self.btn_stop.setEnabled(True)

    def _stop_train(self):
        if self._proc_train:
            self._proc_train.stop()
            self._append_log("已请求停止训练\n")

    def _on_train_finished(self, code):
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._append_log(f"\n[训练结束] 退出码 {code}\n")

    def _run_build(self):
        if self._proc_build and self._proc_build.is_running:
            self._append_log("整理数据集已在运行中\n")
            return
        self._append_log("开始整理数据集(XML→YOLO+划分)...\n")
        self._proc_build = ProcessLogger(self)
        self._proc_build.output.connect(self._append_log)
        self._proc_build.finished.connect(self._on_build_finished)
        self._proc_build.start([sys.executable, "-m", "src.data.build_dataset"],
                               cwd=_root())

    def _on_build_finished(self, code):
        self._append_log(f"\n[完成] 退出码 {code}\n")

    def _start_demo(self):
        if getattr(self, '_demo_busy', False) or not self.btn_demo.isEnabled():
            return
        camera_id = str(self.demo_camera.currentData() or "")
        camera_label = self.demo_camera.currentText() or "所选相机"
        cam = self.cam
        use_hub = bool(self.camera_hub is not None and camera_id)
        if use_hub:
            if not self.camera_hub.is_connected(camera_id):
                QMessageBox.warning(
                    self, "提示",
                    f"请先在相机与采集页连接 {camera_label}，再启动验证。")
                return
        elif cam is None or not getattr(cam, "connected", False):
            QMessageBox.warning(
                self, "提示", "请先在相机页显式连接相机，再启动验证。")
            return
        self._demo_busy = True
        self.btn_demo.setEnabled(False)
        try:
            if use_hub:
                self._demo_hub = self.camera_hub
                self._demo_camera_id = camera_id
                self._demo_cam = None
            else:
                self._demo_hub = None
                self._demo_camera_id = ""
                self._demo_cam = cam
            self._append_log(
                f"[验证] 复用已连接相机 {camera_label}，不改变其连接状态\n")
            self._demo_detector = YOLODetector(
                model_path=self.demo_model.currentText().strip())
            self._demo_timer.start()
            self.btn_demo_stop.setEnabled(True)
            self._append_log("[验证] 验证已启动\n")
        except Exception as e:
            self._append_log(f"[验证] 启动失败: {e}\n")
            self._stop_demo()
        finally:
            self._demo_busy = False

    def _demo_tick(self):
        if self._demo_hub is not None and self._demo_camera_id:
            if not self._demo_hub.is_connected(self._demo_camera_id):
                return
            frame = self._demo_hub.get_frame(self._demo_camera_id)
        else:
            cam = self._demo_cam
            if cam is None or not cam.connected:
                return
            frame = cam.get_frame()
        if frame is None or self._demo_detector is None:
            return
        try:
            dets = self._demo_detector.detect(frame)
            vis = self._demo_detector.draw_detections(frame, dets,
                                                      font_scale=2.0, thickness=3)
            for det in dets:
                u, v = det['center']
                label = f"{det['class_name']} ({det['confidence']:.2f})"
                cv2.putText(vis, label,
                            (int(u), max(int(v) - 20, 40)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
            self.demo_view.set_image(vis)
        except Exception as e:
            self._append_log(f"[验证] 画面刷新异常: {e}\n")
            self._demo_timer.stop()

    def _stop_demo(self):
        self._demo_timer.stop()
        self._demo_cam = None
        self._demo_hub = None
        self._demo_camera_id = ""
        self._demo_detector = None
        self.demo_view.clear_image()
        self.demo_view.setText("实时验证画面")
        self.btn_demo.setEnabled(True)
        self.btn_demo_stop.setEnabled(False)

    def _append_log(self, text):
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.moveCursor(QTextCursor.End)
