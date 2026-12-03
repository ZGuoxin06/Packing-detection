# -*- coding: utf-8 -*-
"""流程类 Tab：手眼标定入口与 YOLO 训练。"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QSettings, QSize, Qt, QTimer, QUrl
from PyQt5.QtGui import QDesktopServices, QIcon, QTextCursor
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog,
                             QGroupBox, QHBoxLayout, QLabel, QListWidget,
                             QListWidgetItem, QMessageBox, QPushButton,
                             QSizePolicy, QSpinBox, QTextEdit, QVBoxLayout,
                             QWidget)
from PyQt5.QtWebEngineWidgets import QWebEngineSettings, QWebEngineView

from config import DATA_ROOT, PROJECT_ROOT
from src.calibration.web_workbench import LocalCalibrationServer, WorkbenchCore
from src.cameras.camera_hub import CameraHub
from src.ui.camera_grid import AspectRatioPreview
from src.ui.process_runner import launch_console, ProcessLogger, project_root_from_env
from src.vision import YOLODetector


def _root():
    return project_root_from_env() or DATA_ROOT


def _resolve_weight_path(name):
    """权重名 → 绝对路径：先查项目数据根，再查代码根，都没有就原样交给 ultralytics。"""
    text = str(name or "").strip()
    if not text or os.path.isabs(text):
        return text
    for base in (_root(), PROJECT_ROOT):
        candidate = os.path.join(base, text)
        if os.path.isfile(candidate):
            return candidate
    return text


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


def _list_demo_models():
    """验证下拉：项目内训练产物优先，其次仓库根可用的基础权重。"""
    models = list(_list_best_pt())
    try:
        bases = [name for name in os.listdir(PROJECT_ROOT)
                 if name.lower().endswith(".pt")
                 and os.path.isfile(os.path.join(PROJECT_ROOT, name))]
    except OSError:
        bases = []
    bases.sort(key=lambda name: (0 if name == "yolo26n.pt" else 1,
                                 name.lower()))
    for name in bases:
        if name not in models:
            models.append(name)
    return models or ["yolo26n.pt"]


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
DEFAULT_MODEL_TOOLTIP = (
    "YOLO26 / YOLO11 / YOLOv8 COCO 预训练模型；"
    "l/x 在 6GB 显存上请降低 batch 或 imgsz。"
    "也可用右侧按钮导入本地 .pt。")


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
        self.model_combo.setToolTip(DEFAULT_MODEL_TOOLTIP)
        self.model_combo.currentIndexChanged.connect(self._update_model_tooltip)
        r1.addWidget(self.model_combo)
        self.btn_pretrained = QPushButton("导入预训练权重")
        self.btn_pretrained.setToolTip(
            "选择本地 .pt 作为训练起点，例如 COCO 权重、车辆专用权重或上次训练的 best.pt")
        self.btn_pretrained.clicked.connect(self._import_pretrained_weight)
        r1.addWidget(self.btn_pretrained)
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
        self.btn_open_weights = QPushButton("打开权重目录")
        self.btn_open_weights.setToolTip("打开 weights 目录，查看各次训练的 best.pt / best.onnx")
        self.btn_open_weights.clicked.connect(self._open_weights_dir)
        r2.addWidget(self.btn_train)
        r2.addWidget(self.btn_stop)
        r2.addWidget(self.btn_build)
        r2.addWidget(self.btn_open_weights)
        r2.addStretch(1)
        lay.addLayout(r2)

        r3 = QHBoxLayout()
        r3.addWidget(QLabel("权重:"))
        self.demo_model = QComboBox()
        self.demo_model.addItems(_list_demo_models())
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

        r4 = QHBoxLayout()
        self.btn_image_demo = QPushButton("导入图片验证")
        self.btn_image_demo.setToolTip("选择一张图片，用当前权重离线检测并在预览区显示标注结果")
        self.btn_image_demo.clicked.connect(self._start_image_demo)
        self.btn_folder_demo = QPushButton("导入文件夹")
        self.btn_folder_demo.setToolTip("选择一个文件夹，左侧列出缩略图，点击逐张验证")
        self.btn_folder_demo.clicked.connect(self._import_image_folder)
        self.fill_check = QCheckBox("铺满画面")
        self.fill_check.setToolTip("等比放大并居中裁切，填满预览区、消除两侧黑边")
        self.fill_check.toggled.connect(self._set_preview_fill)
        self.image_status = QLabel("未选择验证图片")
        self.image_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        r4.addWidget(self.btn_image_demo)
        r4.addWidget(self.btn_folder_demo)
        r4.addWidget(self.fill_check)
        r4.addWidget(self.image_status, 1)
        lay.addLayout(r4)

        preview_row = QHBoxLayout()
        self.thumb_list = QListWidget()
        self.thumb_list.setIconSize(QSize(96, 72))
        self.thumb_list.setFixedWidth(170)
        self.thumb_list.setUniformItemSizes(True)
        self.thumb_list.setVisible(False)
        self.thumb_list.itemClicked.connect(self._on_thumb_clicked)
        self.thumb_list.itemActivated.connect(self._on_thumb_clicked)
        preview_row.addWidget(self.thumb_list)
        self.demo_view = AspectRatioPreview("实时验证画面")
        self.demo_view.setStyleSheet("background:#eef1f4;color:#777;")
        preview_row.addWidget(self.demo_view, 1)
        lay.addLayout(preview_row, 1)

        hint = QLabel("实时验证复用所选已连接相机；图片验证离线运行，不访问相机。")
        hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(hint)

        self.log = _make_log()
        self.log.setMinimumHeight(120)
        lay.addWidget(self.log)

        root.addWidget(box)

    def _update_model_tooltip(self, _index=None):
        data = self.model_combo.currentData()
        self.model_combo.setToolTip(
            f"当前预训练权重：{data}" if data else DEFAULT_MODEL_TOOLTIP)

    def _import_pretrained_weight(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择预训练权重", _root(),
            "PyTorch 权重 (*.pt);;所有文件 (*)")
        if path:
            self._apply_pretrained_weight(path)

    def _apply_pretrained_weight(self, path):
        resolved = os.path.abspath(path)
        if not os.path.isfile(resolved):
            QMessageBox.warning(self, "提示", f"预训练权重不存在：{resolved}")
            return
        root = os.path.abspath(_root())
        try:
            payload = os.path.relpath(resolved, root)
        except ValueError:
            payload = resolved
        if payload.startswith(".."):
            payload = resolved
        for index in range(self.model_combo.count()):
            if self.model_combo.itemData(index) == payload:
                self.model_combo.setCurrentIndex(index)
                return
        self.model_combo.addItem(
            f"自定义：{os.path.basename(resolved)}", payload)
        self.model_combo.setCurrentIndex(self.model_combo.count() - 1)

    def _start_train(self):
        if self._proc_train and self._proc_train.is_running:
            self._append_log("训练已在运行中\n")
            return
        model_name = str(
            self.model_combo.currentData() or self.model_combo.currentText())
        custom = self.model_combo.currentData()
        if custom:
            candidate = str(custom)
            if not os.path.isabs(candidate):
                candidate = os.path.join(_root(), candidate)
            if not os.path.isfile(candidate):
                QMessageBox.warning(
                    self, "提示", f"预训练权重不存在：{candidate}")
                return
        self.log.clear()
        self._append_log("启动训练...\n")
        args = [sys.executable, "-m", "src.data.train",
                os.path.join(_root(), "dataset", "dataset.yaml"),
                "--model", _resolve_weight_path(model_name),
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
        current = self.demo_model.currentText()
        self.demo_model.blockSignals(True)
        self.demo_model.clear()
        self.demo_model.addItems(_list_demo_models())
        index = self.demo_model.findText(current)
        if index >= 0:
            self.demo_model.setCurrentIndex(index)
        self.demo_model.blockSignals(False)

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

    def _open_weights_dir(self):
        path = os.path.join(_root(), "weights")
        os.makedirs(path, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    @staticmethod
    def _annotate(detector, image, detections):
        vis = detector.draw_detections(image, detections,
                                       font_scale=2.0, thickness=3)
        for det in detections:
            u, v = det['center']
            label = f"{det['class_name']} ({det['confidence']:.2f})"
            cv2.putText(vis, label,
                        (int(u), max(int(v) - 20, 40)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        return vis

    def _start_image_demo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择验证图片", os.path.join(_root(), "dataset", "images"),
            "图片 (*.png *.jpg *.jpeg *.bmp *.webp);;所有文件 (*)")
        if path:
            self._validate_image_path(path)

    def _import_image_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "选择验证图片文件夹",
            os.path.join(_root(), "dataset", "images"))
        if not folder:
            return
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        try:
            names = sorted(
                name for name in os.listdir(folder)
                if name.lower().endswith(exts)
                and os.path.isfile(os.path.join(folder, name)))
        except OSError as exc:
            QMessageBox.warning(self, "读取失败", str(exc))
            return
        if not names:
            QMessageBox.information(self, "没有图片", "该文件夹里没有支持的图片。")
            return
        self.thumb_list.blockSignals(True)
        self.thumb_list.clear()
        for name in names:
            path = os.path.join(folder, name)
            item = QListWidgetItem(QIcon(path), name)
            item.setData(Qt.UserRole, path)
            item.setToolTip(path)
            self.thumb_list.addItem(item)
        self.thumb_list.blockSignals(False)
        self.thumb_list.setVisible(True)
        self.thumb_list.setCurrentRow(0)
        self.image_status.setText(f"已载入 {len(names)} 张，点击左侧缩略图逐张验证")
        self._validate_image_path(os.path.join(folder, names[0]))

    def _on_thumb_clicked(self, item):
        path = item.data(Qt.UserRole)
        if path:
            self._validate_image_path(path)

    def _sync_thumb_selection(self, path):
        if self.thumb_list.count() == 0 or self.thumb_list.isHidden():
            return
        target = os.path.abspath(path)
        for row in range(self.thumb_list.count()):
            item = self.thumb_list.item(row)
            if os.path.abspath(str(item.data(Qt.UserRole) or "")) == target:
                if self.thumb_list.currentRow() != row:
                    self.thumb_list.blockSignals(True)
                    self.thumb_list.setCurrentRow(row)
                    self.thumb_list.blockSignals(False)
                return

    def _set_preview_fill(self, checked):
        self.demo_view.set_cover(checked)

    def _validate_image_path(self, path):
        model_path = _resolve_weight_path(self.demo_model.currentText())
        if not model_path:
            QMessageBox.warning(self, "提示", "请先选择权重。")
            return
        self._sync_thumb_selection(path)
        self._stop_demo()
        name = os.path.basename(path)
        self.image_status.setText(f"正在验证 {name}…")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("图片无法解码")
            detector = YOLODetector(model_path=model_path)
            detections = detector.detect(image)
            vis = self._annotate(detector, image, detections)
            self.demo_view.set_image(vis)
            self.image_status.setText(f"{name} · {len(detections)} 个目标")
            self.image_status.setToolTip(path)
            self._append_log(
                f"[图片验证] {name}: {len(detections)} 个目标\n")
            counts = {}
            for det in detections:
                counts[det['class_name']] = counts.get(det['class_name'], 0) + 1
            if counts:
                summary = "，".join(
                    f"{cls}×{count}" for cls, count in counts.items())
                self._append_log(f"  类别统计: {summary}\n")
                for det in detections:
                    u, v = det['center']
                    self._append_log(
                        f"  {det['class_name']} {det['confidence']:.2f} "
                        f"中心=({u:.1f},{v:.1f})\n")
            else:
                self._append_log("  未检测到目标\n")
        except Exception as e:
            self.image_status.setText(f"验证失败：{name}")
            self._append_log(f"[图片验证] 失败: {e}\n")
            QMessageBox.critical(self, "图片验证失败", str(e))
        finally:
            QApplication.restoreOverrideCursor()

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
                model_path=_resolve_weight_path(self.demo_model.currentText()))
            self._demo_timer.start()
            self.btn_demo_stop.setEnabled(True)
            self.image_status.setText("实时相机验证中")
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
            vis = self._annotate(self._demo_detector, frame, dets)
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
        self.image_status.setText("未选择验证图片")
        self.btn_demo.setEnabled(True)
        self.btn_demo_stop.setEnabled(False)

    def _append_log(self, text):
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.moveCursor(QTextCursor.End)
