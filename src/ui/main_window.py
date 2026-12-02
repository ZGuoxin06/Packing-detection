# -*- coding: utf-8 -*-
"""主窗口：把相机预览、标定、采集、标注整理、训练整合为多标签页。"""

import os
import sys
import traceback

from PyQt5.QtWidgets import QApplication, QLabel, QMainWindow, QTabWidget

from config import PROJECT_ROOT
from src.cameras import RealSenseCamera, create_camera
from src.cameras.camera_hub import CameraHub
from src.ui.camera_tabs import CameraWorkspace
from src.ui.tcp_tab import TCPTab
from src.ui.workflow_tabs import CalibrationTab, TrainTab
from src.ui.xanylabel_tab import XAnyLabelTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GeYolo 视觉采集与训练工作台")
        screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            self.resize(max(640, min(1400, available.width() - 40)),
                        max(480, min(860, available.height() - 60)))
        else:
            self.resize(1200, 760)

        self.hik = create_camera("primary_2d")
        self.d435 = RealSenseCamera()
        shared_cameras = {
            str(getattr(self.hik, "camera_id", "cam_a")): self.hik,
            str(getattr(self.d435, "camera_id", "cam_b")): self.d435,
        }
        self.camera_hub = CameraHub(
            shared_cameras=shared_cameras, project_root=PROJECT_ROOT)

        # labelImg 嵌入后其 canvas 会通过 .window() 访问这些属性
        self.file_path = None
        self.label_coordinates = QLabel("")
        self.label_coordinates.hide()

        self.tabs = QTabWidget(self)
        self.workspace = CameraWorkspace(self.hik, self.d435)
        self.camera_tab = self.workspace.camera_tab
        self.collect_tab = self.workspace.collect_tab
        self.calib_tab = CalibrationTab(
            camera_hub=self.camera_hub, project_root=PROJECT_ROOT, parent=self)
        self.train_tab = TrainTab(self.hik)
        self.tcp_tab = TCPTab()
        self.labelimg_tab = self._create_labelimg_tab()
        self.xanylabel_tab = XAnyLabelTab()

        self.tabs.addTab(self.workspace, "相机与采集")
        self.tabs.addTab(self.calib_tab, "标定")
        if self.labelimg_tab is not None:
            self.tabs.addTab(self.labelimg_tab, "标注")
        self.tabs.addTab(self.xanylabel_tab, "AI 标注")
        self.tabs.addTab(self.train_tab, "YOLO 训练")
        self.tabs.addTab(self.tcp_tab, "TCP")

        self.tabs.currentChanged.connect(self._on_tab_changed)
        self._on_tab_changed(0)

        self.setCentralWidget(self.tabs)

    def _create_labelimg_tab(self):
        try:
            # 打包后 PROJECT_ROOT 指向 exe 目录，labelImg 模块已内置进 exe
            lidir = os.path.join(PROJECT_ROOT, "tools", "labelImg")
            if lidir not in sys.path:
                sys.path.insert(0, lidir)
            from labelImg import MainWindow
            img_dir = os.path.join(PROJECT_ROOT, "dataset", "images")
            os.makedirs(img_dir, exist_ok=True)
            return MainWindow(
                img_dir,                                   # 传目录 → 自动导入图片
                default_prefdef_class_file=os.path.join(
                    lidir, "data", "predefined_classes.txt"),
                default_save_dir=os.path.join(PROJECT_ROOT, "dataset", "labels"),
                embedded=True,
            )
        except Exception as exc:
            print(f"[UI] labelImg 嵌入失败，用独立启动代替: {exc}")
            traceback.print_exc()
            return None

    def _on_tab_changed(self, index):
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if hasattr(w, "set_active"):
                w.set_active(i == index)

    def closeEvent(self, event):
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if hasattr(w, "timer"):
                w.timer.stop()
            if hasattr(w, "_demo_timer"):
                self.train_tab._stop_demo()
        if hasattr(self, "workspace"):
            self.workspace.stop()
        if hasattr(self, "xanylabel_tab"):
            self.xanylabel_tab.shutdown()
        if hasattr(self, "calib_tab") and hasattr(self.calib_tab, "shutdown"):
            self.calib_tab.shutdown()
        if self.hik.connected:
            self.hik.disconnect()
        if self.d435.pipeline:
            self.d435.stop()
        if hasattr(self, "tcp_tab") and hasattr(self.tcp_tab, "_stop"):
            self.tcp_tab._stop()
        super().closeEvent(event)