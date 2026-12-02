# -*- coding: utf-8 -*-
"""相机与采集页：动态相机网格 + 数据集采集。"""

import os
import shutil

import cv2
from PyQt5.QtWidgets import (QFileDialog, QHBoxLayout, QLabel,
                             QLineEdit, QMessageBox, QPushButton,
                             QSizePolicy, QVBoxLayout, QWidget)

from config import PROJECT_ROOT
from src.ui.camera_grid import CameraGrid
from src.ui.process_runner import project_root_from_env


class CollectTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._active = False
        self._capture_busy = False
        self._last_frame = None
        self._last_dir = None
        self.camera_id = ""
        self._source_connected = False
        self._setup_ui()

    def _setup_ui(self):
        self.setObjectName("collectBar")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 7, 12, 7)
        root.setSpacing(8)

        self.source_label = QLabel("采集源：未选择相机")
        self.source_label.setObjectName("collectSource")
        root.addWidget(self.source_label)
        root.addWidget(QLabel("类别:"))
        self.cls_edit = QLineEdit("blue_cube")
        self.cls_edit.setFixedWidth(160)
        root.addWidget(self.cls_edit)
        self.count_label = QLabel("0 张")
        root.addWidget(self.count_label)
        root.addStretch(1)

        self.btn_capture = QPushButton("拍照")
        self.btn_capture.setProperty("primary", True)
        self.btn_capture.clicked.connect(self._capture)
        self.btn_capture.setEnabled(False)
        self.btn_reset = QPushButton("更新计数")
        self.btn_reset.clicked.connect(self._update_count)
        self.btn_import = QPushButton("导入图片…")
        self.btn_import.setToolTip("选择一个或多个图片文件，拷入 dataset/images")
        self.btn_import.clicked.connect(self._pick_files)
        self.btn_import_dir = QPushButton("导入文件夹…")
        self.btn_import_dir.setToolTip("选择一个文件夹，把其中所有图片拷入 dataset/images")
        self.btn_import_dir.clicked.connect(self._pick_folder)
        for button in (self.btn_capture, self.btn_reset,
                       self.btn_import, self.btn_import_dir):
            root.addWidget(button)

    def _output_dir(self):
        root = project_root_from_env() or PROJECT_ROOT
        return os.path.join(root, "dataset", "images")

    IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

    def set_source(self, camera_id, label):
        self.camera_id = str(camera_id or "")
        self._source_connected = False
        self._last_frame = None
        self.btn_capture.setEnabled(False)
        self.source_label.setText(f"采集源：{label or '未选择相机'}")
        self._update_count()

    def update_active_frame(self, camera_id, frame, connected):
        if camera_id != self.camera_id:
            return
        self._source_connected = bool(connected)
        self._last_frame = frame if frame is not None else None
        self.btn_capture.setEnabled(
            frame is not None and not self._capture_busy)

    def _pick_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择要导入的图片", self._last_dir or "",
            "图片 (*.jpg *.jpeg *.png *.bmp)")
        if files:
            self._import_images(files)

    def _pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "选择图片文件夹",
                                             self._last_dir or "")
        if not d:
            return
        try:
            names = sorted(os.listdir(d))
        except OSError as exc:
            QMessageBox.warning(self, "读取失败", str(exc))
            return
        files = [os.path.join(d, n) for n in names
                 if n.lower().endswith(self.IMG_EXTS)]
        if not files:
            QMessageBox.information(self, "没有图片",
                                    "%s 里没有 jpg/jpeg/png/bmp" % d)
            return
        self._import_images(files)

    def _unique_name(self, out_dir, name):
        """同名不覆盖：追加 _1/_2 ……（覆盖会让已有 XML 对不上图）。"""
        base, ext = os.path.splitext(name)
        cand, i = name, 1
        while os.path.exists(os.path.join(out_dir, cand)):
            cand = "%s_%d%s" % (base, i, ext)
            i += 1
        return cand

    def _import_images(self, files):
        out_dir = self._output_dir()
        os.makedirs(out_dir, exist_ok=True)
        copied = skipped = 0
        for src in files:
            if not src.lower().endswith(self.IMG_EXTS):
                skipped += 1
                continue
            dst = os.path.join(out_dir,
                               self._unique_name(out_dir, os.path.basename(src)))
            try:
                shutil.copy2(src, dst)
                copied += 1
            except OSError as exc:
                skipped += 1
                print(f"[导入] 失败 {src}: {exc}")
        if files:
            self._last_dir = os.path.dirname(files[0])
        self._update_count()

        refreshed = False
        lab = getattr(self.window(), "labelimg_tab", None)
        if lab is not None:
            try:
                lab.import_dir_images(out_dir)
                refreshed = True
            except Exception as exc:
                print(f"[导入] 标注页刷新失败: {exc}")

        msg = "已导入 %d 张 → dataset/images" % copied
        if skipped:
            msg += "\n跳过 %d 个（非图片或不可读）" % skipped
        msg += ("\n「标注」页已刷新，可直接画框；XML 仍存到 dataset/labels。"
                if refreshed else
                "\n请切到「标注」页按 Ctrl+U 打开 dataset/images。")
        QMessageBox.information(self, "导入完成", msg)

    def _update_count(self):
        cls = self.cls_edit.text().strip()
        if not cls:
            return
        out_dir = self._output_dir()
        if not os.path.isdir(out_dir):
            self.count_label.setText("0 张")
            return
        n = len([f for f in os.listdir(out_dir)
                 if f.startswith(cls + "_") and f.endswith(".jpg")])
        self.count_label.setText(f"{n} 张")

    def _capture(self):
        print("[采集] 点击拍照", flush=True)
        if not self.camera_id:
            self.count_label.setText("先选择相机")
            return
        if not self._source_connected:
            self.count_label.setText("相机未连接")
            return
        cls = self.cls_edit.text().strip()
        if not cls:
            self.count_label.setText("类别名不能为空")
            return
        frame = self._last_frame
        if frame is None:
            self.count_label.setText("暂无画面，稍后再拍")
            return
        try:
            import re
            out_dir = self._output_dir()
            os.makedirs(out_dir, exist_ok=True)
            nums = []
            for f in os.listdir(out_dir):
                m = re.match(re.escape(cls) + r"_(\d+)\.jpg$", f)
                if m:
                    nums.append(int(m.group(1)))
            n = (max(nums) + 1) if nums else 0
            path = os.path.join(out_dir, f"{cls}_{n:04d}.jpg")
            ok = cv2.imwrite(path, frame)
            if not ok:
                self.count_label.setText(f"保存失败: {path}")
                return
            self.count_label.setText(f"已保存: {os.path.basename(path)}")
            print(f"[采集] 已保存 {path}", flush=True)
        except Exception as exc:
            self.count_label.setText(f"异常: {exc}")
            print(f"[采集] 异常: {exc}", flush=True)

    def set_active(self, active):
        self._active = bool(active)


class CameraWorkspace(QWidget):
    def __init__(self, camera_hub, parent=None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.hub = camera_hub
        self.camera_tab = CameraGrid(camera_hub)
        self.collect_tab = CollectTab()
        root.addWidget(self.camera_tab, 1)
        root.addWidget(self.collect_tab)

        self.camera_tab.active_camera_changed.connect(self._on_active_changed)
        self.camera_tab.active_frame_ready.connect(self._on_active_frame)
        self._on_active_changed(
            self.camera_tab.active_camera_id(),
            self.camera_tab.active_camera_label(),
        )
        self._active = False

    def _on_active_changed(self, camera_id, label):
        self.collect_tab.set_source(camera_id, label)

    def _on_active_frame(self, camera_id, frame, connected):
        self.collect_tab.update_active_frame(camera_id, frame, connected)

    def set_active(self, active):
        self._active = bool(active)
        self.camera_tab.set_active(active)
        self.collect_tab.set_active(active)

    def stop(self):
        self.camera_tab.stop()

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)
