# -*- coding: utf-8 -*-
"""相机相关 Tab：双相机手动预览与数据集采集。"""

import os
import shutil

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QSize, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QFileDialog, QGroupBox, QHBoxLayout,
                             QLabel, QLineEdit, QMessageBox, QPushButton,
                             QSizePolicy, QSlider, QSpinBox, QSplitter,
                             QVBoxLayout, QWidget)

from config import PROJECT_ROOT
from src.ui.camera_settings import set_exposure_gain
from src.ui.process_runner import project_root_from_env


def cv_to_pixmap(img, max_w=None):
    if img is None:
        return QPixmap()
    h, w = img.shape[:2]
    if max_w and w > max_w:
        scale = max_w / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = img.shape
    qimg = QImage(img.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class AspectRatioPreview(QLabel):
    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._source = QPixmap()
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.setMinimumSize(1, 1)
        self.setStyleSheet("background:black;color:#888;")

    def minimumSizeHint(self):
        return QSize(1, 1)

    def set_image(self, image):
        self._source = cv_to_pixmap(image)
        self._refresh_pixmap()

    def clear_image(self):
        self._source = QPixmap()
        super().clear()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_pixmap()

    def _refresh_pixmap(self):
        if self._source.isNull():
            return
        available = self.contentsRect().size()
        if available.width() <= 0 or available.height() <= 0:
            return
        scaled = self._source.scaled(
            available, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        super().setPixmap(scaled)


class CameraTab(QWidget):
    def __init__(self, hik, d435, parent=None):
        super().__init__(parent)
        self.hik = hik
        self.d435 = d435
        self._hik_busy = False
        self._d435_busy = False
        self._active = False
        self._owns_camera = False

        self._setup_ui()
        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self._refresh)
        self._sync_camera_state()

    def _setup_ui(self):
        root = QVBoxLayout(self)

        hik_box = QGroupBox("相机A · 2D")
        hik_lay = QVBoxLayout(hik_box)
        hik_lay.setSpacing(4)

        self.btn_hik_connect = QPushButton("连接相机A")
        self.btn_hik_connect.clicked.connect(self._connect_hik)
        self.btn_hik_disconnect = QPushButton("断开相机A")
        self.btn_hik_disconnect.setEnabled(False)
        self.btn_hik_disconnect.clicked.connect(self._disconnect_hik)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self.btn_hik_connect)
        btn_row.addWidget(self.btn_hik_disconnect)
        hik_lay.addLayout(btn_row)

        self.hik_exposure = self._make_slider(1000, 100000, 18000)
        self.hik_gain = self._make_slider(0, 300, 100)
        self.hik_exposure_in = QSpinBox()
        self.hik_exposure_in.setRange(1000, 100000)
        self.hik_exposure_in.setValue(18000)
        self.hik_exposure_in.setSingleStep(1000)
        self.hik_gain_in = QSpinBox()
        self.hik_gain_in.setRange(0, 300)
        self.hik_gain_in.setValue(100)
        self.hik_gain_in.setSingleStep(10)
        self.hik_exposure.valueChanged.connect(self.hik_exposure_in.setValue)
        self.hik_exposure_in.valueChanged.connect(self.hik_exposure.setValue)
        self.hik_gain.valueChanged.connect(self.hik_gain_in.setValue)
        self.hik_gain_in.valueChanged.connect(self.hik_gain.setValue)
        hik_lay.addLayout(self._slider_row("曝光", self.hik_exposure,
                                           self._fmt_hik_exp, self.hik_exposure_in))
        hik_lay.addLayout(self._slider_row("增益", self.hik_gain,
                                           self._fmt_hik_gain, self.hik_gain_in))
        self.hik_exposure.valueChanged.connect(self._on_hik_exposure)
        self.hik_gain.valueChanged.connect(self._on_hik_gain)
        self._set_exposure_enabled(False)

        self.hik_label = AspectRatioPreview("未连接")
        hik_lay.addWidget(self.hik_label, 1)

        d435_box = QGroupBox("相机B · RGB / 深度")
        d435_lay = QVBoxLayout(d435_box)
        d435_lay.setSpacing(4)

        self.btn_d435_start = QPushButton("连接相机B")
        self.btn_d435_start.clicked.connect(self._start_d435)
        self.btn_d435_stop = QPushButton("断开相机B")
        self.btn_d435_stop.setEnabled(False)
        self.btn_d435_stop.clicked.connect(self._stop_d435)
        dbtn_row = QHBoxLayout()
        dbtn_row.addWidget(self.btn_d435_start)
        dbtn_row.addWidget(self.btn_d435_stop)
        d435_lay.addLayout(dbtn_row)

        self.d435_rgb_exp = self._make_slider(1, 10000, 300)
        self.d435_depth_exp = self._make_slider(1, 5000, 200)
        self.btn_d435_tune = QPushButton("深度曝光自适应")
        self.btn_d435_tune.clicked.connect(self._tune_d435)
        d435_lay.addLayout(self._slider_row("RGB曝光", self.d435_rgb_exp,
                                            lambda v: f"{v}us"))
        d435_lay.addLayout(self._slider_row("深度曝光", self.d435_depth_exp,
                                            lambda v: f"{v}us"))
        d435_lay.addWidget(self.btn_d435_tune)
        self.d435_rgb_exp.valueChanged.connect(self._on_d435_exposure)
        self.d435_depth_exp.valueChanged.connect(self._on_d435_exposure)

        self.chk_depth = QCheckBox("显示深度伪彩")
        self.d435_info = QLabel("未连接")
        info_row = QHBoxLayout()
        info_row.addWidget(self.chk_depth)
        info_row.addWidget(self.d435_info)
        info_row.addStretch(1)
        d435_lay.addLayout(info_row)

        self.d435_label = AspectRatioPreview("未连接")
        d435_lay.addWidget(self.d435_label, 1)

        top = QHBoxLayout()
        top.addWidget(hik_box, 1)
        top.addWidget(d435_box, 1)
        root.addLayout(top)

        self.status_label = QLabel("就绪")
        root.addWidget(self.status_label)

    def _make_slider(self, lo, hi, val):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    def _slider_row(self, title, slider, fmt, spin=None):
        lab = QLabel(fmt(slider.value()))
        lab.setMinimumWidth(56)
        slider.valueChanged.connect(lambda v, l=lab, f=fmt: l.setText(f(v)))
        row = QHBoxLayout()
        row.setSpacing(4)
        name = QLabel(title)
        name.setMinimumWidth(52)
        row.addWidget(name)
        row.addWidget(slider, 1)
        if spin is not None:
            row.addWidget(spin)
        row.addWidget(lab)
        return row

    def _fmt_hik_exp(self, v):
        return f"{v}us"

    def _fmt_hik_gain(self, v):
        return f"{v / 10:.1f}dB"

    def _camera_size(self):
        width = int(getattr(self.hik, "width", 0) or 0)
        height = int(getattr(self.hik, "height", 0) or 0)
        return f"{width}x{height}" if width and height else "尺寸未知"

    def _sync_camera_state(self):
        connected = bool(getattr(self.hik, "connected", False))
        self.btn_hik_connect.setEnabled(not connected and not self._hik_busy)
        self.btn_hik_disconnect.setEnabled(connected)
        self._set_exposure_enabled(connected)

    def _connect_hik(self):
        if self._hik_busy:
            return
        if getattr(self.hik, "connected", False):
            self._owns_camera = False
            self._sync_camera_state()
            self._log_status("相机A已连接，复用现有会话")
            return
        self._hik_busy = True
        self._owns_camera = False
        self._sync_camera_state()
        try:
            if not self.hik.connect():
                self._log_status("相机A连接失败")
                return
            ensure_color = getattr(self.hik, "ensure_color", None)
            if callable(ensure_color):
                ensure_color()
            self.hik.apply_fixed_settings(
                exposure_us=self.hik_exposure.value(),
                gain_db=self.hik_gain.value() / 10.0)
        except Exception as exc:
            if getattr(self.hik, "connected", False):
                self.hik.disconnect()
            self._log_status(f"相机A连接异常: {exc}")
            return
        else:
            self._owns_camera = True
            self._log_status(f"相机A已连接 {self._camera_size()}")
        finally:
            self._hik_busy = False
            self._sync_camera_state()

    def _disconnect_hik(self):
        self.timer.stop()
        if not self._owns_camera:
            self._live_frame = None
            self.hik_label.clear_image()
            self.hik_label.setText("未在本页连接")
            self._sync_camera_state()
            self._log_status("相机A由其他页面维护，本页已停止预览；请到所有者页面断开")
            return
        try:
            self.hik.disconnect()
        finally:
            self._owns_camera = False
        self._sync_camera_state()
        self.hik_label.clear_image()
        self.hik_label.setText("未连接")
        self._log_status("相机A已断开")

    def _set_exposure_enabled(self, enabled):
        for w in (self.hik_exposure, self.hik_exposure_in,
                  self.hik_gain, self.hik_gain_in):
            w.setEnabled(enabled)

    def _on_hik_exposure(self, v):
        set_exposure_gain(v, self.hik_gain.value() / 10.0)
        if getattr(self.hik, "connected", False):
            self.hik.set_exposure(v)

    def _on_hik_gain(self, v):
        set_exposure_gain(self.hik_exposure.value(), v / 10.0)
        if getattr(self.hik, "connected", False):
            self.hik.set_gain(v / 10.0)

    def _start_d435(self):
        if self._d435_busy:
            return
        if self.d435.pipeline:
            self.btn_d435_start.setEnabled(False)
            self.btn_d435_stop.setEnabled(True)
            self._log_status("相机B已连接，复用现有预览")
            return
        self._d435_busy = True
        self.btn_d435_start.setEnabled(False)
        try:
            self.d435.start()
            self.d435.set_manual_exposure(rgb_exposure=self.d435_rgb_exp.value(),
                                          depth_exposure=self.d435_depth_exp.value())
        except Exception as exc:
            self._log_status(f"相机B连接失败: {exc}")
        else:
            self.btn_d435_stop.setEnabled(True)
            self._log_status(
                f"相机B已连接 {self.d435.rgb_res[0]}x{self.d435.rgb_res[1]}")
        finally:
            self._d435_busy = False
            self.btn_d435_start.setEnabled(not bool(self.d435.pipeline))

    def _stop_d435(self):
        self.d435.stop()
        self.btn_d435_start.setEnabled(True)
        self.btn_d435_stop.setEnabled(False)
        self.d435_label.clear_image()
        self.d435_label.setText("未连接")
        self.d435_info.setText("未连接")
        self._log_status("相机B已断开")

    def _on_d435_exposure(self, _v):
        if self.d435.pipeline:
            self.d435.set_manual_exposure(rgb_exposure=self.d435_rgb_exp.value(),
                                          depth_exposure=self.d435_depth_exp.value())

    def _tune_d435(self):
        if self.d435.pipeline:
            exp = self.d435.tune_depth_exposure()
            if exp is not None:
                self.d435_depth_exp.blockSignals(True)
                self.d435_depth_exp.setValue(int(exp))
                self.d435_depth_exp.blockSignals(False)

    def _refresh(self):
        if getattr(self.hik, "connected", False):
            frame = self.hik.get_frame()
            if frame is not None:
                self._live_frame = frame
                self.hik_label.set_image(frame)

        if self.d435.pipeline:
            try:
                color, depth = self.d435.get_frames()
            except Exception:
                return
            if color is not None:
                if self.chk_depth.isChecked() and depth is not None:
                    vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX,
                                        dtype=cv2.CV_8U)
                    vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
                    self.d435_label.set_image(vis)
                else:
                    self.d435_label.set_image(color)
                if depth is not None:
                    cy, cx = depth.shape[0] // 2, depth.shape[1] // 2
                    patch = depth[max(0, cy - 8):cy + 8, max(0, cx - 8):cx + 8]
                    valid = patch[patch > 0]
                    txt = (f"{np.median(valid) * 1000:.0f}mm"
                           if valid.size else "中心无深度")
                    self.d435_info.setText(f"中心深度: {txt}")

    def _log_status(self, msg):
        self.status_label.setText(msg)

    def set_active(self, active):
        self._active = bool(active)
        if active:
            self.timer.start()
        else:
            self.timer.stop()


class CollectTab(QWidget):
    def __init__(self, hik, parent=None):
        super().__init__(parent)
        self.hik = hik
        self._active = False
        self._capture_busy = False
        self._last_frame = None
        self._last_dir = None
        self._setup_ui()
        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self._refresh)

    def _setup_ui(self):
        root = QVBoxLayout(self)
        box = QGroupBox("数据采集 · 相机A")
        lay = QVBoxLayout(box)

        row = QHBoxLayout()
        row.addWidget(QLabel("类别:"))
        self.cls_edit = QLineEdit("blue_cube")
        row.addWidget(self.cls_edit)
        self.count_label = QLabel("0 张")
        row.addWidget(self.count_label)
        lay.addLayout(row)

        btn_row = QHBoxLayout()
        self.btn_capture = QPushButton("拍照")
        self.btn_capture.clicked.connect(self._capture)
        self.btn_capture.setEnabled(False)
        self.btn_reset = QPushButton("更新计数")
        self.btn_reset.clicked.connect(self._update_count)
        btn_row.addWidget(self.btn_capture)
        btn_row.addWidget(self.btn_reset)
        lay.addLayout(btn_row)

        import_row = QHBoxLayout()
        self.btn_import = QPushButton("导入图片…")
        self.btn_import.setToolTip("选择一个或多个图片文件，拷入 dataset/images")
        self.btn_import.clicked.connect(self._pick_files)
        self.btn_import_dir = QPushButton("导入文件夹…")
        self.btn_import_dir.setToolTip("选择一个文件夹，把其中所有图片拷入 dataset/images")
        self.btn_import_dir.clicked.connect(self._pick_folder)
        import_row.addWidget(self.btn_import)
        import_row.addWidget(self.btn_import_dir)
        lay.addLayout(import_row)

        self.preview = AspectRatioPreview("先在上方连接相机A")
        lay.addWidget(self.preview, 1)

        hint = QLabel("类别名作为文件名前缀；同图多类用 multi。")
        hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(hint)

        root.addWidget(box)

    def _output_dir(self):
        root = project_root_from_env() or PROJECT_ROOT
        return os.path.join(root, "dataset", "images")

    IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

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
        n = len([f for f in os.listdir(self._output_dir())
                 if f.startswith(cls + "_") and f.endswith(".jpg")])
        self.count_label.setText(f"{n} 张")

    def _capture(self):
        print("[采集] 点击拍照", flush=True)
        if not self.hik.connected:
            self.count_label.setText("相机未连接")
            print("[采集] 相机未连接", flush=True)
            return
        cls = self.cls_edit.text().strip()
        if not cls:
            self.count_label.setText("类别名不能为空")
            return
        frame = getattr(self, '_last_frame', None)
        if frame is None:
            self.count_label.setText("暂无画面，稍后再拍")
            print("[采集] 无缓存帧", flush=True)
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
                print(f"[采集] 保存失败: {path}", flush=True)
                return
            self.count_label.setText(f"已保存: {os.path.basename(path)}")
            print(f"[采集] 已保存 {path}", flush=True)
        except Exception as exc:
            self.count_label.setText(f"异常: {exc}")
            print(f"[采集] 异常: {exc}", flush=True)

    def _refresh(self):
        if not self._active or not getattr(self.hik, "connected", False):
            if self._active:
                self.preview.clear_image()
                self.preview.setText("先在上方连接相机A")
                self.btn_capture.setEnabled(False)
                self.count_label.setText("相机未连接")
            return
        try:
            frame = self.hik.get_frame()
        except Exception as exc:
            self.count_label.setText(f"取帧失败: {exc}")
            return
        if frame is not None:
            self._last_frame = frame
            self.preview.set_image(frame)
        self.btn_capture.setEnabled(frame is not None and not self._capture_busy)

    def set_active(self, active):
        self._active = bool(active)
        if active:
            self.timer.start()
            self._refresh()
        else:
            self.timer.stop()


class CameraWorkspace(QWidget):
    def __init__(self, hik, d435, parent=None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.camera_tab = CameraTab(hik, d435)
        self.collect_tab = CollectTab(hik)
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.camera_tab)
        self.splitter.addWidget(self.collect_tab)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([980, 380])
        self.collect_tab.setMinimumWidth(360)
        root.addWidget(self.splitter)

        self.hik = hik
        self.d435 = d435
        self._active = False

    def set_active(self, active):
        self._active = bool(active)
        self.camera_tab.set_active(active)
        self.collect_tab.set_active(active)

    def stop(self):
        self.camera_tab.timer.stop()
        self.collect_tab.timer.stop()

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)