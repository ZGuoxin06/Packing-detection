# -*- coding: utf-8 -*-
"""动态 2D 相机网格：1/2/4 路预览与采集源选择。"""

import cv2
from PyQt5.QtCore import QSettings, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.cameras.camera_hikvision import sdk_status
from src.cameras.camera_webcam import probe_webcams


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
        self._cover = False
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

    def set_cover(self, cover):
        """True = 等比放大后居中裁切，填满预览区（无黑边）。"""
        self._cover = bool(cover)
        self._refresh_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_pixmap()

    def _refresh_pixmap(self):
        if self._source.isNull():
            return
        available = self.contentsRect().size()
        if available.width() <= 0 or available.height() <= 0:
            return
        if self._cover:
            scaled = self._source.scaled(
                available, Qt.KeepAspectRatioByExpanding,
                Qt.SmoothTransformation)
            x = max(0, (scaled.width() - available.width()) // 2)
            y = max(0, (scaled.height() - available.height()) // 2)
            scaled = scaled.copy(x, y, available.width(), available.height())
            super().setPixmap(scaled)
            return
        scaled = self._source.scaled(
            available, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        super().setPixmap(scaled)


class ClickablePreview(AspectRatioPreview):
    clicked = pyqtSignal()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class WebcamScanThread(QThread):
    found = pyqtSignal(list)
    failed = pyqtSignal(str)

    def run(self):
        try:
            self.found.emit(probe_webcams())
        except Exception as exc:
            self.failed.emit(str(exc))


class CameraCard(QFrame):
    active_requested = pyqtSignal(int)
    camera_changed = pyqtSignal(int, str)
    connect_requested = pyqtSignal(int)
    disconnect_requested = pyqtSignal(int)
    settings_changed = pyqtSignal(int, int, float)

    def __init__(self, index, parent=None):
        super().__init__(parent)
        self.index = index
        self.camera_id = ""
        self.driver = ""
        self._connected = False
        self._camera = None
        self._syncing = False
        self._settings_supported = True
        self.setObjectName("cameraCard")
        self.setProperty("active", False)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 9, 10, 9)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(6)
        self.slot_label = QLabel(f"画面 {self.index + 1}")
        self.slot_label.setObjectName("cameraSlotTitle")
        header.addWidget(self.slot_label)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(130)
        self.combo.currentIndexChanged.connect(self._on_combo_changed)
        header.addWidget(self.combo, 1)
        self.active_badge = QLabel("采集中")
        self.active_badge.setObjectName("captureBadge")
        self.active_badge.hide()
        header.addWidget(self.active_badge)
        self.btn_active = QPushButton("用于采集")
        self.btn_active.setProperty("small", True)
        self.btn_active.clicked.connect(
            lambda: self.active_requested.emit(self.index))
        header.addWidget(self.btn_active)
        root.addLayout(header)

        self.preview = ClickablePreview("选择并连接相机")
        self.preview.clicked.connect(
            lambda: self.active_requested.emit(self.index))
        root.addWidget(self.preview, 1)

        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.btn_connect = QPushButton("连接")
        self.btn_connect.clicked.connect(
            lambda: self.connect_requested.emit(self.index))
        self.btn_disconnect = QPushButton("断开")
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.clicked.connect(
            lambda: self.disconnect_requested.emit(self.index))
        self.state_label = QLabel("未选择相机")
        self.state_label.setObjectName("cameraState")
        self.state_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.settings_toggle = QToolButton()
        self.settings_toggle.setText("参数")
        self.settings_toggle.setCheckable(True)
        self.settings_toggle.setArrowType(Qt.RightArrow)
        self.settings_toggle.toggled.connect(self._toggle_settings)
        controls.addWidget(self.btn_connect)
        controls.addWidget(self.btn_disconnect)
        controls.addWidget(self.state_label, 1)
        controls.addWidget(self.settings_toggle)
        root.addLayout(controls)

        self.settings_panel = QWidget()
        settings = QVBoxLayout(self.settings_panel)
        settings.setContentsMargins(0, 2, 0, 0)
        settings.setSpacing(3)
        self.exp_slider, self.exp_spin, exp_row = self._slider_row(
            "曝光", 1000, 100000, 18000, " us", 1)
        self.gain_slider, self.gain_spin, gain_row = self._slider_row(
            "增益", 0, 300, 100, " dB", 0.1)
        self.exp_slider.valueChanged.connect(self.exp_spin.setValue)
        self.exp_spin.valueChanged.connect(self.exp_slider.setValue)
        self.gain_slider.valueChanged.connect(self.gain_spin.setValue)
        self.gain_spin.valueChanged.connect(self.gain_slider.setValue)
        self.exp_slider.valueChanged.connect(self._emit_settings)
        self.gain_slider.valueChanged.connect(self._emit_settings)
        settings.addLayout(exp_row)
        settings.addLayout(gain_row)
        self.settings_panel.hide()
        root.addWidget(self.settings_panel)
        self._set_controls_enabled(False)

    def _slider_row(self, title, low, high, value, suffix, scale):
        row = QHBoxLayout()
        row.setSpacing(5)
        name = QLabel(title)
        name.setMinimumWidth(34)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(low, high)
        slider.setValue(value)
        slider.setTracking(False)
        if scale == 0.1:
            spin = QDoubleSpinBox()
            spin.setRange(low / 10.0, high / 10.0)
            spin.setSingleStep(0.1)
            spin.setDecimals(1)
            spin.setValue(value / 10.0)
        else:
            spin = QSpinBox()
            spin.setRange(low, high)
            spin.setSingleStep(100)
            spin.setValue(value)
        spin.setSuffix(suffix)
        spin.setFixedWidth(104)
        row.addWidget(name)
        row.addWidget(slider, 1)
        row.addWidget(spin)
        return slider, spin, row

    def set_camera_options(self, options):
        current = self.combo.currentData()
        self._syncing = True
        self.combo.clear()
        self.combo.addItem("未选择", "")
        for cid, label, driver in options:
            self.combo.addItem(f"{label} ({cid})", cid)
        index = self.combo.findData(current)
        self.combo.setCurrentIndex(index if index >= 0 else 0)
        self._syncing = False
        self.combo.setEnabled(bool(options))

    def set_assignment(self, camera_id, info):
        self._syncing = True
        index = self.combo.findData(camera_id or "")
        self.combo.setCurrentIndex(max(0, index))
        self._syncing = False
        self.camera_id = camera_id or ""
        self.driver = (info or {}).get("driver", "")
        self._settings_supported = self.driver != "webcam"
        self.settings_toggle.setVisible(self._settings_supported)
        if not self._settings_supported:
            self.settings_toggle.setChecked(False)
            self.settings_panel.hide()
        if not self.camera_id:
            self._connected = False
            self._camera = None
            self.preview.clear_image()
            self.preview.setText("在当前画面选择相机")
            self.state_label.setText("未选择相机")
            self._set_controls_enabled(False)
            return
        self.preview.clear_image()
        self.preview.setText("点击连接相机")
        self.state_label.setText("未连接")
        self._set_controls_enabled(True)

    def bind_camera(self, camera):
        self._camera = camera
        if camera is not None:
            exposure = int(getattr(camera, "default_exposure_us", 0) or 0)
            gain = float(getattr(camera, "default_gain_db", 0.0) or 0.0)
            if exposure > 0:
                self._set_settings_values(exposure, gain)
            ensure_color = getattr(camera, "ensure_color", None)
            if callable(ensure_color):
                try:
                    ensure_color()
                except Exception:
                    pass

    def update_channel(self, channel, sdk_available):
        connected = bool(channel.get("connected"))
        has_image = bool(channel.get("has_image"))
        error = str(channel.get("last_error") or "")
        width = channel.get("width") or 0
        height = channel.get("height") or 0
        self._connected = connected
        if not self.camera_id:
            self.state_label.setText("未选择相机")
        elif error:
            self.state_label.setText(f"错误：{error}")
            self.state_label.setToolTip(error)
        elif connected and has_image and width and height:
            self.state_label.setText(f"已连接 · {width}×{height}")
        elif connected:
            self.state_label.setText("已连接 · 等待画面")
        elif self.driver == "hikvision" and not sdk_available:
            self.state_label.setText("海康 MVS 未加载")
        else:
            self.state_label.setText("未连接")
        can_connect = bool(
            self.camera_id
            and not connected
            and (self.driver != "hikvision" or sdk_available)
        )
        self.btn_connect.setEnabled(can_connect)
        self.btn_disconnect.setEnabled(connected)
        self._set_settings_enabled(connected)

    def set_frame(self, frame):
        if frame is None:
            self.preview.clear_image()
            self.preview.setText(
                "等待画面" if self._connected else "点击连接相机")
            return
        self.preview.set_image(frame)

    def set_busy(self, busy):
        if busy:
            self.state_label.setText("正在连接…")
        self.btn_connect.setEnabled(not busy and not self._connected and bool(self.camera_id))
        self.btn_disconnect.setEnabled(not busy and self._connected)
        self.combo.setEnabled(not busy)

    def set_active(self, active):
        self.setProperty("active", bool(active))
        self.active_badge.setVisible(bool(active))
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def _set_controls_enabled(self, enabled):
        self.btn_connect.setEnabled(bool(enabled and self.camera_id))
        self.btn_disconnect.setEnabled(False)
        self.settings_toggle.setEnabled(bool(
            enabled and self.camera_id and self._settings_supported))
        self._set_settings_enabled(False)

    def _set_settings_enabled(self, enabled):
        available = bool(
            enabled and self._camera is not None and self._settings_supported)
        self.exp_slider.setEnabled(available)
        self.exp_spin.setEnabled(available)
        self.gain_slider.setEnabled(available)
        self.gain_spin.setEnabled(available)

    def _set_settings_values(self, exposure, gain_db):
        self._syncing = True
        self.exp_slider.setValue(int(exposure))
        self.exp_spin.setValue(int(exposure))
        self.gain_slider.setValue(int(round(float(gain_db) * 10)))
        self.gain_spin.setValue(float(gain_db))
        self._syncing = False

    def settings_values(self):
        return int(self.exp_spin.value()), float(self.gain_spin.value())

    def _toggle_settings(self, expanded):
        self.settings_toggle.setArrowType(
            Qt.DownArrow if expanded else Qt.RightArrow)
        self.settings_panel.setVisible(expanded)

    def _emit_settings(self, _value):
        if not self._syncing:
            exposure, gain = self.settings_values()
            self.settings_changed.emit(self.index, exposure, gain)

    def _on_combo_changed(self, _index):
        if not self._syncing:
            self.camera_changed.emit(self.index, str(self.combo.currentData() or ""))


class CameraGrid(QWidget):
    active_camera_changed = pyqtSignal(str, str)
    active_frame_ready = pyqtSignal(str, object, bool)

    OWNER = "camera_page"

    def __init__(self, camera_hub, parent=None, settings=None):
        super().__init__(parent)
        self.hub = camera_hub
        self._settings = settings or QSettings("GeYolo", "CameraPage")
        self._sdk = sdk_status()
        self._cameras = {}
        self._camera_order = []
        self._assignments = ["", "", "", ""]
        self._active_id = ""
        self._layout_count = 1
        self._active = False
        self._scan_thread = None
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self.refresh)
        self._register_saved_webcams()
        self.reload_cameras()
        self._restore_state()
        self._apply_layout(save=False)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        top = QHBoxLayout()
        title = QLabel("采集画面")
        title.setObjectName("pageSectionTitle")
        top.addWidget(title)
        top.addWidget(QLabel("布局"))
        self.layout_combo = QComboBox()
        self.layout_combo.addItem("1 画面", 1)
        self.layout_combo.addItem("2 画面", 2)
        self.layout_combo.addItem("4 画面", 4)
        self.layout_combo.currentIndexChanged.connect(self._layout_changed)
        top.addWidget(self.layout_combo)
        self.btn_scan_webcams = QPushButton("扫描电脑摄像头")
        self.btn_scan_webcams.clicked.connect(self._scan_webcams)
        top.addWidget(self.btn_scan_webcams)
        self.webcam_scan_status = QLabel("")
        self.webcam_scan_status.setObjectName("webcamScanStatus")
        top.addWidget(self.webcam_scan_status)
        top.addStretch(1)
        self.sdk_label = QLabel()
        self.sdk_label.setObjectName("sdkStatus")
        top.addWidget(self.sdk_label)
        root.addLayout(top)

        self.grid = QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(8)
        self.cards = []
        for index in range(4):
            card = CameraCard(index)
            card.active_requested.connect(self._activate_index)
            card.camera_changed.connect(self._camera_changed)
            card.connect_requested.connect(self.connect_camera)
            card.disconnect_requested.connect(self.disconnect_camera)
            card.settings_changed.connect(self._apply_settings)
            self.cards.append(card)
        root.addLayout(self.grid, 1)
        self._update_sdk_label()

    def _update_sdk_label(self):
        hik = [item for item in self._camera_order
               if self._cameras[item].get("driver") == "hikvision"]
        if not hik:
            self.sdk_label.hide()
            return
        self.sdk_label.show()
        if self._sdk["available"]:
            self.sdk_label.setText("海康 MVS：已加载")
            self.sdk_label.setProperty("bad", False)
            self.sdk_label.setToolTip(self._sdk["dll_path"])
        else:
            self.sdk_label.setText("海康 MVS：缺少 MvCameraControl.dll")
            self.sdk_label.setProperty("bad", True)
            self.sdk_label.setToolTip(
                f"Python: {self._sdk['sdk_path']}\nDLL: {self._sdk['dll_path']}\n"
                f"{self._sdk['error']}")
        self.sdk_label.style().unpolish(self.sdk_label)
        self.sdk_label.style().polish(self.sdk_label)

    def reload_cameras(self):
        items = self.hub.list_2d_cameras()
        self._camera_order = [str(item["id"]) for item in items]
        self._cameras = {str(item["id"]): item for item in items}
        options = []
        for cid in self._camera_order:
            item = self._cameras[cid]
            label = item.get("label") or cid
            options.append((cid, str(label), str(item.get("driver") or "")))
        for card in self.cards:
            card.set_camera_options(options)
        self._update_sdk_label()

    def default_camera_id(self):
        for cid in self._camera_order:
            if self._cameras[cid].get("driver") == "hikvision":
                return cid
        return self._camera_order[0] if self._camera_order else ""

    @staticmethod
    def _parse_webcam_indices(raw):
        if raw is None:
            return []
        if isinstance(raw, str):
            raw = raw.replace("[", "").replace("]", "").split(",")
        if not isinstance(raw, (list, tuple)):
            raw = [raw]
        indices = []
        for item in raw:
            try:
                index = int(str(item).strip())
            except (TypeError, ValueError):
                continue
            if index >= 0 and index not in indices:
                indices.append(index)
        return indices

    def _saved_webcam_indices(self):
        return self._parse_webcam_indices(
            self._settings.value("webcams", []))

    def _register_saved_webcams(self):
        indices = self._saved_webcam_indices()
        for index in indices:
            try:
                self.hub.register_webcam(index)
            except Exception:
                continue

    def _scan_webcams(self):
        if self._scan_thread is not None and self._scan_thread.isRunning():
            return
        self.btn_scan_webcams.setEnabled(False)
        self.btn_scan_webcams.setText("扫描中…")
        self.webcam_scan_status.setText("正在探测电脑摄像头…")
        thread = WebcamScanThread(self)
        thread.found.connect(self._webcams_found)
        thread.failed.connect(self._webcam_scan_failed)
        thread.finished.connect(self._scan_finished)
        self._scan_thread = thread
        thread.start()

    def _webcams_found(self, results):
        found_indices = []
        registered = []
        for item in results or []:
            try:
                index = int(item[0] if isinstance(item, (list, tuple)) else item)
            except (TypeError, ValueError, IndexError):
                continue
            found_indices.append(index)
        for item in results or []:
            try:
                index = int(item[0] if isinstance(item, (list, tuple)) else item)
            except (TypeError, ValueError, IndexError):
                continue
            resolution = (640, 480)
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                resolution = (int(item[1]), int(item[2]))
            try:
                camera_id = self.hub.register_webcam(index, resolution=resolution)
            except Exception:
                continue
            if camera_id:
                registered.append(camera_id)
        merged = sorted(set(self._saved_webcam_indices()) | set(found_indices))
        self._settings.setValue("webcams", merged)
        self.reload_cameras()
        selected = ""
        if registered:
            visible = [cid for cid in self._assignments[:self._layout_count] if cid]
            if not visible or not any(self._sdk_available_for(cid) for cid in visible):
                selected = registered[0]
                self._camera_changed(0, selected)
        if found_indices:
            if selected:
                label = (self._cameras.get(selected) or {}).get("label") or selected
                self.webcam_scan_status.setText(
                    f"发现 {len(found_indices)} 个电脑摄像头，已选择 {label}，点击“连接”启动")
            else:
                self.webcam_scan_status.setText(
                    f"发现 {len(found_indices)} 个电脑摄像头，请在画面卡中选择后点击“连接”")
        else:
            self.webcam_scan_status.setText("未发现可用电脑摄像头")

    def _webcam_scan_failed(self, message):
        self.webcam_scan_status.setText(f"扫描失败：{message}")

    def _scan_finished(self):
        self.btn_scan_webcams.setEnabled(True)
        self.btn_scan_webcams.setText("扫描电脑摄像头")
        if self._scan_thread is not None:
            self._scan_thread.deleteLater()
            self._scan_thread = None

    def _restore_state(self):
        try:
            layout = int(self._settings.value("layout", 1))
        except (TypeError, ValueError):
            layout = 1
        self._layout_count = layout if layout in (1, 2, 4) else 1
        raw_slots = self._settings.value("slots", [])
        if isinstance(raw_slots, str):
            raw_slots = raw_slots.split(",")
        if not isinstance(raw_slots, (list, tuple)):
            raw_slots = []

        valid = set(self._camera_order)
        assignments = [""] * 4
        for index in range(min(4, len(raw_slots))):
            cid = str(raw_slots[index] or "")
            if cid in valid and cid not in assignments:
                assignments[index] = cid
        if not any(assignments) and self._camera_order:
            assignments[0] = self.default_camera_id()
        for index in range(self._layout_count):
            if not assignments[index]:
                for cid in self._camera_order:
                    if cid not in assignments:
                        assignments[index] = cid
                        break
        self._assignments = assignments
        active = str(self._settings.value("active", "") or "")
        self._active_id = active if active in assignments[:self._layout_count] else (
            next((cid for cid in assignments[:self._layout_count] if cid), ""))
        self._layout_combo_set(self._layout_count)
        self._apply_assignments_to_cards()

    def _layout_combo_set(self, count):
        index = self.layout_combo.findData(count)
        self.layout_combo.blockSignals(True)
        self.layout_combo.setCurrentIndex(max(0, index))
        self.layout_combo.blockSignals(False)

    def _apply_assignments_to_cards(self):
        for index, card in enumerate(self.cards):
            cid = self._assignments[index] if index < self._layout_count else ""
            card.set_assignment(cid, self._cameras.get(cid))
            card.set_active(bool(cid and cid == self._active_id))
        self._emit_active_change()
        self._save_state()

    def _layout_changed(self, _index):
        count = int(self.layout_combo.currentData() or 1)
        if count == self._layout_count:
            return
        old_visible = self._layout_count
        self._layout_count = count
        for index in range(count, old_visible):
            cid = self._assignments[index]
            if cid:
                self.hub.disconnect(cid, owner=self.OWNER)
            self.cards[index].set_frame(None)
        for index in range(count):
            if not self._assignments[index]:
                for cid in self._camera_order:
                    if cid not in self._assignments:
                        self._assignments[index] = cid
                        break
        if self._active_id not in self._assignments[:count]:
            self._active_id = next(
                (cid for cid in self._assignments[:count] if cid), "")
        self._apply_layout(save=True)

    def _apply_layout(self, save=True):
        for card in self.cards:
            self.grid.removeWidget(card)
            card.hide()
        count = self._layout_count
        if count == 1:
            self.grid.addWidget(self.cards[0], 0, 0, 2, 2)
        elif count == 2:
            self.grid.addWidget(self.cards[0], 0, 0, 2, 1)
            self.grid.addWidget(self.cards[1], 0, 1, 2, 1)
        else:
            for index in range(4):
                self.grid.addWidget(self.cards[index], index // 2, index % 2)
        for index in range(4):
            self.cards[index].setVisible(index < count)
        for index in range(count):
            cid = self._assignments[index]
            if self.cards[index].camera_id != cid:
                self.cards[index].set_assignment(cid, self._cameras.get(cid))
        for col in range(2):
            self.grid.setColumnStretch(col, 1 if count > 1 or col == 0 else 0)
        self.grid.setRowStretch(0, 1)
        self.grid.setRowStretch(1, 1 if count == 4 else 0)
        for index in range(count, 4):
            self.cards[index].set_active(False)
        for index in range(count):
            card = self.cards[index]
            card.set_active(bool(card.camera_id and card.camera_id == self._active_id))
        self._layout_combo_set(count)
        self._emit_active_change()
        if save:
            self._save_state()
            self.refresh()

    def _camera_changed(self, index, camera_id):
        old = self._assignments[index]
        if camera_id == old:
            return
        duplicate = next(
            (i for i in range(self._layout_count)
             if i != index and self._assignments[i] == camera_id),
            None,
        )
        if camera_id and duplicate is not None:
            other_old = self._assignments[duplicate]
            if old:
                self.hub.disconnect(old, owner=self.OWNER)
            self.hub.disconnect(camera_id, owner=self.OWNER)
            self._assignments[index] = camera_id
            self._assignments[duplicate] = old if old else ""
            self.cards[index].set_assignment(
                self._assignments[index], self._cameras.get(self._assignments[index]))
            self.cards[duplicate].set_assignment(
                self._assignments[duplicate], self._cameras.get(self._assignments[duplicate]))
        else:
            if old:
                self.hub.disconnect(old, owner=self.OWNER)
            self._assignments[index] = camera_id
            self.cards[index].set_assignment(camera_id, self._cameras.get(camera_id))
        if self._active_id not in self._assignments[:self._layout_count]:
            self._active_id = next(
                (cid for cid in self._assignments[:self._layout_count] if cid), "")
        for i in range(self._layout_count):
            self.cards[i].set_active(self._assignments[i] == self._active_id)
        self._save_state()
        self._emit_active_change()
        self.refresh()

    def _activate_index(self, index):
        if index >= self._layout_count:
            return
        cid = self._assignments[index]
        if cid:
            self.set_active_camera(cid)

    def set_active_camera(self, camera_id):
        if camera_id not in self._assignments[:self._layout_count]:
            return
        self._active_id = camera_id
        for index, card in enumerate(self.cards):
            card.set_active(bool(index < self._layout_count and card.camera_id == camera_id))
        self._save_state()
        self._emit_active_change()
        self.active_frame_ready.emit(camera_id, None, False)
        self.refresh()

    def active_camera_id(self):
        return self._active_id

    def active_camera_label(self):
        info = self._cameras.get(self._active_id) or {}
        return str(info.get("label") or self._active_id or "未选择相机")

    def _emit_active_change(self):
        self.active_camera_changed.emit(
            self._active_id, self.active_camera_label())

    def _sdk_available_for(self, cid):
        info = self._cameras.get(cid) or {}
        if info.get("driver") != "hikvision":
            return True
        return bool(self._sdk["available"])

    def connect_camera(self, index):
        if index >= self._layout_count:
            return
        card = self.cards[index]
        cid = self._assignments[index]
        if not cid:
            return
        if not self._sdk_available_for(cid):
            card.state_label.setText("海康 MVS 未加载")
            return
        card.set_busy(True)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            ok = self.hub.connect(cid, owner=self.OWNER)
        finally:
            QApplication.restoreOverrideCursor()
            card.set_busy(False)
        if ok:
            camera = self.hub.camera_instance(cid)
            card.bind_camera(camera)
            exposure, gain = card.settings_values()
            self._apply_camera_settings(camera, exposure, gain)
        else:
            channel = self._channel_state(cid)
            card.state_label.setText(
                f"连接失败：{channel.get('last_error') or '未知错误'}")
        self.refresh()

    def disconnect_camera(self, index):
        cid = self._assignments[index]
        if not cid:
            return
        disconnected = self.hub.disconnect(cid, owner=self.OWNER)
        self.cards[index].set_frame(None)
        self.cards[index].state_label.setText(
            "已断开" if disconnected else "由其他页面维护，保持连接")
        self.refresh()

    def _apply_settings(self, index, exposure, gain_db):
        if index >= self._layout_count:
            return
        cid = self._assignments[index]
        camera = self.hub.camera_instance(cid) if cid else None
        if camera is not None:
            self._apply_camera_settings(camera, exposure, gain_db)

    @staticmethod
    def _apply_camera_settings(camera, exposure, gain_db):
        apply_fixed = getattr(camera, "apply_fixed_settings", None)
        if callable(apply_fixed):
            try:
                apply_fixed(exposure_us=int(exposure), gain_db=float(gain_db))
                return
            except Exception:
                pass
        set_exposure = getattr(camera, "set_exposure", None)
        set_gain = getattr(camera, "set_gain", None)
        if callable(set_exposure):
            try:
                set_exposure(int(exposure))
            except Exception:
                pass
        if callable(set_gain):
            try:
                set_gain(float(gain_db))
            except Exception:
                pass

    def _channel_state(self, cid):
        try:
            return self.hub.channel_state(cid)
        except (KeyError, ValueError):
            return {}

    def refresh(self):
        frame_for_active = None
        connected_for_active = False
        for index in range(self._layout_count):
            cid = self._assignments[index]
            card = self.cards[index]
            if not cid:
                card.update_channel({}, self._sdk["available"])
                card.set_frame(None)
                continue
            channel = self._channel_state(cid)
            card.update_channel(channel, self._sdk["available"])
            frame = None
            if channel.get("connected") or channel.get("has_image"):
                frame = self.hub.get_frame(cid)
            card.set_frame(frame)
            if cid == self._active_id:
                frame_for_active = frame
                connected_for_active = bool(channel.get("connected"))
        self.active_frame_ready.emit(
            self._active_id, frame_for_active, connected_for_active)

    def set_active(self, active):
        self._active = bool(active)
        if active:
            self.timer.start()
            self.refresh()
        else:
            self.timer.stop()

    def stop(self):
        self.timer.stop()
        if self._scan_thread is not None and self._scan_thread.isRunning():
            self._scan_thread.wait(15000)

    def shutdown(self):
        self.stop()
        self.hub.disconnect_owned(self.OWNER)

    def _save_state(self):
        self._settings.setValue("layout", self._layout_count)
        self._settings.setValue("slots", list(self._assignments))
        self._settings.setValue("active", self._active_id)

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)
