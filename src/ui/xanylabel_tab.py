# -*- coding: utf-8 -*-
"""X-AnyLabeling 启动与标注结果转换页面。"""

import os
import subprocess
import time

from PyQt5.QtCore import QSettings, QTimer, QUrl, Qt, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from config import DATASET_DIR, DATA_ROOT, OUTPUT_DIR
from src.data.import_dataset import import_dataset, plan_import
from src.data.xml_to_xjson import convert_directory as convert_xml_to_json
from src.data.xjson_to_voc import convert_directory
from src.ui import native_embed
from src.ui.process_runner import launch_gui
from src.ui.xanylabeling import (
    default_executable,
    list_onnx_models,
    prepare_launch,
)


class _EmbedHost(QWidget):
    resized = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("nativeEmbedHost")
        self.setAttribute(Qt.WA_NativeWindow, True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(240)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()


class XAnyLabelTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc = None
        self._log_handle = None
        self._profile_dir = ""
        self._log_path = ""
        self._custom_model = ""
        self._embed_hwnd = 0
        self._embed_deadline = 0.0
        self._embed_waiting = False
        self._embed_failed_logged = False
        self._embedded_mode = False
        self._setup_expanded = False
        self._settings = QSettings("GeYolo", "XAnyLabeling")
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._poll_process)
        self._setup_ui()
        saved_executable = self._settings.value("executable", "")
        self.exe_edit.setText(saved_executable or default_executable())
        saved_model = self._settings.value("model", "")
        in_project = str(saved_model or "").startswith(
            os.path.abspath(DATA_ROOT) + os.sep)
        if saved_model and in_project and os.path.isfile(saved_model):
            self._custom_model = os.path.abspath(saved_model)
        self._refresh_models()
        supported = native_embed.is_supported()
        wanted = bool(self._settings.value("embed", True, type=bool))
        self.embed_check.blockSignals(True)
        self.embed_check.setChecked(bool(supported and wanted))
        self.embed_check.blockSignals(False)
        self.embed_check.setEnabled(supported)
        if not supported:
            self.embed_check.setToolTip("原生窗口嵌入仅支持 Windows")
            self._set_embed_message("当前系统不支持原生窗口嵌入；X 将作为独立窗口运行。")

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(5)

        launch_box = QGroupBox("X-AnyLabeling（独立 AI 标注工具）")
        launch_layout = QVBoxLayout(launch_box)
        intro = QLabel(
            "从工作台打开 X-AnyLabeling，自动带入采集图片和固定类别。"
            "有 ONNX 时可预标注；没有模型也可以纯手工标注。"
        )
        intro.setWordWrap(True)
        launch_layout.addWidget(intro)

        exe_row = QHBoxLayout()
        exe_row.addWidget(QLabel("程序:"))
        self.exe_edit = QLineEdit()
        self.exe_edit.setPlaceholderText("anylabeling.exe 路径")
        exe_row.addWidget(self.exe_edit, 1)
        self.btn_browse_exe = QPushButton("选择程序")
        self.btn_browse_exe.clicked.connect(self._browse_executable)
        exe_row.addWidget(self.btn_browse_exe)
        launch_layout.addLayout(exe_row)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("预标注模型:"))
        self.model_combo = QComboBox()
        model_row.addWidget(self.model_combo, 1)
        self.btn_browse_model = QPushButton("选择 ONNX…")
        self.btn_browse_model.clicked.connect(self._browse_model)
        model_row.addWidget(self.btn_browse_model)
        self.btn_refresh_models = QPushButton("刷新")
        self.btn_refresh_models.clicked.connect(self._refresh_models)
        model_row.addWidget(self.btn_refresh_models)
        launch_layout.addLayout(model_row)

        button_row = QHBoxLayout()
        self.btn_start = QPushButton("启动 X-AnyLabeling")
        self.btn_start.clicked.connect(self.start_xanylabeling)
        button_row.addWidget(self.btn_start)
        self.btn_open_annotations = QPushButton("打开标注目录")
        self.btn_open_annotations.clicked.connect(
            lambda: self._open_dir(os.path.join(DATASET_DIR,
                                                "labels_xanylabel")))
        button_row.addWidget(self.btn_open_annotations)
        self.btn_open_profile = QPushButton("打开工具配置")
        self.btn_open_profile.clicked.connect(
            lambda: self._open_dir(self._profile_dir))
        self.btn_open_profile.setEnabled(False)
        button_row.addWidget(self.btn_open_profile)
        self.btn_open_log = QPushButton("打开日志")
        self.btn_open_log.clicked.connect(self._open_log)
        button_row.addWidget(self.btn_open_log)
        button_row.addStretch(1)
        launch_layout.addLayout(button_row)

        self.status_label = QLabel("就绪")
        self.status_label.setWordWrap(True)
        launch_layout.addWidget(self.status_label)
        self.launch_hint = QLabel(
            "启动后：有模型时在 X 中打开 Auto Labeling，选择 "
            "“(User) GeYolo … YOLO ONNX”运行推理；选“不使用模型”时，"
            "可在 Auto Labeling 里改用 X 内置 YOLOv8（COCO 等）自动标注，"
            "首次使用会联网下载。Ctrl+S 保存到 dataset/labels_xanylabel。"
        )
        self.launch_hint.setWordWrap(True)
        launch_layout.addWidget(self.launch_hint)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(90)
        launch_layout.addWidget(self.log)
        self.launch_box = launch_box
        root.addWidget(launch_box)

        embed_box = QWidget()
        embed_layout = QVBoxLayout(embed_box)
        embed_layout.setContentsMargins(0, 0, 0, 0)
        embed_layout.setSpacing(4)
        embed_bar = QHBoxLayout()
        embed_bar.setContentsMargins(0, 0, 0, 0)
        self.embed_check = QCheckBox("嵌入到工作台（实验性）")
        self.embed_check.toggled.connect(self._embed_toggled)
        embed_bar.addWidget(self.embed_check)
        self.btn_import_dataset = QPushButton("导入数据集")
        self.btn_import_dataset.setToolTip(
            "把外部数据集的图片/标注复制到当前项目 dataset/；"
            "只复制不删除，同名跳过")
        self.btn_import_dataset.clicked.connect(self._import_dataset)
        embed_bar.addWidget(self.btn_import_dataset)
        embed_bar.addStretch(1)
        self.ignore_unknown_check = QCheckBox("忽略未知类别")
        self.ignore_unknown_check.setToolTip(
            "COCO 等内置模型预标注时，跳过不在 dataset.yaml 里的类别")
        embed_bar.addWidget(self.ignore_unknown_check)
        self.overwrite_check = QCheckBox("覆盖同名")
        embed_bar.addWidget(self.overwrite_check)
        self.btn_convert_quick = QPushButton("转换 VOC")
        self.btn_convert_quick.clicked.connect(self._convert_annotations)
        embed_bar.addWidget(self.btn_convert_quick)
        self.btn_xml_to_json = QPushButton("XML→X JSON")
        self.btn_xml_to_json.setToolTip(
            "把 labelImg 的 VOC XML 转回 X-AnyLabeling JSON，便于在 X 里继续编辑")
        self.btn_xml_to_json.clicked.connect(self._xml_to_xjson)
        embed_bar.addWidget(self.btn_xml_to_json)
        self.btn_open_ann_quick = QPushButton("标注目录")
        self.btn_open_ann_quick.clicked.connect(
            lambda: self._open_dir(os.path.join(DATASET_DIR,
                                                "labels_xanylabel")))
        embed_bar.addWidget(self.btn_open_ann_quick)
        self.btn_toggle_setup = QPushButton("配置")
        self.btn_toggle_setup.clicked.connect(self._toggle_setup)
        self.btn_toggle_setup.hide()
        embed_bar.addWidget(self.btn_toggle_setup)
        self.btn_embed_retry = QPushButton("嵌入窗口")
        self.btn_embed_retry.setEnabled(False)
        self.btn_embed_retry.clicked.connect(self._retry_embed)
        embed_bar.addWidget(self.btn_embed_retry)
        self.btn_detach = QPushButton("分离窗口")
        self.btn_detach.setEnabled(False)
        self.btn_detach.clicked.connect(self._detach_embedded)
        embed_bar.addWidget(self.btn_detach)
        embed_layout.addLayout(embed_bar)

        self.embed_stack = QStackedWidget()
        self.embed_placeholder = QLabel(
            "启动 X-AnyLabeling 后，界面将在这里嵌入显示。")
        self.embed_placeholder.setAlignment(Qt.AlignCenter)
        self.embed_placeholder.setWordWrap(True)
        self.embed_placeholder.setObjectName("embedPlaceholder")
        self.embed_host = _EmbedHost()
        self.embed_host.resized.connect(self._resize_embedded)
        self.embed_stack.addWidget(self.embed_placeholder)
        self.embed_stack.addWidget(self.embed_host)
        embed_layout.addWidget(self.embed_stack, 1)
        self.embed_box = embed_box
        root.addWidget(embed_box, 1)

    def _refresh_models(self):
        current = self.model_combo.currentData()
        self.model_combo.clear()
        self.model_combo.addItem("不使用模型（纯手工标注）", None)
        for path in list_onnx_models():
            self.model_combo.addItem(os.path.relpath(path, DATA_ROOT), path)
        if self._custom_model and os.path.isfile(self._custom_model):
            index = self.model_combo.findData(self._custom_model)
            if index < 0:
                self.model_combo.addItem(
                    f"自定义: {os.path.basename(self._custom_model)}",
                    self._custom_model,
                )
        for index in range(self.model_combo.count()):
            if self.model_combo.itemData(index) == current:
                self.model_combo.setCurrentIndex(index)
                return
        if current is None:
            self.model_combo.setCurrentIndex(0)

    def _browse_executable(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 X-AnyLabeling",
            self.exe_edit.text().strip(),
            "X-AnyLabeling (anylabeling.exe);;所有文件 (*)",
        )
        if path:
            self.exe_edit.setText(path)
            self._append_log(f"已选择程序: {path}\n")

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 ONNX 预标注模型",
            os.path.join(DATA_ROOT, "weights"),
            "ONNX 模型 (*.onnx);;所有文件 (*)",
        )
        if not path:
            return
        self._custom_model = os.path.abspath(path)
        self._settings.setValue("model", self._custom_model)
        self._refresh_models()
        index = self.model_combo.findData(self._custom_model)
        if index >= 0:
            self.model_combo.setCurrentIndex(index)
        self._append_log(f"已选择模型: {path}\n")

    def _remember_executable(self, path):
        self._settings.setValue("executable", path)

    def start_xanylabeling(self):
        if self._proc is not None and self._proc.poll() is None:
            QMessageBox.information(
                self, "已启动", "X-AnyLabeling 已在运行，请切换到已打开的窗口。")
            return
        executable = self.exe_edit.text().strip()
        model_path = self.model_combo.currentData()
        if not executable:
            QMessageBox.warning(self, "缺少程序", "请选择 anylabeling.exe。")
            return
        try:
            config = prepare_launch(executable, model_path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "启动失败", str(exc))
            return

        self._remember_executable(executable)
        self._profile_dir = config.profile_dir
        self._log_path = config.log_path
        self.btn_open_profile.setEnabled(True)
        self._embed_hwnd = 0
        self._embed_failed_logged = False
        self.btn_detach.setEnabled(False)
        self.btn_embed_retry.setEnabled(False)
        self._embed_waiting = bool(
            self.embed_check.isChecked() and native_embed.is_supported())
        self._set_embedded_layout(False)
        if self._embed_waiting:
            self._embed_deadline = time.monotonic() + 60.0
            self._set_embed_message("正在等待 X-AnyLabeling 窗口…")
            self._append_log("将在 X 窗口出现后尝试嵌入工作台。\n")
        else:
            self._set_embed_message("X-AnyLabeling 正在独立窗口中运行。")
        self._log_handle = open(config.log_path, "a", encoding="utf-8")
        try:
            self._proc = launch_gui(
                config.args,
                cwd=DATA_ROOT,
                env=config.env,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            self._embed_waiting = False
            self._set_embed_message("启动失败。")
            self._log_handle.close()
            self._log_handle = None
            QMessageBox.critical(self, "启动失败", str(exc))
            return
        self._append_log(
            f"已启动 X-AnyLabeling\n模式: {config.display_name}\n"
            f"配置: {config.profile_dir}\n日志: {config.log_path}\n"
        )
        self.status_label.setText("X-AnyLabeling 运行中")
        self._timer.start()

    def _poll_process(self):
        if self._proc is None:
            self._timer.stop()
            return
        code = self._proc.poll()
        if code is None:
            self._try_embed()
            self.btn_embed_retry.setEnabled(not self._embed_hwnd)
            return
        self._timer.stop()
        self._proc = None
        self._embed_waiting = False
        self._embed_hwnd = 0
        self.btn_detach.setEnabled(False)
        self.btn_embed_retry.setEnabled(False)
        self._set_embed_message("X-AnyLabeling 已退出。")
        self._set_embedded_layout(False)
        self._close_log()
        self._append_log(f"X-AnyLabeling 已退出，退出码 {code}\n")
        self.status_label.setText(f"X-AnyLabeling 已退出（{code}）")
        if code != 0:
            QMessageBox.warning(
                self, "工具退出", f"X-AnyLabeling 退出码为 {code}，请查看日志。")

    def _try_embed(self):
        if (not self._embed_waiting or self._embed_hwnd
                or self._proc is None):
            return
        if time.monotonic() > self._embed_deadline:
            self._embed_waiting = False
            if not self._embed_failed_logged:
                self._embed_failed_logged = True
                self._append_log("未找到 X-AnyLabeling 主窗口，已回退为独立窗口。\n")
            self._set_embed_message(
                "暂未嵌入，X-AnyLabeling 正在独立窗口中运行。可点击“嵌入窗口”重试。")
            self._set_embedded_layout(False)
            self.btn_embed_retry.setEnabled(True)
            return
        hwnd = native_embed.find_main_window(self._proc.pid)
        if not hwnd:
            return
        self.embed_stack.setCurrentWidget(self.embed_host)
        container = int(self.embed_host.winId())
        ok, error = native_embed.embed(hwnd, container)
        if not ok:
            self._embed_waiting = False
            self._embed_failed_logged = True
            self._append_log(f"窗口嵌入失败：{error}；已保留独立窗口。\n")
            self._set_embed_message(
                f"嵌入失败：{error}\n已回退为独立窗口。")
            self._set_embedded_layout(False)
            self.btn_embed_retry.setEnabled(True)
            return
        self._embed_hwnd = int(hwnd)
        self._embed_waiting = False
        self.btn_detach.setEnabled(True)
        self.btn_embed_retry.setEnabled(False)
        self._set_embedded_layout(True)
        window = self.window()
        if window is not self and not window.isMaximized():
            window.showMaximized()
        self.status_label.setText("X-AnyLabeling 运行中（已嵌入）")
        self._append_log("X-AnyLabeling 已嵌入工作台。\n")
        QTimer.singleShot(100, self._resize_embedded)
        QTimer.singleShot(350, self._resize_embedded)

    def _resize_embedded(self):
        if not self._embed_hwnd or not native_embed.is_alive(self._embed_hwnd):
            return
        size = self.embed_host.size()
        native_embed.resize(
            self._embed_hwnd, size.width(), size.height(),
            self.embed_host.devicePixelRatioF())

    def _detach_embedded(self):
        if not self._embed_hwnd:
            return
        native_embed.detach(self._embed_hwnd)
        self._embed_hwnd = 0
        self.btn_detach.setEnabled(False)
        self.btn_embed_retry.setEnabled(True)
        self._set_embed_message("X-AnyLabeling 已分离为独立窗口。")
        self._set_embedded_layout(False)
        self.status_label.setText("X-AnyLabeling 运行中（独立窗口）")
        self._append_log("X-AnyLabeling 已分离为独立窗口。\n")

    def _retry_embed(self):
        if self._proc is None or self._proc.poll() is not None:
            self.btn_embed_retry.setEnabled(False)
            return
        self._embed_waiting = True
        self._embed_failed_logged = False
        self._embed_deadline = time.monotonic() + 15.0
        self._set_embed_message("正在等待 X-AnyLabeling 窗口…")
        self.btn_embed_retry.setEnabled(False)
        self._try_embed()

    def _embed_toggled(self, checked):
        self._settings.setValue("embed", bool(checked))
        if checked:
            self._retry_embed()
        elif self._embed_hwnd:
            self._detach_embedded()

    def _set_embed_message(self, text):
        self.embed_placeholder.setText(text)
        self.embed_stack.setCurrentWidget(self.embed_placeholder)

    def _set_embedded_layout(self, embedded):
        self._embedded_mode = bool(embedded)
        if not embedded:
            self._setup_expanded = False
        self.log.setVisible(not embedded)
        self.launch_hint.setVisible(not embedded)
        self._apply_setup_visibility()

    def _apply_setup_visibility(self):
        show_setup = (not self._embedded_mode) or self._setup_expanded
        self.launch_box.setVisible(show_setup)
        self.btn_toggle_setup.setVisible(self._embedded_mode)
        self.btn_toggle_setup.setText(
            "收起配置" if self._setup_expanded else "配置")

    def _toggle_setup(self):
        if not self._embedded_mode:
            return
        self._setup_expanded = not self._setup_expanded
        self._apply_setup_visibility()
        QTimer.singleShot(0, self._resize_embedded)

    def _import_dataset(self):
        source = QFileDialog.getExistingDirectory(
            self, "选择数据集文件夹", DATA_ROOT)
        if not source:
            return
        images, xmls, jsons, txts = plan_import(source)
        if not any((images, xmls, jsons, txts)):
            QMessageBox.information(
                self, "没有可导入文件",
                "该文件夹里没有找到图片或标注文件。\n"
                "支持 <目录>/images + <目录>/labels 或图片/标注同目录。")
            return
        text = (
            f"图片 {len(images)}，VOC XML {len(xmls)}，"
            f"X JSON {len(jsons)}，YOLO TXT {len(txts)}\n\n"
            "复制到当前项目 dataset/，同名文件跳过，源文件不删除。继续？")
        if QMessageBox.question(self, "导入数据集", text) != QMessageBox.Yes:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = import_dataset(source, DATASET_DIR)
        finally:
            QApplication.restoreOverrideCursor()
        self._append_log(result.summary() + "\n")
        QMessageBox.information(
            self, "导入完成",
            result.summary() + "\n\nX 若已打开，请重启或刷新文件列表。")

    def _xml_to_xjson(self):
        try:
            result = convert_xml_to_json(
                overwrite=self.overwrite_check.isChecked())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "转换失败", str(exc))
            return
        self._append_log(result.summary() + "\n")
        for error in result.errors:
            self._append_log(f"[错误] {error}\n")
        if not result.ok:
            details = "\n".join(result.errors[:8])
            QMessageBox.critical(
                self, "转换失败", "未写入任何 JSON，请修正以下问题:\n" + details)
            return
        QMessageBox.information(
            self, "转换完成",
            result.summary() + "\n\nX 若已打开，重启或刷新后可在原图上继续编辑。")

    def _convert_annotations(self):
        try:
            result = convert_directory(
                overwrite=self.overwrite_check.isChecked(),
                ignore_unknown=self.ignore_unknown_check.isChecked())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "转换失败", str(exc))
            return
        self._append_log(result.summary() + "\n")
        for error in result.errors:
            self._append_log(f"[错误] {error}\n")
        if not result.ok:
            details = "\n".join(result.errors[:8])
            QMessageBox.critical(
                self, "转换失败", "未写入任何 XML，请修正以下问题:\n" + details)
            return
        QMessageBox.information(
            self,
            "转换完成",
            result.summary() + "\n\n请到“YOLO 训练”页点击“整理数据集”。",
        )

    def _append_log(self, text):
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.moveCursor(QTextCursor.End)

    def _open_dir(self, path):
        if not path:
            QMessageBox.information(self, "尚未生成", "请先启动一次 X-AnyLabeling。")
            return
        os.makedirs(path, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _open_log(self):
        path = self._log_path or os.path.join(
            OUTPUT_DIR, "xanylabeling", "xanylabeling.log")
        if not os.path.isfile(path):
            QMessageBox.information(self, "尚无日志", "请先启动一次 X-AnyLabeling。")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _close_log(self):
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def shutdown(self):
        self._timer.stop()
        self._embed_waiting = False
        if self._embed_hwnd:
            native_embed.detach(self._embed_hwnd)
            self._embed_hwnd = 0
        self._close_log()

    def stop_process(self):
        """停止 X-AnyLabeling 进程（Windows 下连同其 python 子进程）。"""
        proc = self._proc
        self._proc = None
        self._timer.stop()
        self._embed_waiting = False
        if self._embed_hwnd:
            native_embed.detach(self._embed_hwnd)
            self._embed_hwnd = 0
        self._close_log()
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                proc.terminate()
            proc.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except OSError:
                pass
        self.status_label.setText("X-AnyLabeling 已停止")
        self._append_log("已停止 X-AnyLabeling\n")
