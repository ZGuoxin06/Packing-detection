# -*- coding: utf-8 -*-
"""X-AnyLabeling 启动与标注结果转换页面。"""

import os
import subprocess

from PyQt5.QtCore import QSettings, QTimer, QUrl
from PyQt5.QtGui import QDesktopServices, QTextCursor
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from config import PROJECT_ROOT
from src.data.xjson_to_voc import convert_directory
from src.ui.process_runner import launch_gui
from src.ui.xanylabeling import (
    default_executable,
    list_onnx_models,
    prepare_launch,
)


class XAnyLabelTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc = None
        self._log_handle = None
        self._profile_dir = ""
        self._custom_model = ""
        self._settings = QSettings("GeYolo", "XAnyLabeling")
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._poll_process)
        self._setup_ui()
        saved_executable = self._settings.value("executable", "")
        self.exe_edit.setText(saved_executable or default_executable())
        saved_model = self._settings.value("model", "")
        if saved_model and os.path.isfile(saved_model):
            self._custom_model = os.path.abspath(saved_model)
        self._refresh_models()

    def _setup_ui(self):
        root = QVBoxLayout(self)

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
            lambda: self._open_dir(os.path.join(PROJECT_ROOT, "dataset",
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
        hint = QLabel(
            "启动后：有模型时在 X 中打开 Auto Labeling，选择 "
            "“(User) GeYolo … YOLO ONNX”运行推理；无模型时直接手工画框。"
            "Ctrl+S 保存到 dataset/labels_xanylabel。"
        )
        hint.setWordWrap(True)
        launch_layout.addWidget(hint)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(150)
        launch_layout.addWidget(self.log)
        root.addWidget(launch_box)

        convert_box = QGroupBox("标注结果转入训练集")
        convert_layout = QVBoxLayout(convert_box)
        convert_hint = QLabel(
            "X 标注保存在 dataset/labels_xanylabel/*.json。转换为 VOC 后写入 "
            "dataset/labels/*.xml，再到“YOLO 训练”页点击“整理数据集”。"
        )
        convert_hint.setWordWrap(True)
        convert_layout.addWidget(convert_hint)
        convert_row = QHBoxLayout()
        self.btn_convert = QPushButton("转换 X 标注为 VOC")
        self.btn_convert.clicked.connect(self._convert_annotations)
        convert_row.addWidget(self.btn_convert)
        self.overwrite_check = QCheckBox("覆盖已有同名 XML")
        convert_row.addWidget(self.overwrite_check)
        convert_row.addStretch(1)
        convert_layout.addLayout(convert_row)
        root.addWidget(convert_box)
        root.addStretch(1)

    def _refresh_models(self):
        current = self.model_combo.currentData()
        self.model_combo.clear()
        self.model_combo.addItem("不使用模型（纯手工标注）", None)
        for path in list_onnx_models():
            self.model_combo.addItem(os.path.relpath(path, PROJECT_ROOT), path)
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
            os.path.join(PROJECT_ROOT, "weights"),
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
        self.btn_open_profile.setEnabled(True)
        self._log_handle = open(config.log_path, "a", encoding="utf-8")
        try:
            self._proc = launch_gui(
                config.args,
                cwd=PROJECT_ROOT,
                env=config.env,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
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
            return
        self._timer.stop()
        self._proc = None
        self._close_log()
        self._append_log(f"X-AnyLabeling 已退出，退出码 {code}\n")
        self.status_label.setText(f"X-AnyLabeling 已退出（{code}）")
        if code != 0:
            QMessageBox.warning(
                self, "工具退出", f"X-AnyLabeling 退出码为 {code}，请查看日志。")

    def _convert_annotations(self):
        try:
            result = convert_directory(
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
        path = os.path.join(PROJECT_ROOT, "output", "xanylabeling",
                            "xanylabeling.log")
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
        self._close_log()
