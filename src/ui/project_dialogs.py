# -*- coding: utf-8 -*-
"""项目对话框：新建 / 打开已有项目 / 保存（元数据 + 类别表）。"""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QVBoxLayout,
)

from config import load_class_names
from src import project_manager
from src.project_manager import ProjectError


class NewProjectDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("新建项目")
        self.setMinimumWidth(420)
        form = QFormLayout(self)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("字母/数字/下划线/短横线，如 car_demo")
        form.addRow("项目名:", self.name_edit)

        self.desc_edit = QLineEdit()
        form.addRow("备注:", self.desc_edit)

        self.template_combo = QComboBox()
        try:
            self._copy_classes = load_class_names()
        except (OSError, ValueError):
            self._copy_classes = []
        if self._copy_classes:
            self.template_combo.addItem(
                f"复制当前项目类别表（{len(self._copy_classes)} 类）", "copy")
        self.template_combo.addItem("COCO-car 模板（car）", "car")
        self.template_combo.addItem("自定义类别（逗号分隔）", "custom")
        form.addRow("类别模板:", self.template_combo)

        self.classes_edit = QLineEdit()
        self.classes_edit.setPlaceholderText("如 car, bus, truck")
        form.addRow("自定义类别:", self.classes_edit)

        self.switch_check = QCheckBox("创建后切换为当前项目（需重启）")
        self.switch_check.setChecked(True)
        form.addRow("", self.switch_check)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        self.template_combo.currentIndexChanged.connect(
            self._on_template_changed)
        self._on_template_changed()

    def _on_template_changed(self):
        self.classes_edit.setEnabled(
            self.template_combo.currentData() == "custom")

    def classes(self):
        kind = self.template_combo.currentData()
        if kind == "copy":
            return list(self._copy_classes)
        if kind == "car":
            return ["car"]
        text = self.classes_edit.text().replace("，", ",")
        return [item.strip() for item in text.split(",") if item.strip()]

    def name(self):
        return self.name_edit.text().strip()

    def description(self):
        return self.desc_edit.text().strip()

    def switch_now(self):
        return self.switch_check.isChecked()


class OpenProjectDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("打开项目")
        self.resize(520, 360)
        self._projects = project_manager.list_projects()
        lay = QVBoxLayout(self)
        if not self._projects:
            lay.addWidget(QLabel("还没有项目。先点「新建项目」。"))
        else:
            self.list = QListWidget()
            for item in self._projects:
                entry = QListWidgetItem(
                    f"{item['name']} — {len(item['classes'])} 类 — "
                    f"{item['created_at'] or '-'}")
                entry.setData(Qt.UserRole, item["name"])
                self.list.addItem(entry)
            self.list.setCurrentRow(0)
            self.list.itemDoubleClicked.connect(lambda _item: self.accept())
            lay.addWidget(self.list)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Open | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        if not self._projects:
            buttons.button(QDialogButtonBox.Open).setEnabled(False)
        lay.addWidget(buttons)

    def selected_name(self):
        if not self._projects or not hasattr(self, "list"):
            return None
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item else None


class ProjectSettingsDialog(QDialog):
    def __init__(self, project_name, description, classes, parent=None):
        super().__init__(parent)
        title = f"保存项目 — {project_name}" if project_name else "保存项目（旧布局）"
        self.setWindowTitle(title)
        self.resize(520, 430)
        self._classes = list(classes)
        lay = QVBoxLayout(self)

        form = QFormLayout()
        form.addRow("项目:", QLabel(project_name or "旧布局（仓库根 dataset/）"))
        self.desc_edit = QLineEdit(description or "")
        form.addRow("备注:", self.desc_edit)
        lay.addLayout(form)

        lay.addWidget(QLabel("类别表（每行一个；新增类别只能追加在末尾）："))
        self.classes_edit = QPlainTextEdit("\n".join(classes))
        lay.addWidget(self.classes_edit, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _accept(self):
        text = self.classes_edit.toPlainText().replace("，", ",")
        classes = []
        for line in text.splitlines():
            classes.extend(item.strip() for item in line.split(",")
                           if item.strip())
        try:
            self._classes = project_manager.clean_classes(classes)
        except ProjectError as exc:
            QMessageBox.warning(self, "类别表无效", str(exc))
            return
        self.accept()

    def description(self):
        return self.desc_edit.text().strip()

    def classes(self):
        return list(self._classes)
