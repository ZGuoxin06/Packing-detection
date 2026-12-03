# -*- coding: utf-8 -*-
"""主窗口：把相机预览、标定、采集、标注整理、训练整合为多标签页。"""

import os
import sys
import traceback

from PyQt5.QtCore import QProcess
from PyQt5.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel,
                             QMainWindow, QMessageBox, QPushButton,
                             QTabWidget, QVBoxLayout, QWidget)

from config import (DATASET_DIR, DATASET_YAML, OUTPUT_DIR, PROJECT_ROOT,
                    active_project_name, current_project_name, data_scope,
                    load_class_names)
from src import project_manager
from src.cameras import RealSenseCamera, create_camera
from src.cameras.camera_hub import CameraHub
from src.project_manager import ProjectError
from src.ui.camera_tabs import CameraWorkspace
from src.ui.process_runner import PROJECT_ROOT_ENV
from src.ui.project_dialogs import (NewProjectDialog, OpenProjectDialog,
                                    ProjectSettingsDialog)
from src.ui.workflow_tabs import CalibrationTab, TrainTab
from src.ui.xanylabel_tab import XAnyLabelTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        name = current_project_name()
        suffix = f" — 项目: {name}" if name else " — 旧布局"
        self.setWindowTitle("GeYolo 视觉采集与训练工作台" + suffix)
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
        self.workspace = CameraWorkspace(self.camera_hub)
        self.camera_tab = self.workspace.camera_tab
        self.collect_tab = self.workspace.collect_tab
        self.calib_tab = CalibrationTab(
            camera_hub=self.camera_hub, project_root=PROJECT_ROOT, parent=self)
        self.train_tab = TrainTab(self.hik, camera_hub=self.camera_hub)
        self.labelimg_tab = self._create_labelimg_tab()
        self.xanylabel_tab = XAnyLabelTab()

        self.tabs.addTab(self.workspace, "相机与采集")
        self.tabs.addTab(self.calib_tab, "标定")
        if self.labelimg_tab is not None:
            self.tabs.addTab(self.labelimg_tab, "标注")
        self.tabs.addTab(self.xanylabel_tab, "AI 标注")
        self.tabs.addTab(self.train_tab, "YOLO 训练")

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 4, 6, 6)
        bar = QHBoxLayout()
        self.btn_new_project = QPushButton("新建项目")
        self.btn_open_project = QPushButton("打开项目")
        self.btn_save_project = QPushButton("保存项目")
        for button in (self.btn_new_project, self.btn_open_project,
                       self.btn_save_project):
            bar.addWidget(button)
        bar.addStretch(1)
        outer.addLayout(bar)
        outer.addWidget(self.tabs, 1)
        self.btn_new_project.clicked.connect(self._new_project)
        self.btn_open_project.clicked.connect(self._open_project)
        self.btn_save_project.clicked.connect(self._save_project)

        self.tabs.currentChanged.connect(self._on_tab_changed)
        self._on_tab_changed(0)

        self.setCentralWidget(central)

    def _create_labelimg_tab(self):
        try:
            # 打包后 PROJECT_ROOT 指向 exe 目录，labelImg 模块已内置进 exe
            lidir = os.path.join(PROJECT_ROOT, "tools", "labelImg")
            if lidir not in sys.path:
                sys.path.insert(0, lidir)
            from labelImg import MainWindow
            img_dir = os.path.join(DATASET_DIR, "images")
            os.makedirs(img_dir, exist_ok=True)
            return MainWindow(
                img_dir,                                   # 传目录 → 自动导入图片
                default_prefdef_class_file=self._labelimg_class_file(),
                default_save_dir=os.path.join(DATASET_DIR, "labels"),
                embedded=True,
            )
        except Exception as exc:
            print(f"[UI] labelImg 嵌入失败，用独立启动代替: {exc}")
            traceback.print_exc()
            return None

    def _labelimg_class_file(self):
        """从当前项目 dataset.yaml 生成 labelImg 类别表；失败时用随包副本。"""
        lidir = os.path.join(PROJECT_ROOT, "tools", "labelImg")
        fallback = os.path.join(lidir, "data", "predefined_classes.txt")
        try:
            classes = load_class_names()
        except (OSError, ValueError):
            return fallback
        out_dir = os.path.join(OUTPUT_DIR, "labelimg", data_scope())
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "predefined_classes.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(classes) + "\n")
        return path

    def _on_tab_changed(self, index):
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if hasattr(w, "set_active"):
                w.set_active(i == index)

    def _new_project(self):
        dialog = NewProjectDialog(self)
        if dialog.exec_() != QDialog.Accepted:
            return
        if dialog.switch_now() and not self._confirm_stop_jobs():
            return
        try:
            project_manager.create_project(
                dialog.name(), dialog.classes(), dialog.description())
            if dialog.switch_now():
                project_manager.set_active(dialog.name())
                self._prompt_restart()
            else:
                QMessageBox.information(self, "已创建",
                                        f"项目 {dialog.name()} 已创建，可从「打开项目」切换。")
        except (ProjectError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "新建失败", str(exc))

    def _open_project(self):
        dialog = OpenProjectDialog(self)
        if dialog.exec_() != QDialog.Accepted:
            return
        name = dialog.selected_name()
        if not name or name == active_project_name():
            return
        if not self._confirm_stop_jobs():
            return
        try:
            project_manager.set_active(name)
        except (ProjectError, OSError) as exc:
            QMessageBox.critical(self, "打开失败", str(exc))
            return
        self._prompt_restart()

    def _save_project(self):
        active = active_project_name()
        try:
            old_classes = load_class_names()
        except (OSError, ValueError):
            old_classes = []
        description = ""
        if active:
            try:
                description = project_manager.project_info(active)["description"]
            except ProjectError:
                description = ""
        dialog = ProjectSettingsDialog(active, description, old_classes, self)
        if dialog.exec_() != QDialog.Accepted:
            return
        new_classes = dialog.classes()
        if old_classes and new_classes[:len(old_classes)] != old_classes:
            reply = QMessageBox.warning(
                self, "类别顺序已改变",
                "已有类别只有在末尾追加才安全。当前修改会改变或删除已有类别，"
                "已有标注的类别索引会错位。仍要保存吗？",
                QMessageBox.Save | QMessageBox.Cancel, QMessageBox.Cancel)
            if reply != QMessageBox.Save:
                return
        try:
            if active:
                project_manager.update_project(
                    active, description=dialog.description(),
                    classes=new_classes)
            else:
                project_manager.write_dataset_yaml(DATASET_YAML, new_classes)
        except (ProjectError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            return
        QMessageBox.information(
            self, "已保存",
            "项目元数据与类别表已保存。类别变化需重启工作台才会应用到"
            "labelImg / AI 标注 / 训练页。")

    def _confirm_stop_jobs(self):
        jobs = self.running_jobs()
        if not jobs:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("有任务在运行")
        box.setIcon(QMessageBox.Warning)
        box.setText(
            "以下任务正在运行：\n\n"
            + "\n".join(f"· {item}" for item in jobs)
            + "\n\n切换/重启会先停止这些任务。是否继续？")
        stop = box.addButton("停止任务并继续", QMessageBox.AcceptRole)
        box.addButton("取消", QMessageBox.RejectRole)
        box.exec_()
        if box.clickedButton() is not stop:
            return False
        self.stop_running_jobs()
        return True

    def _prompt_restart(self):
        box = QMessageBox(self)
        box.setWindowTitle("需要重启")
        box.setText("项目设置已改变。重启工作台后生效。")
        restart = box.addButton("立即重启", QMessageBox.AcceptRole)
        box.addButton("稍后手动重启", QMessageBox.RejectRole)
        box.exec_()
        if box.clickedButton() is restart:
            self._restart_app()

    def _restart_app(self):
        if not self._confirm_stop_jobs():
            return
        if getattr(sys, "frozen", False):
            program, args = sys.executable, sys.argv[1:]
        else:
            entry = sys.argv[0] or "main_ui.py"
            if not os.path.isabs(entry):
                entry = os.path.join(PROJECT_ROOT, entry)
            program, args = sys.executable, [entry] + sys.argv[1:]
        # 新进程必须自己按项目指针解析数据根
        old_env = os.environ.pop(PROJECT_ROOT_ENV, None)
        try:
            started = QProcess.startDetached(program, args, PROJECT_ROOT)
        finally:
            if old_env is not None:
                os.environ[PROJECT_ROOT_ENV] = old_env
        ok = started[0] if isinstance(started, tuple) else bool(started)
        if not ok:
            QMessageBox.warning(
                self, "重启失败",
                "无法自动重启，请手动关闭并重新启动工作台。")
            return
        QApplication.quit()

    def running_jobs(self):
        """返回当前仍在运行、会被项目切换/重启影响的任务名。"""
        jobs = []
        train = self.train_tab
        if getattr(train, "_proc_train", None) and train._proc_train.is_running:
            jobs.append("YOLO 训练")
        if getattr(train, "_proc_build", None) and train._proc_build.is_running:
            jobs.append("整理数据集")
        if getattr(train, "_demo_timer", None) and train._demo_timer.isActive():
            jobs.append("实时验证")
        if (self.xanylabel_tab._proc is not None
                and self.xanylabel_tab._proc.poll() is None):
            jobs.append("X-AnyLabeling")
        return jobs

    def stop_running_jobs(self):
        train = self.train_tab
        if getattr(train, "_proc_train", None) and train._proc_train.is_running:
            train._stop_train()
        if getattr(train, "_proc_build", None) and train._proc_build.is_running:
            train._proc_build.stop()
        if getattr(train, "_demo_timer", None) and train._demo_timer.isActive():
            train._stop_demo()
        self.xanylabel_tab.stop_process()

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
        if hasattr(self, "camera_hub"):
            self.camera_hub.shutdown()
        if self.d435.pipeline:
            self.d435.stop()
        super().closeEvent(event)