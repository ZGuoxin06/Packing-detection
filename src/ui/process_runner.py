# -*- coding: utf-8 -*-
"""子进程运行工具：独立控制台窗口（交互式脚本）+ QProcess 日志捕获（非交互脚本）。"""

import os
import subprocess
import sys

from PyQt5.QtCore import QObject, QProcess, QProcessEnvironment, pyqtSignal

from config import PROJECT_ROOT


PROJECT_ROOT_ENV = "GETYOLO_PROJECT_ROOT"


def project_root_from_env():
    return os.getenv(PROJECT_ROOT_ENV)


def _child_env():
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    root = project_root_from_env() or PROJECT_ROOT
    env[PROJECT_ROOT_ENV] = root
    return env


def launch_console(args, cwd=None):
    """弹出独立控制台窗口运行交互式脚本（标定需要 OpenCV 窗口 + input 交互）。"""
    env = _child_env()
    flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
    return subprocess.Popen(args, cwd=cwd, env=env, creationflags=flags)


def launch_gui(args, cwd=None, env=None, **popen_kwargs):
    """启动独立 GUI 程序，不弹多余控制台。"""
    process_env = _child_env()
    if env:
        process_env.update(env)
    return subprocess.Popen(args, cwd=cwd, env=process_env, **popen_kwargs)


class ProcessLogger(QObject):
    """封装 QProcess，把 stdout/stderr 合并后实时按文本块发出。"""

    output = pyqtSignal(str)
    finished = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc = QProcess(self)
        self._proc.setProcessChannelMode(QProcess.MergedChannels)
        self._proc.readyReadStandardOutput.connect(self._on_output)
        self._proc.finished.connect(self._on_finished)
        self._running = False

    @property
    def is_running(self):
        return self._running

    def start(self, args, cwd=None):
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        root = project_root_from_env() or PROJECT_ROOT
        env.insert(PROJECT_ROOT_ENV, root)
        self._proc.setProcessEnvironment(env)
        if cwd:
            self._proc.setWorkingDirectory(cwd)
        self._running = True
        self._proc.start(args[0], args[1:])

    def stop(self):
        if self._running:
            self._proc.kill()
            self._proc.waitForFinished(1000)

    def _on_output(self):
        data = bytes(self._proc.readAllStandardOutput())
        if data:
            self.output.emit(data.decode("utf-8", errors="replace"))

    def _on_finished(self, code, status):
        self._on_output()
        self._running = False
        self.finished.emit(int(code))