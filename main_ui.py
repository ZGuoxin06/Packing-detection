# -*- coding: utf-8 -*-
"""python main_ui.py 启动 GeYolo 视觉采集、标定与训练工作台。

打包成 exe 后，同一个可执行文件兼作子进程解释器（UI 内部用
sys.executable -m src.xxx 启动标定/训练脚本）：

    GeYolo.exe                     -> 启动 UI（隐藏自身控制台）
    GeYolo.exe -m <module> [args]  -> 运行模块，如 src.calibration.calibrate_handeye
    GeYolo.exe <script.py> [args]  -> 运行 Python 脚本
"""

import os
import sys


def app_root():
    """打包后为 exe 所在目录，开发时为项目根目录。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _hide_own_console():
    """双击启动时隐藏本进程的控制台；若控制台里还有其他进程（用户自己的终端）则不动。"""
    if os.name != "nt":
        return
    import ctypes
    kernel32 = ctypes.windll.kernel32
    pids = (ctypes.c_uint * 8)()
    if kernel32.GetConsoleProcessList(pids, 8) > 1:
        return
    hwnd = kernel32.GetConsoleWindow()
    if hwnd:
        ctypes.windll.user32.ShowWindow(hwnd, 0)


def _split_ui_args(argv):
    """剥离界面启动参数，保留子进程分发的原始参数。"""
    cleaned = [item for item in argv if item != "--ai-labeling"]
    return cleaned, "--ai-labeling" in argv


def _run_child(argv):
    """子进程模式分发，返回 True 表示已作为子进程执行完。"""
    import runpy
    if argv[:1] == ["-m"] and len(argv) >= 2:
        sys.argv = [argv[1]] + argv[2:]
        runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
        return True
    if argv and argv[0].lower().endswith(".py"):
        script = argv[0]
        if not os.path.isabs(script):
            script = os.path.join(app_root(), script)
        sys.argv = [script] + argv[1:]
        runpy.run_path(script, run_name="__main__")
        return True
    return False


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()

    # PyQt5(QtWebEngine) 自带的旧 MSVC 运行库会与 torch 的 c10.dll 冲突，
    # 先导入 torch，让正确的运行库先加载；失败时不影响纯界面功能。
    try:
        import torch  # noqa: F401
    except Exception:
        pass

    argv, start_ai_labeling = _split_ui_args(sys.argv[1:])

    if getattr(sys, "frozen", False):
        # 工作目录固定为 exe 目录，保证 dataset/、runs/、calibration_data/ 等相对路径不变
        os.chdir(app_root())
        if _run_child(argv):
            sys.exit(0)
        _hide_own_console()

    from src.ui import run

    sys.exit(run(start_ai_labeling=start_ai_labeling))
