# -*- coding: utf-8 -*-
"""检查海康 MVS 运行库是否可被当前 Python 加载。"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cameras.camera_hikvision import sdk_status  # noqa: E402


def main():
    status = sdk_status()
    dll_path = Path(status["dll_path"])
    dll_file = dll_path / "MvCameraControl.dll"
    print("海康 MVS 检查")
    print("  MvImport:", status["sdk_path"])
    print("  DLL 目录:", status["dll_path"])
    print("  Runtime DLL:", "存在" if dll_file.is_file() else "缺失")
    print("  Python 导入:", "成功" if status["available"] else "失败")
    if status["error"]:
        print("  错误:", status["error"])
    if status["available"]:
        print("\n结果：海康相机驱动可用。仍需要相机已连接且驱动正常。")
        return 0

    print("\n结果：MVS 未补全，海康相机无法出图。")
    print("请按 docs/海康MVS安装.md 安装官方 Windows x64 MVS：")
    print("  1. 安装 MVS 客户端/开发组件和 MVS Runtime。")
    print("  2. 确认 MvCameraControl.dll 位于上面的 DLL 目录。")
    print("  3. 自定义路径时设置 GETYOLO_MVS_PYTHON 和 GETYOLO_MVS_LIB。")
    print("  4. 重新运行本检查脚本和工作台。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
