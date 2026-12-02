# -*- coding: utf-8 -*-
"""
标定模块包级 API
================
统一从包级导入，无需关心内部文件布局:

    from src.calibration import HandEyeCalibrator, find_corners, load_npoint_xml

模块职责:
    - 示教式手眼标定: 相机A像素 → 机器人坐标仿射（棋盘格9点，显式连接相机与只读反馈）
    - 9点标定 XML 转换: Vision Studio NPointCalib XML → npy（--xml / --list）

可运行标定脚本:
    python -m src.calibration.calibrate_handeye --connect-camera
    python -m src.calibration.calibrate_handeye --connect-camera --connect-robot-feedback
    python -m src.calibration.calibrate_handeye --xml      # 9点标定 XML → handeye_calibration.npy
"""

_LAZY_EXPORTS = {
    "HandEyeCalibrator": "calibrate_handeye",
    "find_corners": "calibrate_handeye",
    "prepare_object_points": "calibrate_handeye",
    "load_npoint_xml": "calibrate_handeye",
    "find_xml_files": "calibrate_handeye",
    "convert": "calibrate_handeye",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    obj = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = obj
    return obj
