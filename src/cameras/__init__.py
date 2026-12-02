# -*- coding: utf-8 -*-
"""
相机驱动包级 API
================
统一从包级导入，无需关心内部文件布局:

    from src.cameras import HikVisionCamera, RealSenseCamera

MVS SDK 路径注入与 SDK 结构体由 camera_hikvision 模块统一提供，
包外如需 SDK 结构体（标定/诊断脚本）也从本包导入:
    from src.cameras import MVCC_ENUMVALUE
"""

_LAZY_EXPORTS = {
    "HikVisionCamera": "camera_hikvision",
    "RealSenseCamera": "camera_d435",
    # 相机A SDK ctypes 参数结构（标定/诊断脚本中使用）
    "MVCC_FLOATVALUE": "camera_hikvision",
    "MVCC_ENUMVALUE": "camera_hikvision",
    # 2D 相机开放接口：契约、驱动注册表、按品牌实例化
    "Camera2DBase": "camera_base",
    "DRIVERS": "camera_base",
    "build_camera": "camera_base",
    # 实例配置（config/cameras.json）
    "load_cameras_config": "camera_registry",
    "get_camera_config": "camera_registry",
    "get_camera_kwargs": "camera_registry",
    "create_camera": "camera_registry",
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
