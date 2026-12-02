# -*- coding: utf-8 -*-
"""
视觉模块包级 API
================
统一从包级导入，无需关心内部文件布局:

    from src.vision import YOLODetector, PointCloudSegmentor, classify_shape

模块职责:
    - detector:   YOLOv8 2D 目标检测
    - segmentor:  相机B 点云分割/聚类
    - shape:      形状分类共享工具
"""

_LAZY_EXPORTS = {
    "YOLODetector": "detector",
    "PointCloudSegmentor": "segmentor",
    "classify_shape": "shape",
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