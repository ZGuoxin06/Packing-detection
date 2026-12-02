# -*- coding: utf-8 -*-
"""检测系统层包级 API。"""

_LAZY_EXPORTS = {
    "DetectionWorker": "detection_worker",
    "DetectionSnapshot": "detection_worker",
    "LatestResultBuffer": "detection_worker",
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
