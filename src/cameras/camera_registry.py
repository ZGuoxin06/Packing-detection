# -*- coding: utf-8 -*-
"""
2D 相机实例配置
==============
把「用哪台相机、什么参数」从代码里挪到 `config/cameras.json`，换型号/加路数
不必改 Python。驱动本身的可插拔在 camera_base.py（DRIVERS / build_camera）。

设计约束：
    - 配置文件缺失、JSON 语法错误、字段类型不对，一律回退到 DEFAULT_PRIMARY，
      即重构前代码里写死的那组值（2592x1944 / color_boost 1.5 / device_index 0）。
      回退必须逐位等价，否则标定/测量链路会静默漂移。
    - 坏值不猜：打印警告 + 该字段用默认值，其余字段照常生效。
"""

import copy
import json
import os

from config import PROJECT_ROOT

CONFIG_NAME = os.path.join("config", "cameras.json")

# 与重构前所有构造点硬编码值一致；这是唯一的兜底来源
DEFAULT_PRIMARY = {
    "id": "cam_a",
    "driver": "hikvision",
    "role": "primary_2d",
    "device_index": 0,
    "resolution": [2592, 1944],
    "color_boost": 1.5,
    "exposure_us": 18000,
    "gain_db": 10.0,
    "calib_profile": "default",
}


def _num(entry, key, caster, warn):
    """取数值字段；类型不对或缺失时回退默认值并告警。"""
    default = DEFAULT_PRIMARY[key]
    if key not in entry or entry[key] is None:
        return caster(default)
    try:
        return caster(entry[key])
    except (TypeError, ValueError):
        warn.append(f"{key}={entry[key]!r} 不是合法的 {caster.__name__}，改用 {default}")
        return caster(default)


def resolve_profile(entry):
    """把一条原始配置规整成驱动能直接用的形态。

    Returns:
        dict: id/driver/role/calib_profile/exposure_us/gain_db + kwargs(传给驱动)
    """
    warnings = []
    if not isinstance(entry, dict):
        warnings.append(f"配置项不是对象({type(entry).__name__})，整条回退默认值")
        entry = {}

    res = entry.get("resolution", DEFAULT_PRIMARY["resolution"])
    try:
        width, height = int(res[0]), int(res[1])
        if width <= 0 or height <= 0:
            raise ValueError
    except (TypeError, ValueError, IndexError):
        warnings.append(f"resolution={res!r} 应为 [宽, 高] 正整数，改用默认 {DEFAULT_PRIMARY['resolution']}")
        width, height = DEFAULT_PRIMARY["resolution"]

    role = str(entry.get("role") or DEFAULT_PRIMARY["role"]).strip().lower()
    driver = str(entry.get("driver") or DEFAULT_PRIMARY["driver"]).strip().lower()
    cid = str(entry.get("id") or f"{driver}_{role}")
    profile = str(entry.get("calib_profile") or DEFAULT_PRIMARY["calib_profile"]).strip()

    return {
        "id": cid,
        "driver": driver,
        "role": role,
        "label": str(entry.get("label") or "").strip(),
        "calib_profile": profile,
        "exposure_us": _num(entry, "exposure_us", int, warnings),
        "gain_db": _num(entry, "gain_db", float, warnings),
        "kwargs": {
            "device_index": _num(entry, "device_index", int, warnings),
            "width": width,
            "height": height,
            "color_boost": _num(entry, "color_boost", float, warnings),
        },
        "warnings": warnings,
    }


def load_cameras_config(path=None):
    """读取相机实例列表。缺失或损坏时回退到 [DEFAULT_PRIMARY] 并打印警告。"""
    cfg_path = path or os.path.join(PROJECT_ROOT, CONFIG_NAME)
    if not os.path.isfile(cfg_path):
        print(f"[相机] 未找到 {cfg_path}，使用内置默认（相机A 2592x1944）")
        return [dict(DEFAULT_PRIMARY)]
    try:
        with open(cfg_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[相机] {CONFIG_NAME} 读取失败({exc})，使用内置默认")
        return [dict(DEFAULT_PRIMARY)]

    entries = data.get("cameras") if isinstance(data, dict) else data
    if not isinstance(entries, list) or not entries:
        print(f"[相机] {CONFIG_NAME} 里没有 cameras 列表，使用内置默认")
        return [dict(DEFAULT_PRIMARY)]
    return entries


def _resolved_list():
    out = []
    for entry in load_cameras_config():
        prof = resolve_profile(entry)
        for msg in prof["warnings"]:
            print(f"[相机] {prof['id']}: {msg}")
        out.append(prof)
    return out


def list_camera_configs() -> list[dict]:
    """返回全部规整配置的深拷贝，调用方修改不会污染后续读取。"""
    return copy.deepcopy(_resolved_list())


def get_camera_config(role="primary_2d"):
    """取该角色的规整配置；无匹配时回退 DEFAULT_PRIMARY 并告警。"""
    for prof in _resolved_list():
        if prof["role"] == str(role).strip().lower():
            return prof
    print(f"[相机] 配置中没有 role='{role}'，使用内置默认")
    return resolve_profile(dict(DEFAULT_PRIMARY))


def get_camera_config_by_id(camera_id) -> dict:
    """按实例 ID 取规整配置；未知 ID 明确报错。"""
    cid = str(camera_id)
    for prof in _resolved_list():
        if prof["id"] == cid:
            return prof
    raise ValueError(f"未知相机 ID: {camera_id!r}")


def get_camera_kwargs(role="primary_2d"):
    """取该角色传给驱动构造函数的参数。"""
    return dict(get_camera_config(role)["kwargs"])


def _attach_metadata(cam, prof):
    """把配置中的实例元数据附加到未连接相机。"""
    cam.camera_id = prof["id"]
    cam.role = prof["role"]
    cam.calib_profile = prof["calib_profile"]
    cam.default_exposure_us = prof["exposure_us"]
    cam.default_gain_db = prof["gain_db"]
    return cam


def create_camera(role="primary_2d", **overrides):
    """按角色构造一台未连接的 2D 相机。

    Args:
        role: cameras.json 里的角色名，默认主 2D 相机
        **overrides: 覆盖配置项，优先级**高于** cameras.json
            （CLI 参数要能压过配置文件）。传 None 表示改回驱动默认 /
            用相机当前分辨率，与重构前直接构造的写法等价。

    未连接的语义保留给调用方：UI 点「连接」才碰硬件，构造本身无副作用。
    """
    from .camera_base import build_camera
    prof = get_camera_config(role)
    kwargs = dict(prof["kwargs"])
    kwargs.update(overrides)
    cam = build_camera(prof["driver"], **kwargs)
    return _attach_metadata(cam, prof)


def create_camera_by_id(camera_id, **overrides):
    """按实例 ID 构造一台未连接的 2D 相机；未知 ID 抛 ValueError。"""
    from .camera_base import build_camera
    prof = get_camera_config_by_id(camera_id)
    kwargs = dict(prof["kwargs"])
    kwargs.update(overrides)
    cam = build_camera(prof["driver"], **kwargs)
    return _attach_metadata(cam, prof)
