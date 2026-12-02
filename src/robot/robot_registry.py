# -*- coding: utf-8 -*-
"""
机械臂实例配置
============
把「用哪台臂、什么地址、安全位姿」从代码里挪到 `config/robots.json`。
驱动本身的可插拔在 robot_base.py（ROBOT_DRIVERS / build_robot）。

与 camera_registry.py 保持同一套约定：
    - 配置缺失 / JSON 损坏 / 字段类型不对 → 回退 DEFAULT_PRIMARY，
      其值为当前 Pallas(MS6MT) 的内置连接参数（192.168.10.200 / 2094）。
    - create_robot 的 overrides 优先级**高于**配置文件，
      因为各脚本的 `--ip`、`--robot-speed` 必须仍能压过配置。
"""

import json
import os

from config import PROJECT_ROOT

CONFIG_NAME = os.path.join("config", "robots.json")

# 兜底值 = Pallas(MS6MT) 的连接参数。safe_pose 故意留空：
# 换一台臂就得重新示教回原位，沿用别台臂的数值等于让机器去撞未知位置。
DEFAULT_PRIMARY = {
    "id": "ms6mt_1",
    "driver": "pallas",
    "role": "primary_arm",
    "ip": "192.168.10.200",
    "port": 2094,
    "robot_id": 1,
    "default_speed": 25,
    "safe_pose": None,
    "calib_profile": "default",
}


def _str(entry, key, warn):
    default = DEFAULT_PRIMARY[key]
    value = entry.get(key)
    if value is None or str(value).strip() == "":
        return str(default)
    return str(value).strip()


def _int(entry, key, warn):
    default = int(DEFAULT_PRIMARY[key])
    if entry.get(key) is None:
        return default
    try:
        return int(entry[key])
    except (TypeError, ValueError):
        warn.append(f"{key}={entry[key]!r} 不是整数，改用 {default}")
        return default


def _pose(entry, key, warn):
    """安全位姿。配置为 null/缺省 → 返回 []，表示「未示教，调用方应跳过回原位」。"""
    value = entry.get(key, DEFAULT_PRIMARY[key])
    if value is None:
        return []
    try:
        nums = [float(v) for v in value]
        if len(nums) != 6:
            raise ValueError(f"需要 6 个数值(x,y,z,rx,ry,rz)，实得 {len(nums)}")
    except (TypeError, ValueError) as exc:
        warn.append(f"{key}={value!r} 不合法({exc})，视为未示教（不回原位）")
        return []
    return nums


def resolve_profile(entry):
    """把一条原始配置规整成驱动参数 + 运行时策略值。"""
    warnings = []
    if not isinstance(entry, dict):
        warnings.append(f"配置项不是对象({type(entry).__name__})，整条回退默认值")
        entry = {}

    driver = _str(entry, "driver", warnings).lower()
    role = _str(entry, "role", warnings).lower()
    return {
        "id": _str(entry, "id", warnings),
        "driver": driver,
        "role": role,
        "calib_profile": _str(entry, "calib_profile", warnings),
        "default_speed": _int(entry, "default_speed", warnings),
        "safe_pose": _pose(entry, "safe_pose", warnings),
        "kwargs": {
            "ip": _str(entry, "ip", warnings),
            "port": _int(entry, "port", warnings),
            "robot_id": _int(entry, "robot_id", warnings),
        },
        "warnings": warnings,
    }


def load_robots_config(path=None):
    """读取机械臂实例列表。缺失或损坏时回退到 [DEFAULT_PRIMARY] 并打印警告。"""
    cfg_path = path or os.path.join(PROJECT_ROOT, CONFIG_NAME)
    if not os.path.isfile(cfg_path):
        print(f"[机械臂] 未找到 {cfg_path}，使用内置默认（Pallas {DEFAULT_PRIMARY['ip']}）")
        return [dict(DEFAULT_PRIMARY)]
    try:
        with open(cfg_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[机械臂] {CONFIG_NAME} 读取失败({exc})，使用内置默认")
        return [dict(DEFAULT_PRIMARY)]

    entries = data.get("robots") if isinstance(data, dict) else data
    if not isinstance(entries, list) or not entries:
        print(f"[机械臂] {CONFIG_NAME} 里没有 robots 列表，使用内置默认")
        return [dict(DEFAULT_PRIMARY)]
    return entries


def _resolved_list():
    out = []
    for entry in load_robots_config():
        prof = resolve_profile(entry)
        for msg in prof["warnings"]:
            print(f"[机械臂] {prof['id']}: {msg}")
        out.append(prof)
    return out


def get_robot_config(role="primary_arm"):
    """取该角色的规整配置；无匹配时回退 DEFAULT_PRIMARY 并告警。"""
    want = str(role).strip().lower()
    for prof in _resolved_list():
        if prof["role"] == want:
            return prof
    print(f"[机械臂] 配置中没有 role='{role}'，使用内置默认")
    return resolve_profile(dict(DEFAULT_PRIMARY))


def get_robot_kwargs(role="primary_arm"):
    """取该角色传给驱动的构造参数。"""
    return dict(get_robot_config(role)["kwargs"])


def get_robot_ip(role="primary_arm"):
    """取默认 IP，供界面输入框与 argparse 默认值使用（避免各处再写死）。"""
    return get_robot_config(role)["kwargs"]["ip"]


def get_safe_pose(role="primary_arm"):
    """回原位姿 (x, y, z, rx, ry, rz)，毫米+度；未示教时返回**空元组**。

    调用方遇到空元组应跳过回原位动作并提示，不要自行编一个位姿。
    """
    return tuple(get_robot_config(role)["safe_pose"])


def create_robot(role="primary_arm", **overrides):
    """按角色构造一台**未连接**的机械臂。

    overrides 优先级高于 robots.json：命令行 --ip / --port 必须能压过配置。
    """
    from .robot_base import build_robot
    prof = get_robot_config(role)
    kwargs = dict(prof["kwargs"])
    kwargs.update(overrides)
    arm = build_robot(prof["driver"], **kwargs)
    arm.instance_id = prof["id"]
    arm.role = prof["role"]
    arm.calib_profile = prof["calib_profile"]
    arm.default_speed = prof["default_speed"]
    arm.safe_pose = tuple(prof["safe_pose"])
    return arm
