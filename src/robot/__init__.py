# -*- coding: utf-8 -*-
"""
机器人控制模块包级 API
====================
统一从包级导入，无需关心内部文件布局:

    from src.robot import create_robot
    arm = create_robot("primary_arm")     # 未连接，参数取自 config/robots.json

模块职责:
    - robot_base.py:        机械臂契约 RobotArmBase + ROBOT_DRIVERS + build_robot
    - robot_registry.py:    实例配置解析（ip/端口/robot_id/安全位姿/标定 profile）
    - pallas_backend.py:    厂商 PallasSDK ctypes 绑定之上的 ROS-free 会话适配
    - pallas_controller.py: Pallas(MS6MT) 驱动，实现 RobotArmBase

换一台臂：写驱动 → 登记 ROBOT_DRIVERS → 改 config/robots.json，界面代码不动。
"""

_LAZY_EXPORTS = {
    "PallasController": "pallas_controller",
    "RobotArmBase": "robot_base",
    "ROBOT_DRIVERS": "robot_base",
    "build_robot": "robot_base",
    "create_robot": "robot_registry",
    "get_robot_ip": "robot_registry",
    "get_safe_pose": "robot_registry",
    "get_robot_config": "robot_registry",
    "load_robots_config": "robot_registry",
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