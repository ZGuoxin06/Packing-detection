# -*- coding: utf-8 -*-
"""
机械臂驱动契约
============
与 src/cameras/camera_base.py 同一套做法：把「臂」从身份变成可插拔驱动 + 配置实例。

消费者真正用到的方法面（全项目 grep 核实，只有 7 个）：
    connect() -> bool            disconnect()
    connect_feedback_only()      get_pose() -> (x, y, z, rx, ry, rz)
    move_pose(...) -> bool       set_drag(bool)
    set_speed(percent)

已登记驱动：`pallas` = MS6MT（底层 `pallas_backend`，需在 WSL/Linux 下运行）。
新驱动接入示例：`"ur": ("ur_controller", "URController")`。

**真正的移植成本不在动词，在约定**：本项目对外统一使用「毫米 + 固定欧拉序
(x,y,z,rx,ry,rz)」语义。不同厂商的角度单位、旋转表示与欧拉序可能各不相同；
新驱动必须在自己的类里把外部约定换算回来，`get_pose/move_pose` 对外始终
保持毫米 + 本项目欧拉序，否则手眼标定的数值会失真。

刻意不做 isinstance 强校验、不在基类放行为：无真机、无 SDK 时构造与降级
路径必须仍然走得通（UI 要能起来）。
"""

# 品牌名 → (本包子模块, 类名)。惰性导入，未选中的驱动不会被加载。
ROBOT_DRIVERS = {
    "pallas": ("pallas_controller", "PallasController"),
}


class RobotArmBase:
    """机械臂契约声明：只定义签名与语义，不含行为。"""

    ip = ""
    port = 0
    feed_port = 0
    # 能否发运动指令。只读/协作会话（控制口被上位机占用）应置 False，
    # 调用方据此决定是否自己移动机械臂，不要再窥探驱动的私有属性。
    control_enabled = False

    def connect(self):
        """连接控制口与反馈口。成功返回 True，失败返回 False（不抛异常）。"""
        raise NotImplementedError

    def connect_feedback_only(self):
        """只连反馈口（协作模式下控制口被上位机软件占用时使用）。"""
        raise NotImplementedError

    def disconnect(self):
        """断开连接。可重复调用。"""
        raise NotImplementedError

    def get_pose(self):
        """当前 TCP 位姿，返回 (x, y, z, rx, ry, rz)，毫米 + 本项目欧拉序。"""
        raise NotImplementedError

    def move_pose(self, x, y, z, rx=0.0, ry=0.0, rz=0.0, linear=False):
        """移动到指定位姿，到位返回 True。"""
        raise NotImplementedError

    def set_drag(self, enable):
        """开关拖拽模式（示教用）。"""
        raise NotImplementedError

    def set_speed(self, speed_percent):
        """设置速度百分比(1-100)。"""
        raise NotImplementedError


def build_robot(driver, **kwargs):
    """按驱动名构造一台**未连接**的机械臂实例。

    Args:
        driver: ROBOT_DRIVERS 里登记的品牌名（大小写不敏感）
        **kwargs: 透传给该驱动构造函数

    Raises:
        ValueError: 驱动名未登记
    """
    key = str(driver).strip().lower()
    entry = ROBOT_DRIVERS.get(key)
    if entry is None:
        raise ValueError(
            f"未知机械臂驱动 '{driver}'，已登记: {', '.join(sorted(ROBOT_DRIVERS))}。"
            f"新驱动请在 src/robot/robot_base.py 的 ROBOT_DRIVERS 中注册。")
    module_name, class_name = entry
    from importlib import import_module
    return getattr(import_module(f".{module_name}", __package__), class_name)(**kwargs)
