# -*- coding: utf-8 -*-
"""
Pallas (MS6MT) 机械臂驱动
========================
实现 `robot_base.RobotArmBase` 契约，供 GeYolo 的手眼标定只读反馈使用。
底层复用同包 `pallas_backend.py`（厂商 ctypes 绑定的 ROS-free 适配器，
已验证可在 WSL Ubuntu-22.04 下从 `GeYolo/sdk/X86_Linux/` 自动发现并加载）。

⚠ 本文件**未经真机验证**（编写时现场无 MS6MT 臂）。接线后请在 WSL 内先调用
    `connect_feedback_only()` + `get_pose()` 验证只读位姿；GeYolo 工作台不会调用运动接口。

两个最容易出错的约定，都在这里显式处理：

1. **角度单位**：`pallas_backend` 用 `set_data_unit(False)` = 弧度/毫米，
   而本项目契约是**度**。`_to_rad/_to_deg` 负责换算，漏一处就是 57 倍误差。
2. **旋转顺序**：厂商 `Location` 字段是 `(x, y, z, yaw, pitch, roll)`。
   本驱动的对外 `(rx, ry, rz)` 按 `rx→roll(绕X)`、`ry→pitch(绕Y)`、
   `rz→yaw(绕Z)` 映射，get/move 走同一套，保证往返自洽。
3. **朝向来源**：`pallas_backend.py:384` 记录厂商 `get_cartesian_pos()`
   实测会返回忽略 J6 的近单位姿态，故 `get_pose()` 优先走
   `to_cartesian(joints)` 的控制器 FK 旁路，失败才退回直读。
"""

import math

from .robot_base import RobotArmBase

DEFAULT_IP = "192.168.10.200"
DEFAULT_PORT = 2094          # Pallas 控制器端口


def _to_deg(vals):
    return [math.degrees(float(v)) for v in vals]


def _to_rad(vals):
    return [math.radians(float(v)) for v in vals]


class PallasController(RobotArmBase):
    """MS6MT (Pallas) 单臂驱动；GeYolo 标定页只使用只读反馈。"""

    def __init__(self, ip=DEFAULT_IP, port=DEFAULT_PORT, robot_id=1, **_ignored):
        """
        Args:
            ip: 控制器地址
            port: 控制端口（默认 2094）
            robot_id: 同一控制器上的臂编号（双臂时为 1 / 2）
        """
        self.ip = str(ip)
        self.port = int(port)
        self.robot_id = int(robot_id)
        self.control_enabled = True      # 连接后可下发 move_j / move_l
        self._backend = None
        self._session = None
        self._robot = None
        self._loc_cls = None

    # ---------- 连接 ----------

    def _ensure_backend(self):
        if self._backend is not None:
            return True
        try:
            from . import pallas_backend
        except Exception as exc:
            print(f"[Pallas] 无法导入 pallas_backend: {exc}")
            return False
        try:
            sdk = pallas_backend.load_pallas_sdk()
        except Exception as exc:
            print(f"[Pallas] SDK 加载失败（需在 WSL/Linux 下运行）: {exc}")
            return False
        self._backend = pallas_backend
        self._loc_cls = getattr(sdk, "Location", None)
        return True

    def connect(self):
        """连接控制器并绑定 robot_id。不做上电、不动。"""
        if self._session is not None:
            return True
        if not self._ensure_backend():
            return False
        try:
            session = self._backend.PallasControllerSession(
                ip=self.ip, port=self.port, robot_ids=(self.robot_id,))
            session.connect()
        except Exception as exc:
            print(f"[Pallas] 连接失败 {self.ip}:{self.port}: {exc}")
            return False
        self._session = session
        try:
            self._robot = self._backend.PallasRobot(session, self.robot_id)
        except Exception as exc:
            print(f"[Pallas] 绑定 robot_id={self.robot_id} 失败: {exc}")
            self._session = None
            return False
        print(f"[Pallas] 已连接 {self.ip}:{self.port} robot_id={self.robot_id}")
        return True

    def connect_feedback_only(self):
        """只读会话：连上但声明无运动控制权。

        本驱动连接后默认不产生任何运动，这里额外把 `control_enabled` 置 False，
        标定脚本据此只读取位姿，由操作者在现场完成手动示教。
        """
        if not self.connect():
            return False
        self.control_enabled = False
        return True

    def disconnect(self):
        if self._session is None:
            return
        try:
            self._session.disconnect()
        except Exception as exc:
            print(f"[Pallas] 断开异常（忽略）: {exc}")
        finally:
            self._session = None
            self._robot = None

    # ---------- 位姿 ----------

    def get_pose(self):
        """当前 TCP 位姿 → (x, y, z, rx, ry, rz)，毫米 + 度。失败返回 None。"""
        if self._robot is None:
            return None
        try:
            try:
                vals = self._robot.get_cartesian_from_joints()
            except Exception:
                vals = self._robot.get_cartesian_position()
        except Exception as exc:
            print(f"[Pallas] 读位姿失败: {exc}")
            return None
        if len(vals) < 6:
            print(f"[Pallas] 位姿分量不足 6 个: {vals}")
            return None
        return (float(vals[0]), float(vals[1]), float(vals[2]),
                _to_deg(vals[3:6])[0], _to_deg(vals[3:6])[1], _to_deg(vals[3:6])[2])

    # ---------- 运动 ----------

    def move_pose(self, x, y, z, rx=0.0, ry=0.0, rz=0.0, linear=False):
        """移动到绝对位姿（毫米 + 度）。到位返回 True。"""
        if self._robot is None or self._loc_cls is None:
            print("[Pallas] 未连接，move_pose 忽略")
            return False
        try:
            loc = self._loc_cls()
            loc.x, loc.y, loc.z = float(x), float(y), float(z)
            loc.roll, loc.pitch, loc.yaw = _to_rad((rx, ry, rz))
            vendor = self._robot.vendor_robot
            ret = (vendor.move_l(loc) if linear else vendor.move_j(loc))
            if int(ret) != 0:
                print(f"[Pallas] 运动指令返回 {ret}")
                return False
            return int(vendor.move_wait_for_eom()) == 0
        except Exception as exc:
            print(f"[Pallas] move_pose 失败: {exc}")
            return False

    def set_speed(self, speed_percent):
        if self._robot is None:
            return False
        try:
            self._robot.set_speed_override(float(speed_percent))
            return True
        except Exception as exc:
            print(f"[Pallas] 设置速度失败: {exc}")
            return False

    def set_drag(self, enable):
        """拖拽/示教模式。厂商用 jog 模式表达，未真机确认语义，失败只告警。"""
        if self._robot is None:
            return False
        try:
            return int(self._robot.vendor_robot.set_jog_mode(
                -1, bool(enable))) == 0
        except Exception as exc:
            print(f"[Pallas] set_drag({enable}) 未生效: {exc}")
            return False
