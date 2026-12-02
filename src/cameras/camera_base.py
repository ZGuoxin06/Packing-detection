# -*- coding: utf-8 -*-
"""
2D 相机驱动契约
==============
本轮只抽象 2D（RGB）相机。深度相机 `RealSenseCamera`（相机B，末端眼在手上）
**不在此列**，接口原样保留，因为它绑定了 RealSense 内参与 `pixel_to_3d` 反投影。

消费方真正用到的方法面（全项目 grep 核实）：
    connect() -> bool        disconnect()        get_frame() -> BGR ndarray
    apply_fixed_settings()   set_exposure()      set_gain()
    ensure_color()           pixel_format_name()
另外需要三个属性：`width` / `height` / `color_boost`。

接入一个新品牌：
    1. 在本目录写一个实现上述契约的类（不强制继承 Camera2DBase）；
    2. 在 DRIVERS 里登记一行 "品牌名": ("模块名", "类名")；
    3. 在 config/cameras.json 里加一条实例。
    —— 不需要改任何 UI 或标定代码。

刻意不做的事：不用 isinstance 强校验、不在基类放任何行为。相机A运行库缺失时
驱动必须仍能构造（降级为 connect() 返回 False），强约束会让这条路断掉。
"""

# 品牌名 → (本包子模块, 类名)。惰性导入，避免无关驱动被加载。
DRIVERS = {
    "hikvision": ("camera_hikvision", "HikVisionCamera"),
    "webcam": ("camera_webcam", "WebcamCamera"),
}


class Camera2DBase:
    """2D 相机契约声明：只定义签名与语义，不含行为。

    驱动未实现某能力时保留基类的 NotImplementedError；纯 RGB 相机通常只需
    覆盖 connect/disconnect/get_frame 三个。
    """

    width = 0
    height = 0
    color_boost = 1.0

    def connect(self):
        """打开设备并开始取流。成功返回 True，失败返回 False（不抛异常）。"""
        raise NotImplementedError

    def disconnect(self):
        """停止取流并释放设备。可重复调用。"""
        raise NotImplementedError

    def get_frame(self):
        """返回一帧 BGR 图像 (H, W, 3) uint8；未连接或超时时返回 None。"""
        raise NotImplementedError

    def ensure_color(self):
        """把输出切到彩色。非 Bayer 输出的驱动直接返回 True。"""
        return True

    def pixel_format_name(self):
        """输出像素格式的可读名，供标定档案做指纹。无法判定时返回 'unknown'。"""
        return "unknown"

    def set_exposure(self, exposure_us):
        """设置曝光，单位微秒。"""
        raise NotImplementedError

    def set_gain(self, gain_db):
        """设置增益，单位 dB。"""
        raise NotImplementedError

    def apply_fixed_settings(self, **kwargs):
        """一次性套用采集前应锁定的参数（曝光/增益/白平衡等）。"""
        raise NotImplementedError


def build_camera(driver, **kwargs):
    """按驱动名构造一台**未连接**的 2D 相机实例。

    Args:
        driver: DRIVERS 里登记的品牌名（大小写不敏感）
        **kwargs: 透传给该驱动构造函数

    Raises:
        ValueError: 驱动名未登记
    """
    key = str(driver).strip().lower()
    entry = DRIVERS.get(key)
    if entry is None:
        raise ValueError(
            f"未知相机驱动 '{driver}'，已登记: {', '.join(sorted(DRIVERS))}。"
            f"新驱动请在 src/cameras/camera_base.py 的 DRIVERS 中注册。")
    module_name, class_name = entry
    from importlib import import_module
    return getattr(import_module(f".{module_name}", __package__), class_name)(**kwargs)
