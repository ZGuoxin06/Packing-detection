# -*- coding: utf-8 -*-
"""
相机B 诊断脚本（合并原 diag_realsense.py + test_d435_fallback.py）
=====================================================
1. 枚举设备 + USB信息 + 传感器模式
2. 逐个流配置测试（含 USB2.0 降级配置）
3. RealSenseCamera 封装降级冒烟测试（验证自动降级链路）

使用方式:
    python -m src.cameras.diag_realsense
"""
import os
import sys

# 将项目根目录加入模块搜索路径（读取 src.cameras 封装）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def enumerate_devices():
    """枚举设备 + 逐个流配置测试（原 diag_realsense.py）"""
    import pyrealsense2 as rs
    print("pyrealsense2 已导入")

    ctx = rs.context()
    devs = ctx.query_devices()
    print(f"检测到设备数量: {len(devs)}")
    if len(devs) == 0:
        print("!!! 没有任何 RealSense 设备被识别")
        print("检查: 1) 物理连接 & USB3.0口  2) 设备管理器是否有感叹号")
        return

    for i, d in enumerate(devs):
        print(f"\n=== 设备{i} ===")
        print("  名称:", d.get_info(rs.camera_info.name))
        print("  序列号:", d.get_info(rs.camera_info.serial_number))
        print("  USB类型:", d.get_info(rs.camera_info.usb_type_descriptor))
        print("  固件:", d.get_info(rs.camera_info.firmware_version))
        for s in d.query_sensors():
            print(f"  传感器[{s.get_info(rs.camera_info.name)}] 支持的模式:")
            for p in s.get_stream_profiles():
                v = p.as_video_stream_profile()
                print(f"    {v.stream_type().name}: {v.width()}x{v.height()} @ {v.fps()}fps")

    # 逐个测试打开
    tests = [
        ("仅深度 848x480@30", [("depth", 848, 480, 30)]),
        ("仅深度 640x480@30", [("depth", 640, 480, 30)]),
        ("仅彩色 1280x720@30", [("color", 1280, 720, 30)]),
        ("深度+彩色 848x480@30", [("depth", 848, 480, 30), ("color", 848, 480, 30)]),
        ("深度+彩色 640x480@30", [("depth", 640, 480, 30), ("color", 640, 480, 30)]),
        ("脚本请求 1280x720@30 双流", [("depth", 1280, 720, 30), ("color", 1280, 720, 30)]),
    ]
    for name, streams in tests:
        try:
            p = rs.pipeline()
            cfg = rs.config()
            for st, w, h, f in streams:
                fmt = rs.format.z16 if st == "depth" else rs.format.bgr8
                cfg.enable_stream(getattr(rs.stream, st), w, h, fmt, f)
            prof = p.start(cfg)
            # 取一帧验证
            for _ in range(5):
                fs = p.wait_for_frames()
            print(f"[OK]     {name}")
            p.stop()
        except Exception as e:
            print(f"[失败]   {name}: {type(e).__name__}: {e}")


def test_wrapper_fallback():
    """RealSenseCamera 封装：USB2.0 自动降级冒烟测试（原 test_d435_fallback.py）"""
    import numpy as np
    from src.cameras import RealSenseCamera

    print("\n" + "=" * 60)
    print("RealSenseCamera 封装降级测试")
    print("=" * 60)

    cam = RealSenseCamera()  # 默认请求 1280x720@30, 当前USB2.1下应自动降级
    cam.start()
    for i in range(3):
        color, depth = cam.get_frames()
        if color is not None:
            center = depth[depth.shape[0]//2-5:depth.shape[0]//2+5,
                           depth.shape[1]//2-5:depth.shape[1]//2+5]
            valid = center[center > 0]
            zd = float(valid.mean()) if valid.size else "无有效深度"
            if isinstance(zd, float):
                print(f"帧{i}: color {color.shape}, depth {depth.shape}, 中心深度={zd:.3f}")
            else:
                print(f"帧{i}: 中心区域无有效深度")
        else:
            print(f"帧{i}: 无帧")
    cam.stop()
    print("封装降级测试通过")


def main():
    enumerate_devices()
    test_wrapper_fallback()


if __name__ == "__main__":
    main()