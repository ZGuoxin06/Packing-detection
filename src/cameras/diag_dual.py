# -*- coding: utf-8 -*-
"""
双相机同时打开测试（相机A2D + 相机B 3D）
=====================================================
同时初始化并取流两台相机，并排实时显示，按 q 退出。

使用方式:
    python -m src.cameras.diag_dual [--hik-exposure 40000] [--d435-exposure 300] \
        [--d435-depth-exposure 500]

注意:
    - 运行前关闭 MVS 客户端，相机A不能被两个程序同时占用
    - 相机B 需连接 USB3.0 蓝口（USB2.0 会自动降级分辨率）
"""
import argparse
import os
import sys

# 将项目根目录加入模块搜索路径（本文件位于 src/cameras/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import cv2  # noqa: E402

from src.cameras import HikVisionCamera, RealSenseCamera  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="双相机同时打开测试")
    parser.add_argument("--hik-exposure", type=float, default=40000,
                        help="相机A2D曝光(us)，默认40ms；太小会全黑")
    parser.add_argument("--gain", type=float, default=0.0, help="相机A增益(dB)")
    parser.add_argument("--d435-exposure", type=float, default=300,
                        help="相机B RGB曝光(us)，默认300us")
    parser.add_argument("--d435-depth-exposure", type=float, default=500,
                        help="相机B 深度曝光(us)，默认500us")
    args = parser.parse_args()

    print("=" * 60)
    print("双相机同时打开测试: 相机A2D + 相机B 3D")
    print("按 'q' 退出")
    print("=" * 60)

    # 1. 打开相机A(2D)
    print("\n[1/2] 打开相机A(2D)...")
    cam_2d = HikVisionCamera()
    if not cam_2d.connect():
        print("相机A连接失败")
        sys.exit(1)
    cam_2d.apply_fixed_settings(exposure_us=args.hik_exposure, gain_db=args.gain)

    # 2. 打开相机B 3D相机
    print("\n[2/2] 打开相机B...")
    cam_3d = RealSenseCamera()
    try:
        cam_3d.start()
    except Exception as e:
        print(f"相机B 启动失败: {e}")
        cam_2d.disconnect()
        sys.exit(1)
    cam_3d.set_manual_exposure(rgb_exposure=args.d435_exposure,
                               depth_exposure=args.d435_depth_exposure,
                               rgb_gain=0.0)

    print("\n两台相机均已打开，开始实时取流 (按 'q' 退出)...")
    try:
        while True:
            # 相机A2D图像
            frame_2d = cam_2d.get_frame()
            # 相机B RGB + 深度
            frame_3d, _ = cam_3d.get_frames()

            if frame_2d is None and frame_3d is None:
                print("两路均无帧！")
                break

            # 统一缩放到相同高度后水平拼接
            parts = []
            if frame_2d is not None:
                h, w = frame_2d.shape[:2]
                scale = 700 / h
                vis_2d = cv2.resize(frame_2d, (int(w * scale), 700))
                cv2.putText(vis_2d, "2D HikVision", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                parts.append(vis_2d)
            if frame_3d is not None:
                h, w = frame_3d.shape[:2]
                scale = 700 / h
                vis_3d = cv2.resize(frame_3d, (int(w * scale), 700))
                cv2.putText(vis_3d, "3D 相机B", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                parts.append(vis_3d)

            if parts:
                combined = cv2.hconcat(parts) if len(parts) > 1 else parts[0]
                cv2.imshow("Dual Camera - HikVision 2D + 相机B 3D", combined)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cam_3d.stop()
        cam_2d.disconnect()
        cv2.destroyAllWindows()
        print("\n已关闭两台相机")


if __name__ == "__main__":
    main()