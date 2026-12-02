# -*- coding: utf-8 -*-
"""
相机A诊断
============
子命令:
    python -m src.cameras.diag_hikvision --cam     # 像素格式/曝光诊断（默认）
    python -m src.cameras.diag_hikvision --board   # 标定板角点检测诊断（拍图看相机到底看到什么）

SDK 路径注入与 SDK 结构体由 camera_hikvision 模块统一提供，本脚本只从包内导入。
"""
import argparse
import os
import sys

import cv2
import numpy as np

# 将项目根目录加入模块搜索路径（本文件位于 src/cameras/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.cameras.camera_hikvision import (  # noqa: E402
    HikVisionCamera, MVCC_ENUMVALUE, sizeof, byref,
)

# 像素格式映射表
PIXEL_FORMAT_NAMES = {
    0x01080001: "Mono8",
    0x01100003: "Mono10",
    0x02180014: "RGB8",
    0x02180015: "BGR8",
    0x01080008: "BayerRG8",
    0x01080009: "BayerGB8",
    0x0108000A: "BayerGR8",
    0x0108000B: "BayerBG8",
    0x0210001F: "YUV422",
}


def diag_camera():
    """像素格式 + 曝光诊断（原 diagnose_camera.py）"""
    print("=" * 60)
    print("相机A诊断 - 像素格式/曝光")
    print("=" * 60)

    cam = HikVisionCamera(device_index=0)
    if not cam.connect():
        print("连接失败")
        return

    # 读取当前像素格式
    print("\n当前相机配置:")
    print(f"  分辨率: {cam.width} x {cam.height}")
    print(f"  像素格式代码: 0x{cam.pixel_format:08X}")

    format_name = PIXEL_FORMAT_NAMES.get(cam.pixel_format, "未知格式")
    print(f"  像素格式名称: {format_name}")

    # 尝试设置为彩色格式
    print("\n尝试设置为 BayerRG8 格式...")
    ret = cam.cam.MV_CC_SetEnumValue("PixelFormat", 0x01080008)  # BayerRG8
    if ret == 0:
        print("  设置成功")
        # 重新读取
        stPixelFormat = MVCC_ENUMVALUE()
        cam.cam.MV_CC_GetEnumValue("PixelFormat", stPixelFormat)
        print(f"  当前像素格式: 0x{stPixelFormat.nCurValue:08X}")
    else:
        print(f"  设置失败: 0x{ret:08x}")

    # 测试不同曝光时间
    exposures = [25000, 50000, 100000, 200000]

    print("\n测试不同曝光时间:")
    for exp in exposures:
        cam.set_exposure(exp)
        frame = cam.get_frame()

        if frame is not None:
            # 计算亮度统计
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
            mean_brightness = np.mean(gray)
            min_val = np.min(gray)
            max_val = np.max(gray)

            print(f"\n  曝光 {exp} μs:")
            print(f"    图像形状: {frame.shape}")
            print(f"    数据类型: {frame.dtype}")
            print(f"    亮度统计: 平均={mean_brightness:.1f}, 最小={min_val}, 最大={max_val}")

            # 保存测试图像
            filename = f"test_exp_{exp}us.jpg"
            cv2.imwrite(filename, frame)
            print(f"    已保存: {filename}")

            # 显示图像
            cv2.imshow(f"Exposure {exp}us", frame)
            cv2.waitKey(500)
        else:
            print(f"\n  曝光 {exp} μs: 获取帧失败")

    cv2.destroyAllWindows()
    cam.disconnect()

    print("\n诊断完成")


def diag_board():
    """标定板角点检测诊断（原 debug_board.py）"""
    print("=" * 60)
    print("相机A诊断 - 标定板角点检测")
    print("=" * 60)

    cam = HikVisionCamera()  # 用相机默认分辨率
    if not cam.connect():
        sys.exit(1)

    cam.set_exposure(80000)  # 80ms
    cam.set_gain(5.0)

    print("拍3帧用于诊断...")
    for i in range(3):
        frame = cam.get_frame()
        if frame is None:
            print(f"  帧{i}: 获取失败")
            continue

        fname = f"debug_frame_{i}.jpg"
        cv2.imwrite(fname, frame)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        print(f"\n  帧{i}: shape={frame.shape}, dtype={frame.dtype}")
        print(f"  亮度: min={gray.min()} max={gray.max()} mean={gray.mean():.1f}")
        print(f"  已保存: {fname}")

        # 尝试所有检测方式
        CHESSBOARD = (3, 3)
        found_any = False

        # 原始灰度
        found, corners = cv2.findChessboardCorners(gray, CHESSBOARD, 0)
        if found:
            print(f"  [OK] 原始灰度: 检测到角点!")
            found_any = True

        # CLAHE增强
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        found, corners = cv2.findChessboardCorners(enhanced, CHESSBOARD, 0)
        if found:
            print(f"  [OK] CLAHE增强: 检测到角点!")
            found_any = True

        # 高斯模糊 + CLAHE
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        enhanced2 = clahe.apply(blurred)
        found, corners = cv2.findChessboardCorners(enhanced2, CHESSBOARD, 0)
        if found:
            print(f"  [OK] 模糊+CLAHE: 检测到角点!")
            found_any = True

        # 自适应阈值
        adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 51, 5)
        cv2.imwrite(f"debug_adaptive_{i}.jpg", adaptive)
        found, corners = cv2.findChessboardCorners(adaptive, CHESSBOARD, 0)
        if found:
            print(f"  [OK] 自适应阈值: 检测到角点!")
            found_any = True

        # Otsu二值化
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cv2.imwrite(f"debug_otsu_{i}.jpg", otsu)
        found, corners = cv2.findChessboardCorners(otsu, CHESSBOARD, 0)
        if found:
            print(f"  [OK] Otsu二值化: 检测到角点!")
            found_any = True

        # 反转Otsu
        _, otsu_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        found, corners = cv2.findChessboardCorners(otsu_inv, CHESSBOARD, 0)
        if found:
            print(f"  [OK] 反转Otsu: 检测到角点!")
            found_any = True

        # 试试其他尺寸 (OpenCV要求 > 2)
        for sz in [(3, 3), (4, 4), (5, 5)]:
            found, corners = cv2.findChessboardCorners(enhanced, sz, 0)
            if found:
                print(f"  [OK] 检测到角点! (pattern={sz})")
                found_any = True

        # 边缘检测看看
        edges = cv2.Canny(gray, 50, 150)
        cv2.imwrite(f"debug_edges_{i}.jpg", edges)

        if not found_any:
            print(f"  [FAIL] 所有方法都未检测到角点")
            print(f"    请查看 debug_frame_{i}.jpg 确认:")
            print(f"    1. 标定板是否在画面中?")
            print(f"    2. 图像是否清晰(不模糊)?")
            print(f"    3. 黑白对比是否明显?")

    cam.disconnect()
    print("\n诊断完成，请查看保存的 debug_*.jpg 文件")


def main():
    parser = argparse.ArgumentParser(description="相机A诊断")
    parser.add_argument("--cam", action="store_true", help="像素格式/曝光诊断（默认）")
    parser.add_argument("--board", action="store_true", help="标定板角点检测诊断")
    args = parser.parse_args()

    if args.board:
        diag_board()
    else:
        diag_camera()


if __name__ == "__main__":
    main()