# -*- coding: utf-8 -*-
"""
YOLO训练数据采集脚本
交互式采集，不需要修改脚本
"""

import argparse
import os
import sys
import time
import numpy as np
import cv2

# 将项目根目录加入模块搜索路径（本文件位于 src/data/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import DATASET_DIR  # noqa: E402
from src.cameras import create_camera  # noqa: E402


def ensure_color(cam):
    """兼容旧调用点的薄封装：逻辑已迁入 HikVisionCamera.ensure_color()。"""
    return cam.ensure_color()


def collect_class(cam, output_dir, class_name, min_count=10):
    """采集单个类别：GUI 窗口按空格拍照、q 结束，返回采集张数。"""
    existing = [f for f in os.listdir(output_dir) if f.startswith(class_name + "_")]
    start_idx = len(existing)
    if start_idx > 0:
        print(f"  [{class_name}] 已存在 {start_idx} 张，继续添加")

    captured = 0
    cv2.namedWindow("Capture", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Capture", 960, 720)
    try:
        while True:
            frame = cam.get_frame()
            if frame is None:
                continue

            display = frame.copy()
            cv2.putText(display, f"Class: {class_name}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, f"Captured: {start_idx + captured}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, "SPACE=capture  q=next class", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
            cv2.imshow("Capture", display)

            key = cv2.waitKey(30) & 0xFF
            if key == ord(' '):
                filename = f"{class_name}_{start_idx + captured:04d}.jpg"
                cv2.imwrite(os.path.join(output_dir, filename), frame)
                captured += 1
                print(f"  [{class_name}] {start_idx + captured} 张: {filename}")
            elif key == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    return captured


def main():
    parser = argparse.ArgumentParser(
        description="GeYolo YOLO 训练数据采集（默认不连接相机）")
    parser.add_argument("--connect-camera", action="store_true",
                        help="显式连接 config/cameras.json 中的 primary_2d 相机")
    parser.add_argument("classes", nargs="*",
                        help="采集类别前缀；多物同屏可使用 multi")
    args = parser.parse_args()

    if not args.connect_camera:
        parser.print_help()
        print("\n未指定 --connect-camera，未连接相机。导入图片/文件夹及离线整理不受影响。")
        return

    print("=" * 60)
    print("YOLO训练数据采集")
    print("=" * 60)

    # 创建输出目录
    output_dir = os.path.join(DATASET_DIR, "images")
    os.makedirs(output_dir, exist_ok=True)

    # 连接相机（型号与参数取自 config/cameras.json 的 primary_2d）
    # ⚠ 训练采集与 main_system.py 推理必须用同一 color_boost，两处都读同一份配置
    cam = create_camera("primary_2d")
    if not cam.connect():
        return
    if not ensure_color(cam):
        return
    # 固定全部相机参数：关闭自动曝光/增益/白平衡，固定曝光/增益/白平衡比例/Gamma
    # 不依赖 MVS 客户端设置；颜色偏了只调 balance 元组即可
    cam.apply_fixed_settings(exposure_us=18000, gain_db=10.0)

    # 命令行传入类别: python -m src.data.collect --connect-camera red_ball blue_cube
    # 多物同屏场景用 multi 当前缀: python -m src.data.collect --connect-camera multi
    # （文件名前缀仅用于命名/统计，训练类别由 labelImg 标注的 XML 类名决定）
    classes = args.classes
    if classes:
        print(f"\n命令行模式，采集类别: {classes}")
        print("操作: 空格=拍照  q=切下一类")
        total = 0
        for cls in classes:
            n = collect_class(cam, output_dir, cls)
            total += n
            print(f"[{cls}] 采集完成，共 {n} 张")
        cam.disconnect()
        print(f"\n共采集 {total} 张，保存位置: {os.path.abspath(output_dir)}")
        return

    print("\n采集说明:")
    print("  - 每类建议 20-30 张（不是50张！）")
    print("  - 关键是多样性：不同光照、角度、背景、遮挡")
    print("  - 同一视角拍 3-5 张就够，别重复拍")
    print("  - 同类不同颜色：如果比赛要区分颜色就分开，不区分就合并")
    print("  - 多物同屏场景：类别名输入 multi 即可，标注时各物体标真实类")
    print("\n操作:")
    print("  - 空格 = 拍照")
    print("  - q = 结束当前类别")
    print("  - Ctrl+C = 退出程序")
    print("=" * 60)

    total_count = 0
    classes_info = []

    while True:
        # 交互式输入类别
        print("\n" + "-" * 60)
        class_name = input("请输入类别名称 (例如: blue_cube, pen, 直接回车退出): ").strip()

        if not class_name:
            print("未输入类别，退出采集")
            break

        print(f"\n开始采集 [{class_name}]")
        captured = collect_class(cam, output_dir, class_name)
        total_count += captured
        classes_info.append((class_name, captured))
        print(f"\n[{class_name}] 采集完成，共 {captured} 张")
    
    cam.disconnect()
    
    # 统计结果
    print("\n" + "=" * 60)
    print("采集完成！")
    print("=" * 60)
    print(f"\n共采集 {total_count} 张图像:")
    for cls, count in classes_info:
        print(f"  {cls}: {count} 张")
    
    print(f"\n保存位置: {os.path.abspath(output_dir)}")
    
    if total_count > 0:
        print("\n下一步:")
        print("  1. 标注: labelImg dataset/images")
        print("  2. 训练: python train.py")


if __name__ == "__main__":
    main()
