# -*- coding: utf-8 -*-
"""海康连续取帧诊断：连拍 10 帧，判断相机层是否正常。"""
import sys
import time

sys.path.insert(0, ".")

from src.cameras.camera_hikvision import HikVisionCamera


def main():
    cam = HikVisionCamera(width=2592, height=1944, color_boost=1.5)
    if not cam.connect():
        print("[诊断] 连接失败，请关闭 MVS 客户端后重试")
        return 1
    cam.apply_fixed_settings(exposure_us=20000, gain_db=10.0)

    print("开始连续取 10 帧...")
    ok = 0
    for i in range(10):
        t0 = time.time()
        frame = cam.get_frame()
        dt = time.time() - t0
        if frame is None:
            print(f"第{i + 1:2d}帧  失败  (阻塞 {dt:.2f}s)")
        else:
            ok += 1
            print(f"第{i + 1:2d}帧  成功  {frame.shape}  (阻塞 {dt:.2f}s)")

    cam.disconnect()
    print(f"\n结果: 成功 {ok}/10")
    if ok < 10:
        print("→ 相机层不能连续出帧，问题在相机/SDK（继续查驱动或参数）")
    else:
        print("→ 相机层正常，问题在 UI 预览线程抢帧（已调慢预览频率）")
    return 0


if __name__ == "__main__":
    sys.exit(main())