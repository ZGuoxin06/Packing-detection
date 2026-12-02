# -*- coding: utf-8 -*-
"""
2D 尺寸测量（自动检测方形 + 亚像素角点 + 自动量边长）
=======================================================
用途: 在相机A(2D)画面上自动检测最大的方形物体（cube 顶面），用亚像素角点
     精化四个顶点，再通过手眼标定（像素 → 机器人坐标 mm）求出四边真实长度。

原理:
    1. 饱和度分割(优先, 彩色cube vs 中性背景) + Canny 边缘(兜底) → findContours 找最大四边形
    2. cornerSubPix 亚像素精化四个角点（精度约 0.1px）
    3. 角点排序(左上/右上/右下/左下) → pixel_to_robot 转机器人坐标(mm) → 四边欧氏距离

使用:
    python -m src.measure.length_measure                       # 加载 handeye_calibration.npy
    python -m src.measure.length_measure --ref-mm 30           # 无手眼时，放已知30mm方形参照物自动标定比例
    python -m src.measure.length_measure --canny-lo 50 --canny-hi 150   # 手动定Canny阈值

操作:
    s = 打印当前测量到控制台    q = 退出

注意:
    - 相机须与手眼标定同分辨率(2592×1944)；物体平贴台面最准
    - 检测的是画面里"面积最大的四边形"，请保证台面上只有被测 cube 一个方形物
    - 控制台 s 快照会打印四边长度 + 均值 + 对边差（对边差小=更接近正方形）
"""

import argparse
import os
import sys

import cv2
import numpy as np

# 项目根目录（本文件位于 src/measure/ 下；打包后取 exe 所在目录）
if getattr(sys, "frozen", False):
    PROJECT_ROOT = os.path.dirname(os.path.abspath(sys.executable))
else:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.cameras import create_camera  # noqa: E402
from src.calibration import HandEyeCalibrator  # noqa: E402

try:
    from src.data.collect import ensure_color
except Exception:
    ensure_color = None

DEFAULT_HANDEYE = os.path.join(PROJECT_ROOT, "handeye_calibration.npy")
DISPLAY_WIDTH = 960


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _order_points(pts):
    """把 4 个角点排序为 [左上, 右上, 右下, 左下]。"""
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    order = np.array([
        pts[np.argmin(s)],      # 左上 (x+y 最小)
        pts[np.argmin(diff)],   # 右上 (y-x 最小)
        pts[np.argmax(s)],      # 右下 (x+y 最大)
        pts[np.argmax(diff)],   # 左下 (y-x 最大)
    ])
    return order


_SQUARE_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def _quad_from_mask(mask, gray, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    corners = None
    for c in contours[:8]:
        if cv2.contourArea(c) < min_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            corners = approx.reshape(-1, 1, 2).astype(np.float32)
            break
    if corners is None:
        big = contours[0]
        if cv2.contourArea(big) >= min_area:
            corners = cv2.boxPoints(cv2.minAreaRect(big)).reshape(-1, 1, 2).astype(np.float32)
    if corners is None:
        return None
    h, w = gray.shape[:2]
    margin = 12
    x_hi = max(margin, w - 1 - margin)
    y_hi = max(margin, h - 1 - margin)
    corners[:, :, 0] = np.clip(corners[:, :, 0], margin, x_hi)
    corners[:, :, 1] = np.clip(corners[:, :, 1], margin, y_hi)
    try:
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), _SQUARE_CRITERIA)
    except cv2.error:
        refined = corners
    if refined is None:
        refined = corners
    return _order_points(refined.reshape(-1, 2))


def detect_square_corners(image, min_area=5000, sat_thresh=60,
                          canny_lo=None, canny_hi=None):
    """检测彩色图像中最大的方形，返回排序后的 4 角点像素坐标 (4,2) 或 None。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    s = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, m = cv2.threshold(s, sat_thresh, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if canny_lo is None or canny_hi is None:
        med = float(np.median(blur))
        lo = int(max(10, med * 0.66))
        hi = int(min(255, med * 1.33))
    else:
        lo, hi = canny_lo, canny_hi
    hi = max(hi, lo + 1)
    edges = cv2.dilate(cv2.Canny(blur, lo, hi), kernel)

    for mask in (m, edges):
        pts = _quad_from_mask(mask, gray, min_area)
        if pts is not None:
            return pts
    return None


class AutoSquareMeasurer:
    def __init__(self, cam, calib=None, mm_per_px=None, ref_mm=None,
                 canny_lo=None, canny_hi=None, min_area=5000, sat_thresh=60):
        self.cam = cam
        self.calib = calib
        self.mm_per_px = mm_per_px
        self.ref_mm = ref_mm
        self.canny_lo = canny_lo
        self.canny_hi = canny_hi
        self.min_area = min_area
        self.sat_thresh = sat_thresh
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        self.win = "Square Measure"
        self.last_edges = None
        self.last_points = None

    def _detect(self, frame):
        return detect_square_corners(frame, min_area=self.min_area,
                                     sat_thresh=self.sat_thresh,
                                     canny_lo=self.canny_lo,
                                     canny_hi=self.canny_hi)

    def _edges_mm(self, pts):
        if self.calib is not None:
            robo = [self.calib.pixel_to_robot(float(u), float(v)) for u, v in pts]
            return [_dist(robo[i], robo[(i + 1) % 4]) for i in range(4)]
        px = [_dist(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        if self.mm_per_px is None:
            if not self.ref_mm:
                return None
            self.mm_per_px = self.ref_mm / (sum(px) / 4.0)
            print(f"[标定] 参照 {self.ref_mm:.1f}mm → {self.mm_per_px:.6f} mm/px")
        return [p * self.mm_per_px for p in px]

    def _draw(self, frame, pts, edges):
        scale = DISPLAY_WIDTH / frame.shape[1]
        disp = cv2.resize(frame, (DISPLAY_WIDTH,
                                  int(frame.shape[0] * DISPLAY_WIDTH / frame.shape[1])))
        cv2.putText(disp, "auto square measure | s=snapshot q=quit",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if pts is None:
            return disp

        sc = np.array([[int(p[0] * scale), int(p[1] * scale)] for p in pts])
        cv2.polylines(disp, [sc], True, (0, 255, 0), 2)
        for p in sc:
            cv2.circle(disp, tuple(p), 5, (0, 0, 255), -1)

        if edges is not None:
            labels = ["T", "R", "B", "L"]
            for i in range(4):
                a = sc[i]
                b = sc[(i + 1) % 4]
                mid = (int((a[0] + b[0]) / 2), int((a[1] + b[1]) / 2))
                cv2.putText(disp, f"{labels[i]}={edges[i]:.1f}", mid,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            mean = float(np.mean(edges))
            cv2.putText(disp, f"mean={mean:.2f}mm", (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return disp

    def run(self):
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        print("自动方形测量已启动：s=打印快照  q=退出")
        while True:
            frame = self.cam.get_frame()
            if frame is None:
                continue
            pts = self._detect(frame)
            edges = None
            if pts is not None:
                edges = self._edges_mm(pts)
                if edges is None:
                    pts = None
                else:
                    self.last_edges = edges
                    self.last_points = pts
            disp = self._draw(frame, self.last_points if pts is None else pts,
                              self.last_edges if pts is None else edges)
            cv2.imshow(self.win, disp)
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self._snapshot()
        cv2.destroyWindow(self.win)

    def _snapshot(self):
        if not self.last_edges:
            print("[快照] 尚未检测到方形")
            return
        e = self.last_edges
        mean = float(np.mean(e))
        opp = abs(e[0] - e[2])
        print("=" * 40)
        print(f"四边: 上{e[0]:.2f}  右{e[1]:.2f}  下{e[2]:.2f}  左{e[3]:.2f} mm")
        print(f"均值: {mean:.2f} mm   对边差(上-下): {opp:.2f} mm")
        print("=" * 40)


def main():
    parser = argparse.ArgumentParser(description="2D 尺寸测量（自动方形+亚像素）")
    parser.add_argument("--handeye", default=DEFAULT_HANDEYE,
                        help="手眼标定 npy 路径")
    parser.add_argument("--ref-mm", type=float, default=None,
                        help="无手眼标定时，放一个已知边长的方形参照物(mm)自动标定比例")
    parser.add_argument("--exposure", type=int, default=18000, help="曝光(us)")
    parser.add_argument("--gain", type=float, default=10.0, help="增益(dB)")
    parser.add_argument("--canny-lo", type=int, default=None, help="Canny 低阈值(默认自动)")
    parser.add_argument("--canny-hi", type=int, default=None, help="Canny 高阈值(默认自动)")
    parser.add_argument("--min-area", type=int, default=5000,
                        help="最小轮廓面积(px^2)，过滤噪声")
    parser.add_argument("--sat-thresh", type=int, default=60,
                        help="饱和度分割阈值(0-255)，调低更容易框住暗色/低饱和 cube")
    args = parser.parse_args()

    cam = create_camera("primary_2d")
    if not cam.connect():
        print("相机A连接失败")
        return
    if ensure_color is not None:
        ensure_color(cam)
    cam.apply_fixed_settings(exposure_us=args.exposure, gain_db=args.gain)
    print(f"相机分辨率: {cam.width}x{cam.height}")
    if (cam.width, cam.height) != (2592, 1944):
        print("⚠ 分辨率非 2592x1944，测量可能不准（须与手眼标定一致）")

    calib = None
    if os.path.isfile(args.handeye):
        calib = HandEyeCalibrator()
        try:
            calib.load_calibration(args.handeye, cam=cam)
            print(f"已加载手眼标定: {args.handeye}")
        except Exception as e:
            print(f"加载手眼标定失败: {e}")
            calib = None
    if calib is None and not args.ref_mm:
        print("[错误] 缺少手眼标定且未提供 --ref-mm，无法换算真实长度。")
        print("  方案1: 先跑手眼标定生成 handeye_calibration.npy")
        print("  方案2: 放一个已知边长的方形参照物，加 --ref-mm <边长mm>")
        cam.disconnect()
        return

    meas = AutoSquareMeasurer(cam, calib=calib, ref_mm=args.ref_mm,
                              canny_lo=args.canny_lo, canny_hi=args.canny_hi,
                              min_area=args.min_area, sat_thresh=args.sat_thresh)
    try:
        meas.run()
    except KeyboardInterrupt:
        pass
    finally:
        cam.disconnect()


if __name__ == "__main__":
    main()