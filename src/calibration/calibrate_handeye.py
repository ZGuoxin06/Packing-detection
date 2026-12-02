# -*- coding: utf-8 -*-
"""
手眼标定模块（标定类 + 交互式标定脚本）
=========================================
用途: 建立 相机A像素坐标 ↔ 机械臂基座坐标 (X, Y) 的仿射变换。
     标定结果保存为 handeye_calibration.npy，也可按 profile 分键保存。

本文件合并了原 handeye.py（HandEyeCalibrator 类）、chessboard.py（棋盘格检测）与
9点标定档案转换逻辑，统一为标定的唯一模块。机械臂只读反馈用于记录位姿，
运动始终由操作者在现场完成，本脚本不发送运动指令。

默认流程（棋盘格9点标定，机械臂手动移动）:
    1. 显式加 --connect-camera 连接相机A；显式加 --connect-robot-feedback
       只读机械臂位姿，不加则记录时手动输入坐标
    2. Calibration Board 窗口实时预览（显示亮度 BRIGHT，太暗按 + 加曝光/太亮按 -）
    3. 画面清晰后按 r 自动检测 3×3 内角点（网格规则性校验剔除误检）；
       检测不出按 m 手动点标定板 4 外角 A(左上)/B(右上)/C(右下)/D(左下) 插值得 9 点
    4. 空格确认角点 → HandEye Calibration 窗口示教（红色高亮当前待对准点）
    5. 操作者在现场移动机械臂，让末端工具尖对准当前角点；停稳后按空格记录
    6. 依次对准 9 个角点（记录 角点像素 + 机械臂实际坐标）
    7. 9点采完自动计算仿射变换 + 逐点误差 + 精度验证
    8. 保存 handeye_calibration.npy

按键 (角点确认窗口 Calibration Board):
    +/-          = 曝光 ±10ms（画面暗/亮实时调，状态栏显示当前曝光与亮度）
    r            = 自动检测棋盘格角点（检测期间画面暂停数秒属正常）
    空格          = 确认角点，进入示教
    m            = 改手动模式，点击标定板 4 外角 A/B/C/D
    z            = 撤销上一个手点的外角
    ESC          = 退出

按键 (9点模式 HandEye Calibration):
    空格          = 记录当前点（像素=棋盘格角点, 机械臂=只读反馈或手动输入）
    r            = 重录当前点
    q            = 提前完成（>=7点可计算）
    ESC          = 退出
    验证模式内   : 点击任意位置显示换算的机器人坐标, ESC 退出

使用:
    # 默认只显示帮助/执行离线档案操作，不自动连接相机或机械臂
    python -m src.calibration.calibrate_handeye                    # 查看参数与离线说明
    python -m src.calibration.calibrate_handeye --connect-camera   # 连接相机A，手动输入臂坐标
    python -m src.calibration.calibrate_handeye --connect-camera --connect-robot-feedback
                                                                   # 连接相机A并只读机械臂反馈
    python -m src.calibration.calibrate_handeye --manual --connect-camera
                                                                   # 手动交互采集模式
    python -m src.calibration.calibrate_handeye --connect-camera --ip 192.168.10.200
    python -m src.calibration.calibrate_handeye --connect-camera --redo 3,5
        # 前提: 已跑过一次完整标定(自动存档 calibration_data/handeye_points.json), 标定板仍在原位
    # 9点标定 XML 转换模式（NPointCalib XML → npy，不需相机/机械臂）:
    python -m src.calibration.calibrate_handeye --xml              # 自动选 calibration_data 最新 *.xml
    python -m src.calibration.calibrate_handeye --xml 2D_calibration.xml   # 指定 XML
    python -m src.calibration.calibrate_handeye --list             # 只列出 XML 概要

只读反馈说明 (--connect-robot-feedback):
    标志仅允许脚本读取当前机械臂位姿，不发送运动或拖拽指令。
    操作者在现场移动末端工具尖对准当前高亮红角点，停稳后按空格记录。
    反馈不可用时改为手动输入坐标；相机与机械臂地址均取自各自配置文件或参数。

注意:
    - 标定板必须固定不动；9个角点末端工具尖保持同一高度（都贴台面）
    - 标定工具尖固定在末端同一位置，仿射变换会把固定偏移吸收进矩阵
    - 相机分辨率若改变，必须重新标定（像素坐标会变）
"""

import argparse
import glob
import json
import os
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import List, Tuple

import cv2
import numpy as np

# 项目根目录（本文件位于 src/calibration/ 下；打包后取 exe 所在目录）
if getattr(sys, "frozen", False):
    PROJECT_ROOT = os.path.dirname(os.path.abspath(sys.executable))
else:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

# MVS SDK 路径注入由 camera_hikvision 统一负责（随包导入完成）
from src.cameras import create_camera  # noqa: E402

OUTPUT_FILE = os.path.join(PROJECT_ROOT, "handeye_calibration.npy")
HANDEYE_DIR = os.path.join(PROJECT_ROOT, "calibration_data", "handeye")


def resolve_output_file(profile="default"):
    """标定档案落盘位置。

    default 继续写根目录 handeye_calibration.npy —— main_system.py、各脚本与
    既有档案全部照旧，不做迁移；其它 profile 分文件存放，供多相机共存。
    """
    if not profile or str(profile) == "default":
        return OUTPUT_FILE
    safe = re.sub(r"[^0-9A-Za-z_.-]", "_", str(profile))
    os.makedirs(HANDEYE_DIR, exist_ok=True)
    return os.path.join(HANDEYE_DIR, f"{safe}.npy")


def build_meta(cam=None, profile="default", source="gui"):
    """档案指纹：相机分辨率 + 像素格式 + 归属 profile。

    cam 为 None 或 SDK 不可用（pixel_format_name 返回 unknown）时相应字段留
    0/unknown，check_meta 会跳过该项而不是误判。
    """
    meta = {"profile": str(profile or "default"), "source": source,
            "width": 0, "height": 0, "pixel_format": "unknown"}
    if cam is not None:
        meta["width"] = int(getattr(cam, "width", 0) or 0)
        meta["height"] = int(getattr(cam, "height", 0) or 0)
        fn = getattr(cam, "pixel_format_name", None)
        if callable(fn):
            meta["pixel_format"] = str(fn())
    return meta


def _save_archive(filepath: str, data: dict) -> None:
    target = os.path.abspath(filepath)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".handeye-", suffix=".npy", dir=os.path.dirname(target))
    os.close(fd)
    try:
        np.save(tmp, data)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _archive_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _archive_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_archive_value(v) for v in value]
    return value


def save_se3_result(filepath: str, se3_dict: dict, meta: dict = None) -> None:
    """同一 npy 内只替换 se3 键；仿射矩阵与其它既有键逐值保留。"""
    if not isinstance(se3_dict, dict):
        raise TypeError("se3_dict 必须是字典")
    data = {}
    if os.path.isfile(filepath):
        existing = np.load(filepath, allow_pickle=True).item()
        if not isinstance(existing, dict):
            raise RuntimeError(f"标定档案格式错误: {filepath}")
        data.update(existing)
    data['se3'] = _archive_value(se3_dict)
    if meta:
        old_meta = data.get('meta') if isinstance(data.get('meta'), dict) else {}
        data['meta'] = {**old_meta, **_archive_value(meta)}
    _save_archive(filepath, data)
    print(f"SE(3) 标定结果已保存: {filepath}")


def check_meta(data, cam=None, filepath=""):
    """加载前校验：无指纹 → 告警放行（兼容现有旧档案）；指纹不符 → 抛错。"""
    meta = data.get("meta") if isinstance(data, dict) else None
    name = os.path.basename(filepath)
    if not isinstance(meta, dict):
        print(f"[警告] {name} 无相机指纹（旧档案）。换过相机或分辨率请重新标定。")
        return True
    if cam is None:
        print(f"[提示] 未提供相机，跳过 {name} 的指纹校验")
        return True

    now = build_meta(cam=cam, profile=meta.get("profile", "default"))
    bad = []
    for key in ("width", "height"):
        if meta.get(key) and now[key] and meta[key] != now[key]:
            bad.append(f"{key} {meta[key]}→{now[key]}")
    saved_fmt, cur_fmt = meta.get("pixel_format"), now["pixel_format"]
    if (saved_fmt and cur_fmt and saved_fmt != "unknown"
            and cur_fmt != "unknown" and saved_fmt != cur_fmt):
        bad.append(f"像素格式 {saved_fmt}→{cur_fmt}")
    if bad:
        raise RuntimeError(
            f"手眼标定档案与当前相机不符（{'，'.join(bad)}）: {name}\n"
            f"  仿射矩阵以原始像素为单位，沿用旧档案会按像素比例线性偏掉，"
            f"请重新标定该相机。")
    return True


MIN_POINTS = 7          # 少于7点误差不可靠，建议9-12点
RECOMMEND_SPAN = 500    # 建议点跨度(像素)，跨度太小仿射矩阵不稳

# 原始点对存档（像素+机器人坐标），供 --redo 重录指定点后整合重算
POINTS_FILE = os.path.join(PROJECT_ROOT, "calibration_data", "handeye_points.json")

# ---- 9点标定 XML 转换模式（原 calibrate_9point.py 并入） ----
CALIB_DIR = os.path.join(PROJECT_ROOT, "calibration_data")
XML_MIN_POINTS = 3      # XML 转换: 仿射最少 3 点，正常应为 9 点
WARN_MEAN_ERR = 2.0     # 平均误差超过该值(mm)认为不合格


# ======================================================================
# 棋盘格角点检测工具
# ======================================================================
# 网格规则性阈值: 3×3 内角点对理想仿射网格的 RMS 残差(px)。
# 相机近垂直俯视时真角点残差 <2px；误检（匹配到错误图案）常见 30px+，
# 单点偏 50px 的 LSQ 残差约 12px（拟合会吸收一部分偏差）。
GRID_RMS_WARN = 5.0    # 超过则打印警告，提示人工核对/手动点四角
GRID_RMS_FAIL = 12.0   # 超过则视为误检，继续尝试下一策略


def grid_regularity_rms(corners, pattern_size):
    """计算角点对理想仿射网格 p(i,j)=O+i*U+j*V 的最小二乘残差 RMS(px)。

    用于剔除 findChessboardCorners(SB) 的误检: 真棋盘格角点必近似规则网格，
    误检点往往个别角点偏离几十像素。注意: 8 种对称排列的 RMS 相同（仿射拟合
    对旋转/镜像封闭），故这里不做顺序归一，图像阅读顺序统一由 to_reading_order 处理。
    """
    pts = corners.reshape(-1, 2).astype(np.float64)
    w, h = pattern_size
    if len(pts) != w * h:
        return np.inf, pts
    # 检测返回的行优先顺序可能从棋盘任一角开始（8 种对称），全部拟合取残差最小
    perms = [                                # (i,j) → 变换后的索引
        lambda i, j: (i, j),                        # 原序
        lambda i, j: (w - 1 - i, h - 1 - j),        # 旋转180
        lambda i, j: (w - 1 - i, j),                # 水平镜像
        lambda i, j: (i, h - 1 - j),                # 垂直镜像
    ]
    if w == h:                               # 方形网格才有的 4 种
        perms += [
            lambda i, j: (j, i),                     # 转置
            lambda i, j: (w - 1 - j, h - 1 - i),     # 反转置
            lambda i, j: (h - 1 - j, i),             # 旋转90
            lambda i, j: (j, w - 1 - i),             # 旋转270
        ]
    best = (np.inf, None)
    for perm in perms:
        idx = [perm(i, j) for j in range(h) for i in range(w)]
        A = np.array([[i, j, 1.0] for i, j in idx])       # (N,3)
        sol, *_ = np.linalg.lstsq(A, pts, rcond=None)
        pred = A @ sol
        rms = float(np.sqrt(np.mean(np.sum((pred - pts) ** 2, axis=1))))
        if rms < best[0]:
            order = np.argsort([j * w + i for i, j in idx])
            best = (rms, pts[order])
    return best


def to_reading_order(pts):
    """把 3×3 网格点统一排成画面阅读顺序: 1-3 上排、4-6 中排、7-9 下排（5 为中心）。

    检测器返回的行优先起点随棋盘放置方向（旋转/镜像）变化，画面上可能
    7-9 在上、1-3 在下。这里按图像坐标重排: 先按 v(行)升序切 3 行，
    行内按 u(列)升序（要求棋盘大致放正、行间 v 不交错——常规放置即满足）。
    点序不影响标定结果（仿射拟合与点序无关），仅统一画面编号便于核对。
    """
    pts = sorted(pts, key=lambda p: p[1])
    rows = [sorted(pts[k:k + 3], key=lambda p: p[0]) for k in (0, 3, 6)]
    return [p for row in rows for p in row]


def find_corners(image, pattern_size, save_debug=False):
    """
    查找棋盘格角点，多重策略（按成功率排序），每个候选均做网格规则性校验。

    Args:
        image: BGR图像
        pattern_size: 内角点数 (宽, 高)
        save_debug: 全部失败时是否保存调试图

    Returns:
        (found, corners): found 是否检测到; corners 为角点或 None
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    candidates = []   # [(rms, corners, 策略名)]

    def accept(corners_raw, name):
        """亚像素化 + 规则性校验 + 画面阅读顺序统一，通过返回 True（结果已入 candidates）"""
        refined = cv2.cornerSubPix(gray, corners_raw, (11, 11), (-1, -1), criteria)
        rms, ordered = grid_regularity_rms(refined, pattern_size)
        if rms >= GRID_RMS_FAIL:
            print(f"    [策略{name}] 检出但网格不规则(RMS={rms:.1f}px)，疑误检，跳过")
            return False
        ordered = np.array(to_reading_order([tuple(p) for p in ordered]),
                           dtype=np.float32).reshape(-1, 1, 2)
        candidates.append((rms, ordered, name))
        return rms < GRID_RMS_WARN   # 规则 → 直接采用；临界 → 再试其他策略对比

    # 策略0: SB + 半采样（最快且实测有效，2592x1944 大图先缩半再找）
    if hasattr(cv2, "findChessboardCornersSB"):
        try:
            small = cv2.resize(gray, None, fx=0.5, fy=0.5)
            found, corners = cv2.findChessboardCornersSB(
                small, pattern_size, cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY)
            if found and accept(corners * 2.0, "0-SB半采样"):
                return True, candidates[-1][1]
        except cv2.error:
            pass

    # 策略1: 自适应阈值（经典法，暗光下常有效）
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 51, 5)
    found, corners = cv2.findChessboardCorners(adaptive, pattern_size, cv2.CALIB_CB_FAST_CHECK)
    if found and accept(corners, "1-自适应"):
        return True, candidates[-1][1]

    # 策略2: Otsu 二值化
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    found, corners = cv2.findChessboardCorners(otsu, pattern_size, cv2.CALIB_CB_FAST_CHECK)
    if found and accept(corners, "2-Otsu"):
        return True, candidates[-1][1]

    # 策略3: SB 全图（不用 EXHAUSTIVE，500万像素下 EXHAUSTIVE 过慢；
    #          半采样策略0已兜住大部分场景，这里仅备选）
    if hasattr(cv2, "findChessboardCornersSB"):
        try:
            found, corners = cv2.findChessboardCornersSB(
                gray, pattern_size, cv2.CALIB_CB_ACCURACY)
            if found and accept(corners, "3-SB全图"):
                return True, candidates[-1][1]
        except cv2.error:
            pass

    # 策略4: 直接 CLAHE（备选）
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    found, corners = cv2.findChessboardCorners(
        enhanced, pattern_size,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    )
    if found and accept(corners, "4-CLAHE"):
        return True, candidates[-1][1]

    # 策略5: 高斯模糊 + CLAHE（最后备选）
    enhanced2 = clahe.apply(blurred)
    found, corners = cv2.findChessboardCorners(
        enhanced2, pattern_size,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    )
    if found and accept(corners, "5-模糊CLAHE"):
        return True, candidates[-1][1]

    # 无"规则"结果，但有临界候选（RMS 介于 WARN~FAIL）→ 取残差最小者并警告
    if candidates:
        rms, corners, name = min(candidates, key=lambda c: c[0])
        print(f"    [警告] 策略{name} 结果网格欠规则(RMS={rms:.1f}px)，"
              f"请务必在画面核对，位置不对按 m 手动点四角")
        return True, corners

    # 所有策略都失败，保存调试图像
    if save_debug:
        cv2.imwrite("debug_enhanced.jpg", enhanced)
        cv2.imwrite("debug_adaptive.jpg", adaptive)
        cv2.imwrite("debug_otsu.jpg", otsu)
        print("    已保存调试图: debug_enhanced.jpg, debug_adaptive.jpg, debug_otsu.jpg")

    return False, None


def prepare_object_points(pattern_size: Tuple[int, int], square_size: float) -> np.ndarray:
    """
    生成棋盘格角点的3D世界坐标 (用于标定)

    Args:
        pattern_size: 内角点数 (宽, 高)
        square_size: 方格边长 (mm)

    Returns:
        objp: (N, 3) 世界坐标, 单位与 square_size 一致
    """
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    return objp * square_size


# ======================================================================
# HandEyeCalibrator（像素 → 机器人坐标）
# ======================================================================
class HandEyeCalibrator:
    """手眼标定器"""

    def __init__(self):
        """初始化标定器"""
        self.transform_matrix = None  # 3x3 仿射变换矩阵
        self.pixel_to_mm_scale = 1.0  # 像素到毫米的缩放比例

    def calibrate_9point(self, pixel_points: List[Tuple[float, float]],
                         robot_points: List[Tuple[float, float]]):
        """
        9点标定法

        Args:
            pixel_points: 像素坐标列表 [(u1,v1), (u2,v2), ...]
            robot_points: 机器人坐标列表 [(x1,y1), (x2,y2), ...]

        Returns:
            success: bool
        """
        if len(pixel_points) < 3:
            print(f"错误: 至少需要3个标定点, 当前只有 {len(pixel_points)} 个")
            return False

        pixel_pts = np.array(pixel_points, dtype=np.float32)
        robot_pts = np.array(robot_points, dtype=np.float32)

        # 计算仿射变换矩阵（≥3点最小二乘拟合；getAffineTransform 只支持恰好3点）
        self.transform_matrix, _ = cv2.estimateAffine2D(pixel_pts, robot_pts)
        if self.transform_matrix is None:
            print("错误: 仿射变换计算失败（点可能共线或坐标异常）")
            return False

        # 计算缩放比例（用于尺寸测量）
        pixel_dist = np.linalg.norm(pixel_pts[1] - pixel_pts[0])
        robot_dist = np.linalg.norm(robot_pts[1] - robot_pts[0])
        self.pixel_to_mm_scale = robot_dist / pixel_dist

        print(f"标定完成: 像素→机器人坐标变换矩阵已计算")
        print(f"缩放比例: {self.pixel_to_mm_scale:.4f} mm/pixel")

        return True

    def pixel_to_robot(self, u: float, v: float) -> Tuple[float, float]:
        """
        像素坐标转机器人坐标

        Args:
            u: 像素x坐标
            v: 像素y坐标

        Returns:
            (x, y): 机器人坐标(mm)
        """
        if self.transform_matrix is None:
            raise RuntimeError("未标定，请先调用 calibrate_9point()")

        # 应用仿射变换
        point = np.array([u, v, 1.0], dtype=np.float32)
        transformed = self.transform_matrix @ point

        return float(transformed[0]), float(transformed[1])

    def pixel_size_to_mm(self, pixel_size: float) -> float:
        """
        像素尺寸转毫米

        Args:
            pixel_size: 像素尺寸

        Returns:
            size_mm: 毫米尺寸
        """
        if self.pixel_to_mm_scale == 0:
            raise RuntimeError("未标定")

        return pixel_size * self.pixel_to_mm_scale

    def save_calibration(self, filepath: str, meta: dict = None):
        """保存仿射参数；同档案已有的 SE(3) 键原样保留。"""
        if self.transform_matrix is None:
            print("错误: 未标定，无法保存")
            return

        data = {}
        if os.path.isfile(filepath):
            existing = np.load(filepath, allow_pickle=True).item()
            if not isinstance(existing, dict):
                raise RuntimeError(f"标定档案格式错误: {filepath}")
            if 'se3' in existing:
                data['se3'] = existing['se3']
        data['transform_matrix'] = self.transform_matrix.tolist()
        data['pixel_to_mm_scale'] = self.pixel_to_mm_scale
        if meta:
            data['meta'] = meta

        _save_archive(filepath, data)
        print(f"标定参数已保存: {filepath}")

    def load_calibration(self, filepath: str, cam=None):
        """加载仿射参数；纯 SE(3) 档案不会被误当作仿射映射。"""
        data = np.load(filepath, allow_pickle=True).item()
        if not isinstance(data, dict) or 'transform_matrix' not in data or 'pixel_to_mm_scale' not in data:
            raise RuntimeError(
                f"档案没有可用的平面仿射映射: {filepath}\n"
                "  它可能只包含 SE(3) 手眼结果；请先完成平面仿射标定，或改用 SE(3) 消费者。")
        check_meta(data, cam=cam, filepath=filepath)
        self.transform_matrix = np.array(data['transform_matrix'])
        self.pixel_to_mm_scale = data['pixel_to_mm_scale']
        print(f"标定参数已加载: {filepath}")


# ======================================================================
# 交互式标定 GUI
# ======================================================================
class CalibrationGUI:
    """采集 + 验证 两阶段交互界面"""

    def __init__(self, cam, robot, scale=0.5, exposure=None):
        self.cam = cam
        self.robot = robot          # None 时手动输入机器人坐标
        self.scale = scale          # 显示缩放（点击坐标 / scale 还原为原始图坐标）
        self.exposure = exposure    # dict {'us': 曝光值}，提供时窗口内 +/- 实时调
        self.points = []            # [(u, v, X, Y)] 原始图坐标 + 机器人坐标
        self.M = None               # 计算后的仿射矩阵 (2x3)
        self.mean_err = None        # 平均重投影误差(mm)，finish() 后有值
        self.max_err = None         # 最大重投影误差(mm)
        self.mouse_pos = None       # 当前鼠标位置（原始图坐标）
        self.mode = "collect"       # collect / verify
        self.running = True
        self.grid_xy = None         # 9点模式: 当前网格点的机械臂坐标(X,Y)，优先于读pose
        self.win = "HandEye Calibration"
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win, self.on_mouse)

    # ---------- 鼠标回调 ----------
    def on_mouse(self, event, x, y, flags, param):
        u, v = int(x / self.scale), int(y / self.scale)
        if event == cv2.EVENT_MOUSEMOVE:
            self.mouse_pos = (u, v)
        elif event == cv2.EVENT_LBUTTONDOWN:
            if self.mode == "collect":
                # 仅旧手动采集模式点击记录；9点示教/重录模式(mode=grid)点击忽略，
                # 否则示教时误点会以"点击像素+当前机械臂位姿"偷录坏点污染拟合
                self.record_point(u, v)
            elif self.mode == "verify" and self.M is not None:
                X, Y = self.M @ np.array([u, v, 1.0])
                print(f"  像素({u},{v}) → 机器人({X:.1f}, {Y:.1f}) mm")

    def record_point(self, u, v):
        """记录一个标定点：9点模式用网格坐标，否则读机械臂坐标（或手动输入）"""
        if self.grid_xy is not None:
            X, Y = self.grid_xy
        elif self.robot is not None:
            pose = self.robot.get_pose()
            if pose is None:
                print("[警告] 未读到机械臂坐标，请确认机械臂已连接、运动停止")
                return
            X, Y = pose[0], pose[1]
        else:
            try:
                X = float(input(f"  像素({u},{v}) → 请输入机器人 X(mm): ").strip())
                Y = float(input("  请输入机器人 Y(mm): ").strip())
            except (ValueError, EOFError):
                print("  输入无效，跳过该点")
                return
        self.points.append((u, v, X, Y))
        print(f"  [{len(self.points)}] 像素({u},{v}) → 机器人({X:.1f}, {Y:.1f})")

    # ---------- 采集阶段（手动模式） ----------
    def run_collect(self):
        self.mode = "collect"       # 本模式点击=记录
        print("=" * 60)
        print("手眼标定 - 采集模式")
        print(f"相机分辨率: {self.cam.width} x {self.cam.height}")
        print(f"已有点: {len(self.points)}  目标: {MIN_POINTS}+ 点（建议 9-12 点）")
        print("  操作: 在现场手动移动机械臂，让末端工具尖对准画面标记点")
        print("        → 停稳后点击画面中工具尖位置记录（连接反馈时自动读位姿）")
        print("        点应覆盖工作区四周和中心，跨度尽量大（>500像素）")
        print("        鼠标左键=记录  r=撤销  c=清空  q=完成")
        print("=" * 60)

        while self.running:
            frame = self.cam.get_frame()
            if frame is None:
                continue

            # 叠加已记录点
            for i, (u, v, X, Y) in enumerate(self.points):
                cv2.drawMarker(frame, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 32, 2)
                cv2.putText(frame, str(i + 1), (u + 16, v - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, f"({X:.0f},{Y:.0f})", (u + 16, v + 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # 顶部信息栏
            cv2.putText(frame, f"Points: {len(self.points)}  r=undo  c=clear  q=done",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if self.robot is not None:
                pose = self.robot.get_pose()
                if pose:
                    cv2.putText(frame, f"Robot X={pose[0]:.1f} Y={pose[1]:.1f} Z={pose[2]:.1f}",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            display = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
            cv2.imshow(self.win, display)

            key = cv2.waitKey(20) & 0xFF
            if key == ord('r'):
                if self.points:
                    self.points.pop()
                    print("  撤销上一个点")
            elif key == ord('c'):
                self.points.clear()
                print("  清空全部，重新采集")
            elif key == ord('q'):
                if len(self.points) < MIN_POINTS:
                    print(f"  点数不足: {len(self.points)} < {MIN_POINTS}，继续采集")
                else:
                    self.finish()
                    if self.M is not None:
                        break
            elif key == 27:
                self.running = False

    def _adjust_exposure(self, delta_us):
        """窗口内实时调曝光（±10ms/次）。标定板不动时曝光变化不影响角点像素坐标。"""
        if self.exposure is None or self.cam is None:
            return
        self.exposure["us"] = int(max(1000, min(1000000, self.exposure["us"] + delta_us)))
        self.cam.set_exposure(self.exposure["us"])

    # ---------- 标准9点标定（画面标点 + 用户手动移动） ----------
    def run_9point(self, pixel_grid):
        """棋盘格9点标定：画面上标出棋盘格 3×3 内角点，操作者手动移动机械臂，
        让末端工具尖逐个对准角点，停稳后按空格记录。

        Args:
            pixel_grid: [(u, v), ...] 棋盘格 9 个内角点(像素坐标)
        """
        self.mode = "grid"          # 示教模式: 点击不记录，只按空格
        print("=" * 60)
        print(f"棋盘格9点标定(手动移动)  相机 {self.cam.width}x{self.cam.height}")
        print("画面已标出棋盘格9个内角点(1-9)。在现场移动机械臂，让末端工具尖")
        print("对准当前高亮(红)角点，停稳后按 [空格] 记录位姿")
        print("      空格=记录  r=重录当前点  q=提前完成(>=7点)  ESC=退出")
        print("=" * 60)

        last_record_t = 0.0         # 空格防抖: 长按自动重复时不连录
        for i, (gu, gv) in enumerate(pixel_grid):
            n_before = len(self.points)
            print(f"\n[目标点 {i + 1}/{len(pixel_grid)}] 像素({gu},{gv}) "
                  f"在现场移动机械臂对准后按空格")

            while True:
                frame = self.cam.get_frame()
                if frame is None:
                    continue

                # 画全部9个目标点：当前点红色高亮，其余灰色
                for j, (u, v) in enumerate(pixel_grid):
                    color = (0, 0, 255) if j == i else (96, 96, 96)
                    cv2.drawMarker(frame, (u, v), color, cv2.MARKER_CROSS, 40, 3)
                    cv2.putText(frame, str(j + 1), (u + 22, v - 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                # 已记录点（绿色）
                for j, (u, v, X, Y) in enumerate(self.points):
                    cv2.drawMarker(frame, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 32, 2)

                # 顶部状态栏
                cv2.putText(frame, f"目标{i + 1}/{len(pixel_grid)}  "
                                   f"[空格]记录 [r]重录 [q]完成 +/-曝光",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # 机械臂当前位姿（实时显示方便对准）
                if self.robot is not None:
                    pose = self.robot.get_pose()
                    if pose:
                        cv2.putText(frame, f"Robot X={pose[0]:.1f} Y={pose[1]:.1f} "
                                           f"Z={pose[2]:.1f}",
                                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    (255, 255, 0), 2)

                display = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
                cv2.imshow(self.win, display)
                key = cv2.waitKey(20) & 0xFF

                if key == 27:
                    self.running = False
                    return
                elif key in (ord('+'), ord('=')):
                    self._adjust_exposure(+10000)
                elif key == ord('-'):
                    self._adjust_exposure(-10000)
                elif key == ord('g'):
                    print("  机械臂移动请在现场手动完成，脚本只记录位姿")
                elif key == ord('r'):
                    if len(self.points) > n_before:
                        self.points.pop()
                        print("  重录当前点")
                elif key == ord('q'):
                    if len(self.points) >= MIN_POINTS:
                        print(f"  提前完成: 已采 {len(self.points)} 点")
                        self.finish()
                        return
                    print(f"  点数不足 {len(self.points)} < {MIN_POINTS}，继续")
                elif key == ord(' '):
                    if time.time() - last_record_t < 0.3:   # 按键自动重复
                        continue
                    # 记录：像素=当前目标点，机械臂=实际位姿
                    if self.robot is not None:
                        pose = self.robot.get_pose()
                        if pose is None:
                            print("[警告] 未读到机械臂坐标，请退出拖拽、确认停稳后再按空格")
                            continue
                        X, Y = pose[0], pose[1]
                    else:
                        try:
                            X = float(input(f"  像素({gu},{gv}) → 请输入X(mm): ").strip())
                            Y = float(input("  请输入Y(mm): ").strip())
                        except (ValueError, EOFError):
                            print("  输入无效，跳过")
                            continue
                    self.points.append((gu, gv, X, Y))
                    last_record_t = time.time()
                    print(f"  [{len(self.points)}] 像素({gu},{gv}) "
                          f"→ 机器人({X:.1f},{Y:.1f})")
                    break       # 进入下一个目标点

        self.finish()

    # ---------- 重录指定点（整合存档重新计算） ----------
    def run_redo(self, pixel_grid, robot_points, redo_indices):
        """只重录指定点，其余点沿用存档坐标，重录后整合重新计算。

        Args:
            pixel_grid: [(u, v), ...] 9 个角点像素坐标（重测获得）
            robot_points: [(X, Y), ...] 9 个点存档的机器人坐标（重录点会被覆盖）
            redo_indices: 需要重录的索引列表（0-based），如 [2, 4]
        """
        self.mode = "grid"          # 重录模式: 点击不记录，只按空格
        print("=" * 60)
        print(f"重录指定点模式  相机 {self.cam.width}x{self.cam.height}")
        print("将重录: " + ", ".join(str(i + 1) for i in redo_indices))
        print("其余点沿用存档坐标。请确保标定板与上次标定时位置一致！")
        print("      在现场移动机械臂对准后按空格记录  ESC=退出")
        print("=" * 60)

        for idx in redo_indices:
            gu, gv = pixel_grid[idx]
            print(f"\n[重录点 {idx + 1}/{len(pixel_grid)}] 像素({gu},{gv}) "
                  f"在现场移动机械臂对准后按空格")

            while True:
                frame = self.cam.get_frame()
                if frame is None:
                    continue

                # 画全部角点：当前重录点红色高亮，其余灰色
                for j, (u, v) in enumerate(pixel_grid):
                    color = (0, 0, 255) if j == idx else (96, 96, 96)
                    cv2.drawMarker(frame, (u, v), color, cv2.MARKER_CROSS, 40, 3)
                    cv2.putText(frame, str(j + 1), (u + 22, v - 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                # 顶部状态栏
                cv2.putText(frame, f"重录点 {idx + 1}/{len(pixel_grid)}  "
                                   f"[空格]记录",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # 机械臂当前位姿
                if self.robot is not None:
                    pose = self.robot.get_pose()
                    if pose:
                        cv2.putText(frame, f"Robot X={pose[0]:.1f} Y={pose[1]:.1f} "
                                           f"Z={pose[2]:.1f}",
                                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    (255, 255, 0), 2)

                display = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
                cv2.imshow(self.win, display)
                key = cv2.waitKey(20) & 0xFF

                if key == 27:
                    self.running = False
                    return
                elif key == ord('g'):
                    print("  机械臂移动请在现场手动完成，脚本只记录位姿")
                elif key == ord(' '):
                    # 记录：像素=当前角点，机械臂=实际位姿
                    if self.robot is not None:
                        pose = self.robot.get_pose()
                        if pose is None:
                            print("[警告] 未读到机械臂坐标，请退出拖拽、确认停稳后再按空格")
                            continue
                        X, Y = pose[0], pose[1]
                    else:
                        try:
                            X = float(input(f"  像素({gu},{gv}) → 请输入X(mm): ").strip())
                            Y = float(input("  请输入Y(mm): ").strip())
                        except (ValueError, EOFError):
                            print("  输入无效，跳过")
                            continue
                    robot_points[idx] = (X, Y)
                    print(f"  [重录完成 {idx + 1}/{len(pixel_grid)}] "
                          f"像素({gu},{gv}) → 机器人({X:.1f}, {Y:.1f})")
                    break

        # 整合全部点：重录点用新坐标，其余沿用存档；像素用最新检测值
        self.points = [
            (pixel_grid[i][0], pixel_grid[i][1],
             float(robot_points[i][0]), float(robot_points[i][1]))
            for i in range(len(robot_points))
        ]
        print(f"\n整合完成: {len(self.points)} 个点")

    # ---------- 计算与保存 ----------
    def finish(self):
        pixel = np.array([[p[0], p[1]] for p in self.points], dtype=np.float32)
        robot = np.array([[p[2], p[3]] for p in self.points], dtype=np.float32)

        self.M, inliers = cv2.estimateAffine2D(pixel, robot)
        if self.M is None:
            print("[错误] 仿射变换计算失败（点可能共线或坐标异常）")
            return

        # 逐点重投影误差
        homo = np.hstack([pixel, np.ones((len(pixel), 1), dtype=np.float32)])
        pred = homo @ self.M.T
        err = np.linalg.norm(pred - robot, axis=1)

        print("\n" + "=" * 60)
        print("标定结果")
        print("=" * 60)
        for i, (p, r, e) in enumerate(zip(self.points, robot, err)):
            print(f"  {i + 1:2d}. 像素({p[0]},{p[1]}) → 机器人({r[0]:.1f},{r[1]:.1f}) "
                  f" 误差 {e:.2f} mm")
        mean_err = float(err.mean())
        max_err = float(err.max())
        self.mean_err, self.max_err = mean_err, max_err
        n_inlier = int(inliers.sum()) if inliers is not None else len(pixel)
        print(f"\n  拟合内点: {n_inlier}/{len(pixel)}")
        print(f"  平均误差: {mean_err:.2f} mm   最大误差: {max_err:.2f} mm   "
              + ("✓ 合格(<2mm)" if mean_err <= 2.0 else "✗ 不合格(>2mm)"))

        # 像素→毫米缩放（仿射矩阵行向量长度均值）
        s1 = np.linalg.norm(self.M[0, :2])
        s2 = np.linalg.norm(self.M[1, :2])
        mm_per_px = (s1 + s2) / 2.0
        print(f"  缩放: {mm_per_px:.4f} mm/pixel")

        # 保存（格式与 HandEyeCalibrator.save_calibration 一致）
        profile = getattr(self.cam, "calib_profile", "default")
        out_file = resolve_output_file(profile)
        data = {
            'transform_matrix': self.M.tolist(),
            'pixel_to_mm_scale': float(mm_per_px),
            'meta': build_meta(cam=self.cam, profile=profile, source="gui"),
        }
        _save_archive(out_file, data)
        print(f"✓ 标定已保存: {out_file}")

        # 保存原始点对（供之后 --redo 重录指定点后整合重算）
        self._save_points_json()

        self.mode = "verify"
        print("\n验证模式: 点击画面任意位置显示换算的机器人坐标, ESC 退出")

    def _save_points_json(self):
        """保存原始点对(pixel+robot)到 JSON，供 --redo 重录整合用。"""
        out = {
            "points": [
                {"pixel": [u, v], "robot": [X, Y]}
                for (u, v, X, Y) in self.points
            ],
        }
        os.makedirs(os.path.dirname(POINTS_FILE), exist_ok=True)
        with open(POINTS_FILE, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"✓ 原始点对已存档: {POINTS_FILE}")

    # ---------- 验证阶段 ----------
    def run_verify(self):
        while True:
            frame = self.cam.get_frame()
            if frame is None:
                continue
            if self.mouse_pos:
                u, v = self.mouse_pos
                X, Y = self.M @ np.array([u, v, 1.0])
                cv2.putText(frame, f"({X:.1f}, {Y:.1f})", (u + 16, v - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, "VERIFY: click = convert  ESC = exit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            # 误差常驻显示（绿色=合格 / 红色=>2mm），无需回翻控制台
            if self.mean_err is not None:
                ok = self.mean_err <= 2.0
                color = (0, 255, 0) if ok else (0, 0, 255)
                cv2.putText(frame,
                            f"MEAN ERR: {self.mean_err:.2f} mm   MAX: {self.max_err:.2f} mm"
                            + ("  [PASS]" if ok else "  [FAIL >2mm]"),
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            display = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
            cv2.imshow(self.win, display)
            if cv2.waitKey(20) & 0xFF == 27:
                break


def detect_corners_retry(cam, max_tries=5):
    """多帧重试检测比赛棋盘格(9×12 方格 = 8×11 内角点)，隔格采样 3×3=9 点。

    方格 10mm，隔格采样 → 相邻示教点间距约 30~40mm。"""
    import time
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    for i in range(max_tries):
        frame = cam.get_frame()
        if frame is None:
            time.sleep(0.1)
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        attempts = [
            gray,
            cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 51, 5),
        ]
        found, corners = False, None
        for im in attempts:
            found, corners = cv2.findChessboardCorners(
                im, BOARD_PATTERN,
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                break
        if not found:
            try:
                small = cv2.resize(gray, None, fx=0.5, fy=0.5)
                found, corners = cv2.findChessboardCorners(
                    small, BOARD_PATTERN,
                    cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
                if found:
                    corners = corners * 2.0
            except cv2.error:
                pass
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            grid = corners.reshape(BOARD_ROWS, BOARD_COLS, 2)
            pts = np.array([[grid[r, c] for c in SAMPLE_COLS] for r in SAMPLE_ROWS],
                           dtype=np.float64).reshape(-1, 2)
            pts = np.array(to_reading_order([tuple(p) for p in pts]),
                           dtype=np.float32).reshape(-1, 1, 2)
            if i > 0:
                print(f"  (第 {i + 1}/{max_tries} 次尝试检测成功)")
            return True, pts
        time.sleep(0.2)
    return False, None


# ======================================================================
# 标定板角点获取（自动检测 + 手动点 4 外角兜底）
# ======================================================================
BOARD_COLS = 8        # 内角点列数（9×12 个方格 → 8×11 内角点）
BOARD_ROWS = 11       # 内角点行数
BOARD_PATTERN = (BOARD_COLS, BOARD_ROWS)
SAMPLE_COLS = (1, 4, 7)   # 8 列取 1/4/7，间距 30mm（居中）
SAMPLE_ROWS = (1, 5, 9)   # 11 行取 1/5/9，间距 40mm（居中）
QUAD_LABELS = ("A", "B", "C", "D")
QUAD_HINTS = ("A: 网格左上角", "B: 网格右上角", "C: 网格右下角", "D: 网格左下角")


def _grid_from_quad(quad):
    """由 9 点网格 4 个外角(A左上/B右上/C右下/D左下)双线性插值出中间 3×3 点。

    A/B/C/D 即采样网格的四角内角点，中间点位于四边形的 0、1/2、1 处。
    相机近垂直俯视时插值误差很小，再经 _refine_grid 亚像素吸附修正。
    """
    A, B, C, D = (np.array(p, dtype=np.float64) for p in quad)
    pts = []
    for j in range(3):                # 行: 上→下 (0, 0.5, 1)
        v = j / 2.0
        for i in range(3):            # 列: 左→右
            u = i / 2.0
            p = ((1 - u) * (1 - v) * A + u * (1 - v) * B
                 + u * v * C + (1 - u) * v * D)
            pts.append((float(p[0]), float(p[1])))
    return pts


def _refine_grid(frame, pts, max_jump=15):
    """cornerSubPix 亚像素吸附（小窗口）。吸附跳变超过 max_jump 像素则保留插值点。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
    refined = cv2.cornerSubPix(gray, arr, (5, 5), (-1, -1), criteria).reshape(-1, 2)
    out = []
    for (u0, v0), (u1, v1) in zip(np.array(pts, dtype=np.float64), refined):
        if abs(u1 - u0) <= max_jump and abs(v1 - v0) <= max_jump:
            out.append((float(u1), float(v1)))
        else:
            out.append((float(u0), float(v0)))
    return out


def acquire_pixel_grid(cam, scale, exposure=None):
    """获取棋盘格 9 个内角点像素坐标（实时预览 → 自动检测/手动四角 → 确认）。

    流程: 打开窗口即显示实时画面与亮度（太暗按 + 加曝光，太亮按 -），
    看清标定板后按 r 自动检测；核对 9 点位置（编号 1-9）不对可重检；
    检测不出可按 m 手动点击标定板 4 个外角 A(左上)→B(右上)→C(右下)→D(左下)，
    程序双线性插值生成 9 个内角点并亚像素吸附。

    Args:
        cam: 相机对象
        scale: 显示缩放（鼠标坐标 / scale 还原图坐标）
        exposure: dict {'us': 当前曝光值}，提供时窗口内可用 +/- 实时调曝光

    Returns:
        [(u, v), ...] 9 个点(int) 的列表；取消返回 None
    """
    win = "Calibration Board"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    state = {"mode": "preview", "manual": [], "grid": None, "mouse": None}

    def on_mouse(event, x, y, flags, param):
        u, v = int(x / scale), int(y / scale)
        if event == cv2.EVENT_MOUSEMOVE:
            state["mouse"] = (u, v)
        elif event == cv2.EVENT_LBUTTONDOWN and state["mode"] == "manual":
            if len(state["manual"]) < 4:
                state["manual"].append((u, v))
                n = len(state["manual"])
                print(f"  已点 {QUAD_LABELS[n - 1]} ({u},{v})")
                if n < 4:
                    print(f"  下一个点: {QUAD_HINTS[n]}")
                else:
                    state["grid"] = _grid_from_quad(state["manual"])
                    print("  4 外角已点满 → 已插值生成 9 个内角点，核对后按 [空格] 确认")

    cv2.setMouseCallback(win, on_mouse)

    def adjust_exposure(delta_us):
        if exposure is None:
            print("  [提示] 请退出后用 --exposure 参数指定曝光")
            return
        exposure["us"] = int(max(1000, min(1000000, exposure["us"] + delta_us)))
        cam.set_exposure(exposure["us"])

    def run_detect(disp):
        """在画面上提示 DETECTING 后执行自动检测（阻塞数秒），返回是否成功。"""
        cv2.putText(disp, "DETECTING... (a few seconds)", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow(win, cv2.resize(disp, None, fx=scale, fy=scale))
        cv2.waitKey(50)                      # 先渲染提示帧再进入阻塞检测
        print("  自动检测中（数秒）...")
        found, corners = detect_corners_retry(cam)
        if found:
            state["mode"] = "auto"
            state["grid"] = [(float(c[0]), float(c[1])) for c in corners.reshape(-1, 2)]
            print("✓ 自动检测成功。画面核对 9 个点位置: [空格]确认  [m]手动  [r]重检")
        else:
            state["mode"] = "manual"
            print("✗ 未检出。可手动点击 9 点网格 4 个外角（已进手动模式），"
                  "或调亮画面/曝光后按 r 重检:")
            for h in QUAD_HINTS:
                print(f"    {h}")
            print("    点错按 [z] 撤销；点满 4 个自动插值生成 9 点")

    print("\n角点获取窗口已打开: 先看清画面（太暗按 + 加曝光 / 太亮按 -），"
          "标定板清晰后按 [r] 自动检测")

    while True:
        frame = cam.get_frame()
        if frame is None:
            continue
        disp = frame.copy()

        # 亮度（下采样估计，画面实时显示；<40 太暗 检测大概率失败）
        gray = cv2.cvtColor(disp, cv2.COLOR_BGR2GRAY)
        bright = float(gray[::16, ::16].mean())

        # 手动外角 A/B/C/D + 轮廓
        for n, (u, v) in enumerate(state["manual"]):
            color = (0, 0, 255)
            cv2.drawMarker(disp, (u, v), color, cv2.MARKER_CROSS, 40, 3)
            cv2.putText(disp, QUAD_LABELS[n], (u + 18, v - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        if len(state["manual"]) == 4:
            quad = np.array(state["manual"], dtype=np.int32)
            cv2.polylines(disp, [quad], True, (0, 255, 255), 2)

        # 9 个内角点（绿色编号 1-9）
        if state["grid"]:
            for n, (u, v) in enumerate(state["grid"]):
                cv2.drawMarker(disp, (int(u), int(v)), (0, 255, 0),
                               cv2.MARKER_CROSS, 32, 2)
                cv2.putText(disp, str(n + 1), (int(u) + 22, int(v) - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # 状态栏（OpenCV 不支持中文渲染，画面提示用英文，含义见控制台）
        exp_us = exposure["us"] if exposure else None
        bright_txt = f"BRIGHT={bright:.0f}"
        bright_color = (0, 255, 255)
        if bright < 40:
            bright_txt += " TOO DARK! press +"
            bright_color = (0, 0, 255)
        elif bright > 220:
            bright_txt += " TOO BRIGHT! press -"
            bright_color = (0, 0, 255)
        cv2.putText(disp, bright_txt, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    bright_color, 2)

        if state["mode"] == "preview":
            tip = (f"EXP={exp_us}us  [r]=detect  m=manual  +/-=exposure  ESC=quit")
        elif state["mode"] == "manual":
            if len(state["manual"]) < 4:
                tip = (f"MANUAL: click {QUAD_LABELS[len(state['manual'])]} "
                       f"({len(state['manual'])}/4)  z=undo  r=auto retry  ESC=quit")
            else:
                tip = "MANUAL: 9 pts generated  [SPACE]confirm  z=redo  r=auto retry"
        else:
            tip = "AUTO: [SPACE]confirm  m=manual 4 corners  r=retry  ESC=quit"
        cv2.putText(disp, tip, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)

        # 鼠标靠近某点时提示编号，辅助核对
        if state["mouse"] is not None and state["grid"]:
            u, v = state["mouse"]
            dists = [abs(u - gu) + abs(v - gv) for gu, gv in state["grid"]]
            k = int(np.argmin(dists))
            if dists[k] < 60:
                gu, gv = state["grid"][k]
                cv2.putText(disp, f"nearest: #{k + 1} ({int(gu)},{int(gv)})",
                            (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 0), 2)

        cv2.imshow(win, cv2.resize(disp, None, fx=scale, fy=scale))
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyWindow(win)
            return None
        elif key in (ord('+'), ord('=')):
            adjust_exposure(+10000)
        elif key == ord('-'):
            adjust_exposure(-10000)
        elif key == ord(' '):
            if state["grid"] is None:
                print("  还没有可用的 9 点（按 r 检测成功或手动点满 4 外角后再按空格）")
                continue
            grid = state["grid"]
            if len(state["manual"]) == 4:      # 手动来源 → 亚像素吸附修正
                grid = _refine_grid(frame, grid)
            cv2.destroyWindow(win)
            return [(int(u), int(v)) for u, v in grid]
        elif key == ord('m'):
            state["mode"] = "manual"
            state["manual"].clear()
            state["grid"] = None
            print("手动模式: 依次点击 " + " / ".join(QUAD_HINTS) + "  (z=撤销)")
        elif key == ord('z'):
            if state["mode"] == "manual" and state["manual"]:
                p = state["manual"].pop()
                print(f"  撤销 {p}")
                state["grid"] = None
        elif key == ord('r'):
            state["mode"] = "auto"
            state["manual"].clear()
            state["grid"] = None
            run_detect(disp)


# ======================================================================
# 9点标定 XML 转换（NPointCalib XML → npy，原 calibrate_9point.py）
# ======================================================================
# XML 关键字段（NPointCalib）:
#     ImagePointLst    9 个像素点 (X=u, Y=v)
#     WorldPointLst    9 个机器人坐标 (X, Y mm)
#     CalibMatrix      软件 3x3 单应矩阵（本模块用点对重拟合 2x3 仿射，软件矩阵作对照）
#     PixelPrecision   mm/pixel
#     TransWorldError  软件报告的世界坐标标定误差(mm)


def _parse_point_list(elem):
    """解析 CalibPointFListParam 下的 PointF 列表 → [(x, y), ...]"""
    pts = []
    for pf in elem.findall("PointF"):
        x = float(pf.findtext("X"))
        y = float(pf.findtext("Y"))
        pts.append((x, y))
    return pts


def load_npoint_xml(path):
    """解析 NPointCalib XML。

    Returns:
        dict: {
            'create_time': str, 'calib_type': str, 'n_points': int,
            'image_points': [(u,v)...], 'world_points': [(X,Y)...],
            'calib_matrix': np.ndarray(3x3) 或 None,
            'pixel_precision': float 或 None,
            'trans_world_error': float 或 None,
        }
    """
    root = ET.parse(path).getroot()

    scalars = {}
    for cp in root.iter("CalibParam"):
        name = cp.get("ParamName")
        text = (cp.findtext("ParamValue") or "").strip()
        if name and text:
            scalars[name] = text

    image_points, world_points = [], []
    for lst in root.iter("CalibPointFListParam"):
        if lst.get("ParamName") == "ImagePointLst":
            image_points = _parse_point_list(lst)
        elif lst.get("ParamName") == "WorldPointLst":
            world_points = _parse_point_list(lst)

    matrix = None
    for fl in root.iter("CalibFloatListParam"):
        if fl.get("ParamName") == "CalibMatrix":
            vals = [float(v.text) for v in fl.findall("ParamValue")]
            if len(vals) == 9:
                matrix = np.array(vals, dtype=np.float64).reshape(3, 3)

    def _f(name):
        try:
            return float(scalars.get(name))
        except (TypeError, ValueError):
            return None

    return {
        "create_time": scalars.get("CreateCalibTime", "?"),
        "calib_type": scalars.get("CalibType", "?"),
        "n_points": len(image_points),
        "image_points": image_points,
        "world_points": world_points,
        "calib_matrix": matrix,
        "pixel_precision": _f("PixelPrecision"),
        "trans_world_error": _f("TransWorldError"),
    }


def find_xml_files():
    """calibration_data 下全部标定 XML，按修改时间新→旧。"""
    files = glob.glob(os.path.join(CALIB_DIR, "*.xml"))
    return sorted(files, key=os.path.getmtime, reverse=True)


def convert(xml_path, out_file=OUTPUT_FILE):
    """XML → 仿射矩阵 → npy。返回是否成功。"""
    data = load_npoint_xml(xml_path)

    print("=" * 60)
    print(f"9点标定 XML: {xml_path}")
    print(f"  标定时间: {data['create_time']}   类型: {data['calib_type']}   "
          f"点数: {data['n_points']}")
    if data["calib_type"] != "NPointCalib":
        print(f"[警告] CalibType={data['calib_type']} 不是 NPointCalib，请确认导出的是 N点标定")
    if data["trans_world_error"] is not None:
        print(f"  软件报告世界误差: {data['trans_world_error']:.3f} mm")
    if data["pixel_precision"] is not None:
        print(f"  软件报告像素精度: {data['pixel_precision']:.4f} mm/pixel")

    if data["n_points"] < XML_MIN_POINTS:
        print(f"[错误] 点对不足: {data['n_points']} < {XML_MIN_POINTS}")
        return False
    if len(data["world_points"]) != data["n_points"]:
        print(f"[错误] 像素点({data['n_points']})与世界点({len(data['world_points'])})数量不一致")
        return False

    pixel = np.array(data["image_points"], dtype=np.float32)
    world = np.array(data["world_points"], dtype=np.float32)

    # 最小二乘拟合 2x3 仿射（≥3点；软件的 3x3 单应底行≈(0,0,1)，仿射即可等效）
    M, inliers = cv2.estimateAffine2D(pixel, world)
    if M is None:
        print("[错误] 仿射拟合失败（点可能共线或坐标异常）")
        return False

    # 逐点重投影误差
    homo = np.hstack([pixel, np.ones((len(pixel), 1), dtype=np.float32)])
    pred = homo @ M.T
    err = np.linalg.norm(pred - world, axis=1)

    print("-" * 60)
    for i, ((u, v), (X, Y), e) in enumerate(zip(pixel, world, err)):
        print(f"  {i + 1:2d}. 像素({u:7.1f},{v:7.1f}) → 机器人({X:7.1f},{Y:7.1f})"
              f"  误差 {e:.2f} mm")
    mean_err, max_err = float(err.mean()), float(err.max())
    n_inlier = int(inliers.sum()) if inliers is not None else len(pixel)
    print("-" * 60)
    print(f"  拟合内点: {n_inlier}/{len(pixel)}")
    print(f"  平均误差: {mean_err:.2f} mm   最大误差: {max_err:.2f} mm")

    s1 = np.linalg.norm(M[0, :2])
    s2 = np.linalg.norm(M[1, :2])
    mm_per_px = (s1 + s2) / 2.0
    print(f"  缩放: {mm_per_px:.4f} mm/pixel"
          + (f"（软件: {data['pixel_precision']:.4f}）" if data["pixel_precision"] else ""))

    if mean_err > WARN_MEAN_ERR:
        print(f"  [警告] 平均误差 > {WARN_MEAN_ERR}mm，建议在软件中重新标定后重新导出")
        return False

    out = {
        "transform_matrix": M.tolist(),
        "pixel_to_mm_scale": float(mm_per_px),
        "source_xml": os.path.abspath(xml_path),
        "create_time": data["create_time"],
    }
    _save_archive(out_file, out)
    print(f"✓ 已保存: {out_file}")
    print("运行 main_system.py 时作为第2个参数传入，例如:")
    print(f"  python main_system.py weights/0817/best.pt {os.path.basename(out_file)}")
    return True


def run_xml_mode(args):
    """--xml / --list 模式入口：XML → npy 转换，不需要相机/机械臂。返回退出码。"""
    if args.list:
        files = find_xml_files()
        if not files:
            print(f"{CALIB_DIR} 下没有 XML 文件")
            return 0
        print(f"{'文件':<40} {'时间':<20} {'点数':<6} {'世界误差(mm)':<12}")
        for f in files:
            try:
                d = load_npoint_xml(f)
                err = f"{d['trans_world_error']:.3f}" if d["trans_world_error"] is not None else "-"
                print(f"{os.path.basename(f):<40} {d['create_time']:<20} "
                      f"{d['n_points']:<8} {err:<12}")
            except (ET.ParseError, ValueError) as e:
                print(f"{os.path.basename(f):<40} 解析失败: {e}")
        return 0

    xml_path = args.xml
    if xml_path is None or xml_path == "":
        files = find_xml_files()
        if not files:
            print(f"[错误] {CALIB_DIR} 下没有 XML。请先完成 9 点标定并将 NPointCalib XML 导出到该目录")
            return 1
        xml_path = files[0]
        if len(files) > 1:
            print(f"发现 {len(files)} 个 XML，自动选用最新的: {os.path.basename(xml_path)}")
            print("  （指定其他文件请用 --xml；查看全部请用 --list）")

    if not os.path.exists(xml_path):
        print(f"[错误] XML 不存在: {xml_path}")
        return 1

    try:
        ok = convert(xml_path, args.out or OUTPUT_FILE)
    except ET.ParseError as e:
        print(f"[错误] XML 解析失败: {e}")
        return 1
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(
        description="GeYolo 手眼标定（默认不连接硬件；相机与机械臂反馈需显式开启）")
    parser.add_argument("--connect-camera", action="store_true",
                        help="显式连接相机A；不加时只显示用法，不打开标定窗口")
    parser.add_argument("--connect-robot-feedback", action="store_true",
                        help="显式只读连接机械臂反馈；不加时记录坐标由手动输入。"
                             "需要 --connect-camera，本脚本不发送运动指令")
    parser.add_argument("--manual", action="store_true",
                        help="手动交互采集模式(现场移动+自由点击)，默认9点标定")
    parser.add_argument("--ip", default=None,
                        help="机械臂IP(默认取自 config/robots.json)")
    parser.add_argument("--width", type=int, default=None, help="相机宽度(默认用相机当前值)")
    parser.add_argument("--height", type=int, default=None, help="相机高度(默认用相机当前值)")
    parser.add_argument("--exposure", type=int, default=50000,
                        help="相机曝光(us)，画面暗调高/亮了调低(当前默认50ms，实测过曝时检测失败)")
    parser.add_argument("--gain", type=float, default=0.0, help="相机增益(dB)，默认0")
    parser.add_argument("--redo", type=str, default=None,
                        help="只重录指定索引的点(1-based,逗号分隔)，与其他存档点整合重算。"
                             "如 --redo 3,5；需已有 calibration_data/handeye_points.json")
    parser.add_argument("--xml", type=str, nargs="?", const="", default=None,
                        help="9点标定XML转换模式: NPointCalib XML → npy"
                             "（不带值=自动选 calibration_data 最新 *.xml；不需相机/机械臂）")
    parser.add_argument("--list", action="store_true",
                        help="列出 calibration_data 下的标定 XML 概要（不转换）")
    parser.add_argument("--out", default=None,
                        help="输出 npy 路径（默认 handeye_calibration.npy）")
    args = parser.parse_args()

    # XML 转换/列表是纯离线流程，不读取连接标志，也不创建硬件实例。
    if args.list or args.xml is not None:
        sys.exit(run_xml_mode(args))

    if args.connect_robot_feedback and not args.connect_camera:
        parser.error("--connect-robot-feedback 只用于交互式标定，需同时指定 --connect-camera")

    if not args.connect_camera:
        parser.print_help()
        print("\n未指定 --connect-camera，未连接相机或机械臂。")
        print("离线档案: --xml [文件] 转换 NPointCalib XML；--list 列出 XML；导入模块不连接硬件。")
        return

    # 1. 仅在 --connect-camera 显式指定后连接相机。
    cam = create_camera("primary_2d", width=args.width, height=args.height,
                        color_boost=1.0)
    if not cam.connect():
        print("相机连接失败，退出")
        return
    # 固定曝光/增益（默认 50ms；窗口内可按 +/- 实时调，无需重启）
    exposure = {"us": args.exposure}
    cam.apply_fixed_settings(exposure_us=args.exposure, gain_db=args.gain)
    print(f"相机分辨率: {cam.width} x {cam.height}")
    scale = 960.0 / max(cam.width, 1)  # 显示宽度约960px

    # 2. 仅在 --connect-robot-feedback 显式指定后建立只读反馈会话。
    robot = None
    if args.connect_robot_feedback:
        try:
            from src.robot import create_robot
        except ImportError as e:
            print(f"[警告] 无法导入机械臂层 src.robot: {e}，改用手动输入坐标")
        else:
            overrides = {"ip": args.ip} if args.ip else {}
            robot = create_robot(**overrides)
            if not robot.connect_feedback_only():
                print("[警告] 机械臂只读反馈连接失败，改用手动输入坐标模式")
                robot = None

    gui = CalibrationGUI(cam, robot, scale=scale, exposure=exposure)
    try:
        if args.redo:
            # 重录指定点：加载存档点对，只重录指定索引，整合全部点重算
            if not os.path.exists(POINTS_FILE):
                print(f"[错误] 未找到点对存档 {POINTS_FILE}，请先跑一次完整9点标定")
                return
            archive = json.load(open(POINTS_FILE, "r", encoding="utf-8"))
            saved_pixels = [(p["pixel"][0], p["pixel"][1])
                            for p in archive["points"]]
            robot_points = [(p["robot"][0], p["robot"][1])
                            for p in archive["points"]]
            redo_idx = sorted({int(s.strip()) - 1 for s in args.redo.split(",")})
            if any(i < 0 or i >= len(robot_points) for i in redo_idx):
                print(f"[错误] 重录索引超出范围(共{len(robot_points)}点): {args.redo}")
                return
            print("获取棋盘格角点... 请确认标定板仍在原位、清晰入镜")
            detected = acquire_pixel_grid(cam, scale, exposure=exposure)
            if detected is None:
                print("[错误] 未获得棋盘格角点（标定板须与上次标定时位置一致）")
                return
            # 修复: findChessboardCorners 返回的角点顺序可能从不同起点开始(旋转/翻转棋盘格)，
            # 若直接按顺序绑定存档坐标会错位。这里按最近邻匹配，把检测点重排到
            # 存档像素顺序，保证 pixel_grid[i] 与 robot_points[i] 是同一角点。
            detected_arr = np.array(detected, dtype=np.float64).reshape(-1, 2)
            pixel_grid = []
            for su, sv in saved_pixels:
                d = np.hypot(detected_arr[:, 0] - su, detected_arr[:, 1] - sv)
                j = int(np.argmin(d))
                if d[j] > 3.0:
                    print(f"[警告] 检测角点与存档点({su},{sv})偏差 {d[j]:.1f}px，"
                          f"标定板可能已移动，结果可能不准")
                pixel_grid.append(detected[j])
            gui.run_redo(pixel_grid, robot_points, redo_idx)
            if gui.points:
                gui.finish()        # 整合9点重算矩阵并保存
        elif args.manual or robot is None:
            # 手动交互模式：现场移动机械臂，点击记录或手动输入位姿
            gui.run_collect()
        else:
            # 标准9点标定：获取 3×3 内角点（先预览调曝光，r 检测，可手动点4外角A/B/C/D）
            print("获取棋盘格角点... 请确认标定板已放在工作台、清晰入镜")
            pixel_grid = acquire_pixel_grid(cam, scale, exposure=exposure)
            if pixel_grid is None:
                print("[错误] 未获得角点，退出。请调整光照/标定板位置后重新运行")
                return
            print(f"棋盘格9个内角点已确认，开始示教")
            gui.run_9point(pixel_grid)
        if gui.M is not None:
            gui.run_verify()
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        cam.disconnect()
        if robot is not None:
            robot.disconnect()
        cv2.destroyAllWindows()
        if gui.M is not None:
            # 最终汇总：误差直接给出，不用回翻中间输出
            print("\n" + "=" * 60)
            print("标定结束")
            summary_lines = ["手眼标定完成"]
            if gui.mean_err is not None:
                ok = gui.mean_err <= 2.0
                print(f"  平均误差: {gui.mean_err:.2f} mm   最大误差: {gui.max_err:.2f} mm   "
                      + ("✓ 合格(<2mm)" if ok else "✗ 不合格(>2mm)，建议 --redo 重录误差大的点"))
                summary_lines.append(f"平均误差: {gui.mean_err:.2f} mm")
                summary_lines.append(f"最大误差: {gui.max_err:.2f} mm")
                summary_lines.append("✓ 合格(<2mm)" if ok else "✗ 不合格(>2mm)，建议 --redo")
            print(f"  标定文件: {OUTPUT_FILE}")
            print("  运行 main_system.py 时通过 --handeye 传入，例如:")
            print(f"  python main_system.py offline --image sample.png"
                  f" --handeye {os.path.basename(OUTPUT_FILE)}")

            try:
                import json
                os.makedirs(CALIB_DIR, exist_ok=True)
                result_path = os.path.join(CALIB_DIR, "handeye_result.json")
                with open(result_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "mean_err": gui.mean_err,
                        "max_err": gui.max_err,
                        "ok": bool(gui.mean_err is not None and gui.mean_err <= 2.0),
                    }, f, ensure_ascii=False)
                print(f"  误差结果已写入: {result_path}（UI 标定页可读取显示）")
            except Exception as exc:
                print(f"  写误差结果文件失败: {exc}")


if __name__ == "__main__":
    main()