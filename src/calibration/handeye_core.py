# -*- coding: utf-8 -*-
"""手眼标定内核（零 Qt，可无头测试）。

样本模型 / 位姿解析 / 标定板检测 / PnP / SE(3) 手眼 / 平面仿射，全部只依赖
cv2 + numpy，供旧版命令行与历史标定档案兼容使用。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

HANDYE_METHODS = {
    "Tsai": cv2.CALIB_HAND_EYE_TSAI,
    "Park": cv2.CALIB_HAND_EYE_PARK,
    "Horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "Andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "Daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}

# ZYZ: ms6mt HandeyeCalib 口径，a,b,c 按文件顺序当作 Rz·Ry·Rz。
# ZYX: 机器人 SDK Location 口径，a,b,c = roll,pitch,yaw，组合成 Rz(yaw)·Ry(pitch)·Rx(roll)。
EULER_SEQUENCES = ("ZYZ", "ZYX")

# 安装方式决定 calibrateHandEye 的输入形式与输出参照系，选错会得到
# 「R 看起来正常、t 差几百毫米」的结果，不能默认。
MOUNTINGS = ("eye_in_hand", "eye_to_hand")
MOUNTING_LABELS = {
    "eye_in_hand": "眼在手上（相机装在法兰上，随臂运动）→ 解出 T_cam2gripper",
    "eye_to_hand": "相机固定（装在支架上不动，工具带板运动）→ 解出 T_cam2base",
}

# 本项目比赛用板：9×12 方格 → 内角点 8 列 × 11 行，方格边长 10mm
# （与 calibrate_handeye.BOARD_COLS/BOARD_ROWS 同源）
DEFAULT_BOARD = {"rows": 11, "columns": 8, "spacing": 10.0}


# ======================================================================
# 配置模型
# ======================================================================
@dataclass
class BoardConfig:
    board_type: str = "chessboard"          # chessboard | circle_grid
    rows: int = DEFAULT_BOARD["rows"]       # 行数（棋盘=内角点行数）
    columns: int = DEFAULT_BOARD["columns"]
    spacing: float = DEFAULT_BOARD["spacing"]
    unit: str = "mm"                        # mm | m
    circle_grid_type: str = "symmetric"     # symmetric | asymmetric

    @property
    def pattern(self) -> tuple[int, int]:
        """OpenCV 要 (宽, 高) = (列, 行)——写反会静默检测失败。"""
        return int(self.columns), int(self.rows)

    @property
    def spacing_mm(self) -> float:
        return float(self.spacing) * (1000.0 if self.unit == "m" else 1.0)

    def validate(self) -> None:
        if self.board_type not in ("chessboard", "circle_grid"):
            raise ValueError(f"未知标定板类型: {self.board_type}")
        if self.board_type == "chessboard" and self.rows * self.columns < 4:
            raise ValueError("棋盘格内角点数不足")
        if self.circle_grid_type not in ("symmetric", "asymmetric"):
            raise ValueError(f"未知圆点板排布: {self.circle_grid_type}")
        if self.spacing_mm <= 0:
            raise ValueError("标定板尺寸必须大于 0")


@dataclass
class CameraIntrinsics:
    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    def is_filled(self) -> bool:
        return all(v > 0 for v in (self.fx, self.fy, self.cx, self.cy))

    def camera_matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    def dist_coeffs(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)

    def validate(self) -> None:
        if not self.is_filled():
            raise ValueError(
                "相机内参未填写（fx/fy/cx/cy 必须大于 0）。\n"
                "平面仿射不需要内参，只有「执行 PnP 求解 / SE(3) 手眼」才需要；"
                "请先在「相机A 参数」填入内参或点「从相机B载入」。")


# ======================================================================
# 样本模型
# ======================================================================
@dataclass
class CalibrationSample:
    idx: int
    image_path: Path
    image_name: str
    enabled: bool = True
    x: float | None = None
    y: float | None = None
    z: float | None = None
    a_deg: float | None = None
    b_deg: float | None = None
    c_deg: float | None = None
    R_gripper2base: np.ndarray | None = None
    t_gripper2base: np.ndarray | None = None
    T_gripper2base: np.ndarray | None = None
    image_points: np.ndarray | None = None
    object_points: np.ndarray | None = None
    anchor_pixel: tuple[float, float] | None = None
    R_target2cam: np.ndarray | None = None
    t_target2cam: np.ndarray | None = None
    T_target2cam: np.ndarray | None = None
    reproj_err_px: float | None = None
    affine_err_mm: float | None = None
    annotated: np.ndarray | None = None
    image_status: str = "正常"
    pose_status: str = "未导入"
    detect_status: str = "-"
    pnp_status: str = "-"
    message: str = ""

    @property
    def has_pose(self) -> bool:
        return self.R_gripper2base is not None and self.t_gripper2base is not None

    @property
    def has_detection(self) -> bool:
        return self.image_points is not None and self.object_points is not None

    @property
    def has_pnp(self) -> bool:
        return self.R_target2cam is not None and self.t_target2cam is not None


@dataclass
class Se3Result:
    method: str
    R_cam2arm: np.ndarray
    t_cam2arm: np.ndarray
    T_cam2arm: np.ndarray
    pose_deg: tuple[float, float, float, float, float, float]
    mounting: str = "eye_in_hand"
    euler_seq: str = "ZYZ"
    n_valid: int = 0
    mean_reproj_px: float | None = None
    max_reproj_px: float | None = None
    rms_reproj_px: float | None = None
    mean_trans_consistency_mm: float | None = None
    max_trans_consistency_mm: float | None = None
    mean_rot_consistency_deg: float | None = None
    max_rot_consistency_deg: float | None = None
    camera: CameraIntrinsics | None = None

    @property
    def arm_frame(self) -> str:
        """输出矩阵的参照系：眼在手上=法兰，相机固定=基座。"""
        return "gripper" if self.mounting == "eye_in_hand" else "base"


# ======================================================================
# 位姿 → 齐次变换
# ======================================================================
def _rot(axis: str, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "Y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    if axis == "Z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    raise ValueError(f"未知旋转轴: {axis}")


def euler_to_matrix(a_deg: float, b_deg: float, c_deg: float, seq: str = "ZYZ") -> np.ndarray:
    a, b, c = math.radians(a_deg), math.radians(b_deg), math.radians(c_deg)
    if seq == "ZYZ":
        return _rot("Z", a) @ _rot("Y", b) @ _rot("Z", c)
    if seq == "ZYX":
        return _rot("Z", c) @ _rot("Y", b) @ _rot("X", a)
    raise ValueError(f"未知欧拉序: {seq}（可选 {EULER_SEQUENCES}）")


def matrix_to_euler(R: np.ndarray, seq: str = "ZYZ") -> tuple[float, float, float]:
    R = np.asarray(R, dtype=np.float64)
    if seq == "ZYZ":
        beta = math.atan2(math.hypot(R[0, 2], R[1, 2]), R[2, 2])
        if abs(math.sin(beta)) > 1e-9:
            alpha = math.atan2(R[1, 2], R[0, 2])
            gamma = math.atan2(R[2, 1], -R[2, 0])
        else:
            gamma = 0.0
            alpha = math.atan2(R[1, 0], R[0, 0]) if R[2, 2] > 0 else math.atan2(-R[1, 0], -R[0, 0])
        return math.degrees(alpha), math.degrees(beta), math.degrees(gamma)
    if seq == "ZYX":
        beta = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
        if abs(math.cos(beta)) > 1e-9:
            alpha = math.atan2(R[2, 1], R[2, 2])
            gamma = math.atan2(R[1, 0], R[0, 0])
        else:
            alpha = 0.0
            gamma = math.atan2(-R[0, 1], R[1, 1])
        return math.degrees(alpha), math.degrees(beta), math.degrees(gamma)
    raise ValueError(f"未知欧拉序: {seq}")


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3:]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3:] = -R.T @ t
    return out


def pose_to_transform(x, y, z, a_deg, b_deg, c_deg, seq="ZYZ"):
    R = euler_to_matrix(a_deg, b_deg, c_deg, seq)
    t = np.array([x, y, z], dtype=np.float64).reshape(3, 1)
    return R, t, make_transform(R, t)


def rotation_angle_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R_delta = np.asarray(R_a, dtype=np.float64) @ np.asarray(R_b, dtype=np.float64).T
    return math.degrees(math.acos(float(np.clip((np.trace(R_delta) - 1.0) / 2.0, -1.0, 1.0))))


# ======================================================================
# 导入：图片文件夹 / 位姿 TXT
# ======================================================================
def _natural_key(name: str) -> list:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def load_image_folder(folder: str | Path) -> tuple[list[CalibrationSample], list[str]]:
    """收标准后缀图片，按自然序排序。返回 (样本, 警告)。"""
    root = Path(folder)
    if not root.is_dir():
        raise ValueError(f"图片文件夹不存在: {root}")

    entries, skipped = [], 0
    for path in root.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            skipped += 1
            continue
        entries.append(path)

    if not entries:
        raise ValueError(f"文件夹内没有图片文件（支持 {'/'.join(sorted(IMAGE_EXTENSIONS))}）: {root}")

    entries.sort(key=lambda p: _natural_key(p.stem))
    samples = [CalibrationSample(idx=i + 1, image_path=p, image_name=p.name)
               for i, p in enumerate(entries)]

    notes = []
    unnamed = [s.image_name for s in samples if not re.match(r"^\d+", s.image_name)]
    if unnamed:
        notes.append(f"{len(unnamed)}/{len(samples)} 张文件名不以数字开头，"
                     f"顺序按自然序排定，用位姿 TXT 时建议带图片名以免错配")
    if skipped:
        notes.append(f"已忽略 {skipped} 个非图片文件")
    return samples, notes


@dataclass
class PoseEntry:
    line_no: int
    values: tuple[float, float, float, float, float, float]
    key: str | None = None


LOCATION_RE = re.compile(r"Location\.New\s*\(([^)]*)\)", re.IGNORECASE)
SPLIT_RE = re.compile(r"[\s,;]+")
NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def parse_pose_txt(path: str | Path) -> list[PoseEntry]:
    """解析位姿 TXT，返回逐行 PoseEntry（含可选配对键）。

    支持：`#` / `//` 注释行、`Location.New(x,y,z,a,b,c,...)`（取前 6 个，
    多余参数如夹爪开合度忽略）、裸 6 数值行（按顺序配对）、
    裸 7 数值行（首数视为图片序号）、以及行内带图片名/序号的行（按名配对）。
    数值个数无法判读时抛错并给出行号。
    """
    entries: list[PoseEntry] = []
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue

        m = LOCATION_RE.search(line)
        body = m.group(1) if m else line
        prefix = line[:m.start()].strip() if m else ""

        tokens = [t for t in SPLIT_RE.split(body) if t]
        numbers, stray, key = [], [], prefix or None
        for tok in tokens:
            core = tok.strip("()[]{}\"'")
            if NUM_RE.match(core):
                numbers.append(float(core))
            else:
                stray.append(core)
                if key is None and re.search(r"[A-Za-z_\u4e00-\u9fff]", core):
                    key = core

        if len(numbers) < 6:
            raise ValueError(f"位姿 TXT 第 {line_no} 行只有 {len(numbers)} 个数值，应为 6 个 "
                             f"(x y z a b c)；非数值内容: {stray or '无'}")

        if m is None and len(numbers) > 6:
            first = numbers[0]
            if key is None and float(first).is_integer() and len(numbers) == 7:
                key, numbers = str(int(first)), numbers[1:]
            else:
                raise ValueError(
                    f"位姿 TXT 第 {line_no} 行有 {len(numbers)} 个数值，无法判断哪 6 个是位姿。"
                    "裸数值行请写 6 个（x y z a b c）；带序号时写「序号 + 6 个」共 7 个；"
                    "或改用图片名 / Location.New(...) 形式")

        if key is not None and "." not in str(key):
            key = str(key).lower()
        entries.append(PoseEntry(line_no=line_no,
                                 values=tuple(numbers[:6]),  # type: ignore[arg-type]
                                 key=key))
    if not entries:
        raise ValueError("位姿 TXT 没有有效数据行")
    return entries


def _norm_key(text: str) -> str:
    stem = Path(text).stem.lower()
    return stem


def apply_poses(samples: list[CalibrationSample], entries: list[PoseEntry],
                euler_seq: str = "ZYZ") -> tuple[int, list[str]]:
    """配对写回样本。带图片名的 TXT 按名配对；纯数字 TXT 按顺序并告警。"""
    if not samples:
        raise ValueError("还没有样本，请先导入图片文件夹")

    notes: list[str] = []
    named = [e for e in entries if e.key]

    if named:
        by_key: dict[str, CalibrationSample] = {}
        for s in samples:
            by_key.setdefault(_norm_key(s.image_name), s)
        matched = 0
        for e in named:
            target = by_key.get(_norm_key(e.key or ""))
            if target is None:
                notes.append(f"第 {e.line_no} 行的名称「{e.key}」没有对应图片，已跳过")
                continue
            _write_pose(target, e, euler_seq)
            matched += 1
        if matched == 0:
            raise ValueError("位姿 TXT 的图片名与文件夹内所有图片都不匹配，"
                             f"例如 TXT 写「{named[0].key}」而文件夹内是「{samples[0].image_name}」")
        left = [s.image_name for s in samples if s.pose_status == "未导入"]
        if left:
            notes.append(f"{len(left)} 张图片没有位姿（未参与解算）: "
                         f"{', '.join(left[:3])}{' ...' if len(left) > 3 else ''}")
        return matched, notes

    if len(entries) != len(samples):
        raise ValueError(f"位姿行数 {len(entries)} 与图片数 {len(samples)} 不一致，"
                         "且 TXT 内没有图片名可供按名配对。"
                         "请在每行前面加上图片名，或确认行数与图片数相等")
    for sample, entry in zip(samples, entries):
        _write_pose(sample, entry, euler_seq)
    notes.append(f"位姿 TXT 不含图片名，已按顺序配对：第 1 行 ↔ {samples[0].image_name}。"
                 "请核对前几行是否对得上，错配会导致标定结果整体偏移")
    return len(entries), notes


def _write_pose(sample: CalibrationSample, entry: PoseEntry, euler_seq: str) -> None:
    x, y, z, a, b, c = entry.values
    R, t, T = pose_to_transform(x, y, z, a, b, c, euler_seq)
    sample.x, sample.y, sample.z = x, y, z
    sample.a_deg, sample.b_deg, sample.c_deg = a, b, c
    sample.R_gripper2base, sample.t_gripper2base, sample.T_gripper2base = R, t, T
    sample.pose_status = f"已导入(L{entry.line_no})"


# ======================================================================
# 标定板检测
# ======================================================================
def create_object_points(cfg: BoardConfig) -> np.ndarray:
    cfg.validate()
    pts: list[list[float]] = []
    if cfg.board_type == "chessboard" or cfg.circle_grid_type == "symmetric":
        for row in range(cfg.rows):
            for col in range(cfg.columns):
                pts.append([col * cfg.spacing_mm, row * cfg.spacing_mm, 0.0])
    else:
        for row in range(cfg.rows):
            for col in range(cfg.columns):
                pts.append([(2 * col + row % 2) * cfg.spacing_mm, row * cfg.spacing_mm, 0.0])
    return np.asarray(pts, dtype=np.float32)


def detect_board(image: np.ndarray | str | Path,
                 cfg: BoardConfig) -> tuple[bool, np.ndarray | None, np.ndarray, np.ndarray | None, str]:
    """返回 (是否成功, 像素点, 物点, 标注图, 说明)。"""
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            return False, None, create_object_points(cfg), None, "图像读取失败"
    else:
        img = image
    if img is None or img.ndim != 3:
        return False, None, create_object_points(cfg), None, "图像为空"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pattern = cfg.pattern
    object_points = create_object_points(cfg)
    annotated = img.copy()

    if cfg.board_type == "chessboard":
        found, corners = cv2.findChessboardCorners(
            gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            small = cv2.resize(gray, None, fx=0.5, fy=0.5)
            found, corners = cv2.findChessboardCorners(
                small, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                corners = corners * 2.0
        if not found:
            return False, None, object_points, annotated, (
                f"未检测到 {pattern[0]}×{pattern[1]} 内角点棋盘格（确认整板入镜、无强反光、行列数没写反）")
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
        corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (11, 11), (-1, -1), criteria)
        cv2.drawChessboardCorners(annotated, pattern, corners, True)
        return True, corners.astype(np.float32), object_points, annotated, "检测成功"

    flags = (cv2.CALIB_CB_SYMMETRIC_GRID if cfg.circle_grid_type == "symmetric"
             else cv2.CALIB_CB_ASYMMETRIC_GRID)
    found, centers = cv2.findCirclesGrid(gray, pattern, flags=flags)
    if not found:
        return False, None, object_points, annotated, (
            f"未检测到 {pattern[0]}×{pattern[1]} 圆点阵列（圆点板填圆心数，不是方格数）")
    cv2.drawChessboardCorners(annotated, pattern, centers, True)
    return True, centers.astype(np.float32), object_points, annotated, "检测成功"


def anchor_of(image_points: np.ndarray) -> tuple[float, float]:
    """平面仿射用的基准点：检测结果的第一个内角点/圆心。"""
    flat = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    return float(flat[0, 0]), float(flat[0, 1])


# ======================================================================
# PnP / SE(3) 求解
# ======================================================================
def solve_pnp(sample: CalibrationSample, camera: CameraIntrinsics) -> str:
    if not sample.has_detection:
        raise ValueError("该样本尚未完成标定板检测")
    camera.validate()

    ok, rvec, tvec = cv2.solvePnP(
        sample.object_points, sample.image_points,
        camera.camera_matrix(), camera.dist_coeffs(),
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        sample.pnp_status = "失败"
        sample.message = "solvePnP 失败"
        return "solvePnP 失败"

    R_target2cam, _ = cv2.Rodrigues(rvec)
    if float(tvec.reshape(3)[2]) <= 0.0:
        # 平面板的精确镜像歧义：板在相机后方也能重投影出同一组像素，
        # 光看误差发现不了，必须按深度符号判掉。
        sample.pnp_status = "失败"
        sample.message = "PnP 得到板在相机后方的镜像解，剔除该样本"
        return sample.message

    projected, _ = cv2.projectPoints(
        sample.object_points, rvec, tvec, camera.camera_matrix(), camera.dist_coeffs())
    per_point = np.linalg.norm(
        sample.image_points.reshape(-1, 2) - projected.reshape(-1, 2), axis=1)

    sample.R_target2cam = R_target2cam
    sample.t_target2cam = tvec.reshape(3, 1)
    sample.T_target2cam = make_transform(R_target2cam, sample.t_target2cam)
    sample.reproj_err_px = float(np.mean(per_point))
    sample.pnp_status = "成功"
    sample.message = f"PnP 成功 {sample.reproj_err_px:.3f}px"
    return sample.message


def solve_handeye_se3(samples: list[CalibrationSample], method: str = "Tsai",
                      euler_seq: str = "ZYZ", camera: CameraIntrinsics | None = None,
                      mounting: str = "eye_in_hand") -> Se3Result:
    if method not in HANDYE_METHODS:
        raise ValueError(f"未知手眼算法: {method}")
    if mounting not in MOUNTINGS:
        raise ValueError(f"未知安装方式: {mounting}（可选 {MOUNTINGS}）")

    valid = [s for s in samples if s.enabled and s.has_pose and s.has_pnp]
    if len(valid) < 3:
        have_det = sum(1 for s in samples if s.enabled and s.has_detection)
        raise ValueError(
            f"同时具备位姿与 PnP 结果的有效样本只有 {len(valid)} 组（需 ≥3）。\n"
            f"当前：已检测标定板 {have_det} 组，已导入位姿 "
            f"{sum(1 for s in samples if s.enabled and s.has_pose)} 组 —— "
            "请先按顺序执行「检测标定板」→「执行 PnP 求解」")

    if mounting == "eye_in_hand":
        arm_list = [(s.R_gripper2base, s.t_gripper2base) for s in valid]
    else:
        # 相机固定：只有把法兰位姿取逆、target2cam 保持原样，calibrateHandEye
        # 解出来的才是 T_cam2base；两头都取逆会得到 R 正确、t 偏几百毫米的假解。
        arm_list = []
        for s in valid:
            inv = invert_transform(s.T_gripper2base)
            arm_list.append((inv[:3, :3].copy(), inv[:3, 3:].copy()))

    R_cam2arm, t_cam2arm = cv2.calibrateHandEye(
        [a[0] for a in arm_list], [np.asarray(a[1]).reshape(3) for a in arm_list],
        [s.R_target2cam for s in valid], [s.t_target2cam for s in valid],
        method=HANDYE_METHODS[method])

    R_cam2arm = np.asarray(R_cam2arm, dtype=np.float64)
    t_cam2arm = np.asarray(t_cam2arm, dtype=np.float64).reshape(3, 1)
    T_cam2arm = make_transform(R_cam2arm, t_cam2arm)
    x, y, z = t_cam2arm.reshape(3)
    a, b, c = matrix_to_euler(R_cam2arm, euler_seq)
    result = Se3Result(method=method, R_cam2arm=R_cam2arm, t_cam2arm=t_cam2arm,
                       T_cam2arm=T_cam2arm,
                       pose_deg=(float(x), float(y), float(z), a, b, c),
                       mounting=mounting, euler_seq=euler_seq, n_valid=len(valid),
                       camera=camera)
    update_error_analysis(valid, result)
    return result


def update_error_analysis(samples: list[CalibrationSample], result: Se3Result) -> None:
    valid = [s for s in samples if s.enabled and s.has_pnp and s.T_gripper2base is not None]
    if not valid:
        return

    errs = [s.reproj_err_px for s in valid if s.reproj_err_px is not None]
    if errs:
        arr = np.asarray(errs, dtype=np.float64)
        result.mean_reproj_px = float(np.mean(arr))
        result.max_reproj_px = float(np.max(arr))
        result.rms_reproj_px = float(math.sqrt(np.mean(arr * arr)))

    if result.mounting == "eye_in_hand":
        # 板在基座系恒定：T_gripper2base · T_cam2gripper · T_target2cam
        chain = [s.T_gripper2base @ result.T_cam2arm @ s.T_target2cam for s in valid]
    else:
        # 板在工具系恒定：T_base2gripper · T_cam2base · T_target2cam
        chain = [invert_transform(s.T_gripper2base) @ result.T_cam2arm @ s.T_target2cam
                 for s in valid]
    translations = np.asarray([T[:3, 3] for T in chain], dtype=np.float64)
    dt = np.linalg.norm(translations - translations.mean(axis=0), axis=1)
    ref = chain[0][:3, :3]
    dr = np.asarray([rotation_angle_error_deg(T[:3, :3], ref) for T in chain], dtype=np.float64)

    result.mean_trans_consistency_mm = float(np.mean(dt))
    result.max_trans_consistency_mm = float(np.max(dt))
    result.mean_rot_consistency_deg = float(np.mean(dr))
    result.max_rot_consistency_deg = float(np.max(dr))
    for sample, t_err, r_err in zip(valid, dt, dr):
        sample.message = (f"{sample.message} | 平移{t_err:.2f}mm 旋转{r_err:.2f}°").lstrip(" |")


# ======================================================================
# 平面仿射（GeYolo 现有 9 点口径，下游唯一消费的映射）
# ======================================================================
def solve_planar_affine(samples: list[CalibrationSample]):
    """每行「标定板基准点像素 + 该行 (x,y)」组点对，复用 HandEyeCalibrator 保证与生产路径同算法。"""
    from src.calibration.calibrate_handeye import HandEyeCalibrator

    valid = [s for s in samples if s.enabled and s.anchor_pixel is not None and s.x is not None]
    if len(valid) < 3:
        raise ValueError(
            f"可用于平面仿射的样本只有 {len(valid)} 组（需 ≥3）。\n"
            "每行需要「已检测到标定板」+「已导入/记录位姿」两列都完成，请检查表格状态列")

    pixels = [s.anchor_pixel for s in valid]
    robot = [(float(s.x), float(s.y)) for s in valid]

    calib = HandEyeCalibrator()
    if not calib.calibrate_9point(pixels, robot):
        raise ValueError("仿射计算失败（基准点可能共线，请让标定板覆盖画面不同区域）")

    residuals = []
    for sample, (u, v) in zip(valid, pixels):
        rx, ry = calib.pixel_to_robot(u, v)
        e = float(math.hypot(rx - float(sample.x), ry - float(sample.y)))
        sample.affine_err_mm = e
        residuals.append(e)

    arr = np.asarray(pixels, dtype=np.float64)
    span_px = float(np.hypot(*(arr.max(axis=0) - arr.min(axis=0)))) if len(arr) > 1 else 0.0
    info = {
        "n_points": len(valid),
        "mean_err_mm": float(np.mean(residuals)),
        "max_err_mm": float(np.max(residuals)),
        "span_px": span_px,
        "pixel_to_mm_scale": float(calib.pixel_to_mm_scale),
        "transform_matrix": np.asarray(calib.transform_matrix, dtype=np.float64),
        "sample_indices": [s.idx for s in valid],
    }
    return calib, info


# ======================================================================
# 导出
# ======================================================================
def _fmt(values) -> str:
    return " ".join(f"{float(v):.6f}" for v in values)


def export_result_txt(result: Se3Result, path: str | Path) -> None:
    x, y, z, a, b, c = result.pose_deg
    tag = f"cam2{result.arm_frame}"
    lines = ["handeye_method:", result.method, "",
             "mounting:", result.mounting, f"reference_frame: {tag}", "",
             "euler_seq:", result.euler_seq, "",
             f"R_{tag}:"]
    lines += [_fmt(result.R_cam2arm[r, :]) for r in range(3)]
    lines += ["", f"t_{tag}:", _fmt(result.t_cam2arm.reshape(3)), "",
              f"T_{tag}:"]
    lines += [_fmt(result.T_cam2arm[r, :]) for r in range(4)]
    lines += ["", f"{tag}_pose_{result.euler_seq.lower()}:",
              _fmt([x, y, z, a, b, c]), "",
              "valid_samples:", str(result.n_valid),
              "mean_reprojection_error_px:",
              "-" if result.mean_reproj_px is None else f"{result.mean_reproj_px:.6f}",
              "mean_translation_consistency_mm:",
              "-" if result.mean_trans_consistency_mm is None else f"{result.mean_trans_consistency_mm:.6f}",
              "mean_rotation_consistency_deg:",
              "-" if result.mean_rot_consistency_deg is None else f"{result.mean_rot_consistency_deg:.6f}",
              ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def export_affine_txt(info: dict, path: str | Path) -> None:
    lines = ["method:", "planar_affine_9point",
             "n_points:", str(info["n_points"]),
             "mean_error_mm:", f"{info['mean_err_mm']:.6f}",
             "max_error_mm:", f"{info['max_err_mm']:.6f}",
             "span_px:", f"{info['span_px']:.3f}",
             "pixel_to_mm_scale:", f"{info['pixel_to_mm_scale']:.8f}",
             "transform_matrix:"]
    lines += [_fmt(info["transform_matrix"][r, :]) for r in range(info["transform_matrix"].shape[0])]
    lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def samples_to_rows(samples: list[CalibrationSample]) -> list[list]:
    """表格 14 列的取值（纯数据，无 Qt）。"""
    rows = []
    for s in samples:
        err = s.reproj_err_px if s.reproj_err_px is not None else s.affine_err_mm
        rows.append([s.idx, s.image_name, s.x, s.y, s.z, s.a_deg, s.b_deg, s.c_deg,
                     s.image_status, s.pose_status, s.detect_status, s.pnp_status, err])
    return rows
