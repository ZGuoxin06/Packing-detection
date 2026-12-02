"""7x7 对称圆点板的米制对象点、检测与 PnP 候选。

图像中心顺序须与 board_detect.orientation_candidates 的规范标号一致。
solvePnPGeneric 的每个 IPPE 分支均先用 solvePnPRefineLM 精化，再按刚体位姿
去重；重投影误差只排序候选，不能单独判断对称圆点板的方向。
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .board_detect import orientation_candidates
from .config import COLS, ROWS


def board_object_points(pitch_mm, rows=ROWS, cols=COLS):
    """构造行优先、Z=0 的圆点对象点，输入点距 mm，输出坐标 float64 米。"""
    try:
        pitch_m = float(pitch_mm) / 1000.0
        rows, cols = int(rows), int(cols)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('点距必须是有限数值，行列数必须是整数') from exc
    if not np.isfinite(pitch_m) or pitch_m <= 0:
        raise ValueError('圆点板点距必须是大于零的有限数值')
    if rows <= 0 or cols <= 0:
        raise ValueError('圆点板行列数必须为正整数')
    x, y = np.meshgrid(np.arange(cols, dtype=np.float64) * pitch_m,
                       np.arange(rows, dtype=np.float64) * pitch_m)
    return np.column_stack((x.ravel(), y.ravel(), np.zeros(rows * cols)))


def detect_centers(image):
    """检测 7x7 对称圆点，返回 (found, Nx2 float64 centers 或 None)。

    接受 BGR、BGRA 或二维灰度图；找不到棋盘时返回 (False, None)。
    """
    try:
        array = np.asarray(image)
        if array.ndim == 2:
            gray = np.ascontiguousarray(array, dtype=np.uint8)
        elif array.ndim == 3 and array.shape[2] in (3, 4):
            gray = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError('图像必须是 BGR、BGRA 或二维灰度图')
    except (cv2.error, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('图像必须是有效的 BGR、BGRA 或灰度图') from exc
    found, centers = cv2.findCirclesGrid(
        gray, (COLS, ROWS), flags=cv2.CALIB_CB_SYMMETRIC_GRID)
    if found:
        centers = np.asarray(centers, dtype=np.float64).reshape(ROWS * COLS, 2)
        if not np.isfinite(centers).all():
            raise ValueError('圆点检测结果包含非有限坐标')
        return True, centers
    return False, None


def validate_intrinsics(K, distortion=None, image_shape=None):
    """校验并规范化相机内参与畸变，返回 (3x3 float64, 1d float64)。"""
    try:
        matrix = np.asarray(K, dtype=np.float64)
        dist = np.asarray([] if distortion is None else distortion,
                          dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('相机内参或畸变系数格式无效') from exc
    if matrix.size != 9:
        raise ValueError('相机内参 K 必须为 3x3 矩阵')
    matrix = matrix.reshape(3, 3)
    if not np.isfinite(matrix).all():
        raise ValueError('相机内参 K 包含非有限值')
    if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError('相机焦距 fx 和 fy 必须大于零')
    if matrix[2, 2] <= 0:
        raise ValueError('相机内参 K 的齐次归一化项必须大于零')
    matrix = matrix / matrix[2, 2]
    matrix[2] = (0.0, 0.0, 1.0)
    if not np.isfinite(dist).all() or dist.size not in (0, 4, 5, 8, 12, 14):
        raise ValueError('畸变系数必须是有限的一维数组，长度应为 4、5、8、12 或 14')
    if image_shape is not None:
        try:
            shape = tuple(int(v) for v in image_shape)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('图像尺寸格式无效，应为 (height, width)') from exc
        if len(shape) < 2 or shape[0] <= 0 or shape[1] <= 0:
            raise ValueError('图像高度和宽度必须大于零')
        if not (0 <= matrix[0, 2] < shape[1] and 0 <= matrix[1, 2] < shape[0]):
            raise ValueError('相机主点 cx、cy 超出图像范围')
    return matrix, dist


def _validated_points(centers, object_points):
    try:
        points = np.asarray(centers, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('图像圆点坐标格式无效') from exc
    if points.size != object_points.shape[0] * 2:
        raise ValueError(f'图像圆点数量不完整：应为 {object_points.shape[0]} 个')
    points = points.reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError('图像圆点坐标包含非有限值')
    return np.ascontiguousarray(points, dtype=np.float64)


def _matrix_from_pose(rvec, tvec, object_points):
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(3)
    if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        return None
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_rotvec(rvec).as_matrix()
    transform[:3, 3] = tvec
    if not np.isfinite(transform).all():
        return None
    if abs(float(np.linalg.det(transform[:3, :3])) - 1.0) > 1e-4:
        return None
    # 正深度以所有板点的相机 Z 坐标判定，而不只检查中心点。
    depths = (transform[:3, :3] @ object_points.T + tvec[:, None])[2]
    if np.min(depths) <= 0:
        return None
    return transform


def _projection_error(transform, object_points, centers, K, distortion):
    rvec = Rotation.from_matrix(transform[:3, :3]).as_rotvec()
    projected, _ = cv2.projectPoints(
        object_points, rvec, transform[:3, 3], K, distortion)
    residuals = projected.reshape(-1, 2) - centers
    error = float(np.mean(np.linalg.norm(residuals, axis=1)))
    return error if np.isfinite(error) else None


def _iterative_pose(object_points, centers, K, distortion):
    ok, rvec, tvec = cv2.solvePnP(
        object_points, centers, K, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    transform = _matrix_from_pose(rvec, tvec, object_points)
    if transform is None:
        return None
    error = _projection_error(transform, object_points, centers, K, distortion)
    return None if error is None else (transform, error, 'iterative')


def pnp_pose(centers, K, distortion, pitch_mm):
    """ITERATIVE PnP，返回 (T_cam_board 4x4 米制, 平均重投影误差 px)。"""
    object_points = board_object_points(pitch_mm)
    centers = _validated_points(centers, object_points)
    K, distortion = validate_intrinsics(K, distortion)
    try:
        solved = _iterative_pose(object_points, centers, K, distortion)
    except cv2.error as exc:
        raise ValueError(f'PnP 求解失败：{exc}') from exc
    if solved is None:
        raise ValueError('PnP 求解失败或标定板没有全部位于相机前方')
    return solved[0], solved[1]


def pnp_candidates(centers, K, distortion, pitch_mm):
    """返回 8 个 D4 标号的 ITERATIVE 与正深度 IPPE 精化候选。

    每项含 candidate_index（D4 标号）、T_cam_board（米）、
    reprojection_error_px、method；矩阵重复项去除后按误差升序排列。
    """
    object_points = board_object_points(pitch_mm)
    centers = _validated_points(centers, object_points)
    K, distortion = validate_intrinsics(K, distortion)
    labelings = orientation_candidates(centers)
    if len(labelings) != 8:
        raise ValueError('7x7 对称圆点板必须具有 8 个 D4 方向标号')
    candidates = []
    for candidate_index, ordered in enumerate(labelings):
        ordered = np.ascontiguousarray(ordered, dtype=np.float64)
        try:
            iterative = _iterative_pose(object_points, ordered, K, distortion)
            if iterative is not None:
                transform, error, _ = iterative
                candidates.append({
                    'candidate_index': candidate_index,
                    'T_cam_board': transform,
                    'reprojection_error_px': error,
                    'method': 'iterative',
                })
        except cv2.error:
            iterative = None

        try:
            generic = cv2.solvePnPGeneric(
                object_points, ordered, K, distortion, flags=cv2.SOLVEPNP_IPPE)
            ok, rvecs, tvecs = generic[:3]
        except (cv2.error, ValueError):
            ok, rvecs, tvecs = False, (), ()
        if not ok:
            continue
        for rvec, tvec in zip(rvecs, tvecs):
            try:
                # IPPE 只是初值；每个分支都精化后再判定正深度与去重。
                rvec, tvec = cv2.solvePnPRefineLM(
                    object_points, ordered, K, distortion, rvec, tvec)
                transform = _matrix_from_pose(rvec, tvec, object_points)
                if transform is None:
                    continue
                error = _projection_error(
                    transform, object_points, ordered, K, distortion)
                if error is None:
                    continue
            except cv2.error:
                continue
            if any(np.linalg.norm(transform - item['T_cam_board']) < 1e-6
                   for item in candidates):
                continue
            candidates.append({
                'candidate_index': candidate_index,
                'T_cam_board': transform,
                'reprojection_error_px': error,
                'method': 'ippe',
            })
    if len(candidates) < 8:
        raise ValueError('PnP 候选求解失败：有效圆点板方向候选不足 8 个')
    candidates.sort(key=lambda item: item['reprojection_error_px'])
    return candidates
