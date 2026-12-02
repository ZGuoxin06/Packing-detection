"""7x7 对称圆点板检测与方向标记；不依赖 GUI、ROS 或文件系统。"""

import cv2
import numpy as np

from .config import COLS, ROWS


MARKER_CORNER = 0
CORNERS = [0, COLS - 1, ROWS * COLS - 1, (ROWS - 1) * COLS]


def find_grid(gray):
    """检测对称 7x7 圆点，返回 OpenCV 的 (found, centers)。"""
    return cv2.findCirclesGrid(
        gray, (COLS, ROWS), flags=cv2.CALIB_CB_SYMMETRIC_GRID)


def marker_scores(gray, pts):
    """网格四角外侧的暗像素占比，方向标记角应更暗。"""
    centre = pts.reshape(-1, 2).mean(axis=0)
    scores = []
    for idx in CORNERS:
        p = pts.reshape(-1, 2)[idx].astype(float)
        u = p - centre
        d = np.linalg.norm(u)
        u /= d
        w = (p + u * d * 0.15).astype(int)
        r = int(d * 0.12)
        x0, y0 = max(w[0] - r, 0), max(w[1] - r, 0)
        x1, y1 = min(w[0] + r, gray.shape[1]), min(w[1] + r, gray.shape[0])
        win = gray[y0:y1, x0:x1]
        scores.append(float(np.mean(win < 100)) if win.size else 0.0)
    return scores


class MarkerTracker:
    """带滞回的相机方向角锁定，避免单帧噪声改变整套样本标号。"""

    def __init__(self, alpha=0.3, margin=0.15, dwell=3):
        self.alpha = float(alpha)
        self.margin = float(margin)
        self.dwell = int(dwell)
        self.reset()

    def reset(self):
        self.value = None
        self.scores = None
        self.candidate = None
        self.count = 0

    def _smooth(self, scores):
        if self.scores is None or len(self.scores) != len(scores):
            self.scores = list(scores)
        else:
            self.scores = [((1.0 - self.alpha) * old + self.alpha * new)
                           for old, new in zip(self.scores, scores)]
        return self.scores

    def update(self, scores):
        """输入一帧四角得分，返回锁定的角标号 0..3。"""
        smoothed = self._smooth(scores)
        best = int(np.argmax(smoothed))
        if self.value is None:
            self.value = best
            return self.value
        if best == self.value:
            self.candidate = None
            self.count = 0
            return self.value
        current = smoothed[self.value]
        if smoothed[best] > current * (1.0 + self.margin) + 1e-3:
            if self.candidate == best:
                self.count += 1
            else:
                self.candidate = best
                self.count = 1
            if self.count >= self.dwell:
                self.value = best
                self.candidate = None
                self.count = 0
        else:
            self.candidate = None
            self.count = 0
        return self.value

    def index_for(self, scores, allow_switch=False):
        """锁定方向；默认只平滑得分，不因单帧而切换标号。"""
        if self.value is None:
            return self.update(scores)
        if allow_switch:
            return self.update(scores)
        self._smooth(scores)
        return self.value


def reorder_canonical(centers, marker_corner_idx):
    """旋转 7x7 标号，使方向标记角成为对象点索引 0。"""
    order = CORNERS.index(marker_corner_idx)
    g = centers.reshape(ROWS, COLS, 2)
    for _ in range((0 - order) % 4):
        g = np.rot90(g, axes=(1, 0))
    return g.reshape(-1, 2)


def grid_symmetry_permutations(rows=ROWS, cols=COLS):
    """返回对称圆点板的全部 D4 标号（方板为 8 个）。

    每个数组把规范对象点索引映射到检测到的图像点索引；矩形板仅保留
    恒等、180 度旋转和两个镜像变体。
    """
    if rows <= 0 or cols <= 0:
        raise ValueError('圆点板行列数必须为正整数')
    base = np.arange(rows * cols).reshape(rows, cols)
    grids = []
    for flip in (False, True):
        source = np.fliplr(base) if flip else base
        for k in range(4):
            candidate = np.rot90(source, k)
            if candidate.shape == (rows, cols):
                flattened = candidate.reshape(-1)
                if not any(np.array_equal(flattened, item) for item in grids):
                    grids.append(flattened)
    return tuple(grids)


def orientation_candidates(centers, rows=ROWS, cols=COLS):
    """返回每种物理可能标号下的图像点，顺序与 D4 标号一致。"""
    points = np.asarray(centers, dtype=np.float32).reshape(rows * cols, 2)
    return tuple(points[indexing] for indexing in
                 grid_symmetry_permutations(rows, cols))


def draw_overlay(img, gray, centers, marker_offset=0, tracker=None):
    """在原 BGR 图上绘制网格、方向角、规范原点与中心十字。"""
    pts = centers.reshape(ROWS, COLS, 2).astype(np.int32)
    for r in range(ROWS):
        cv2.polylines(img, [np.ascontiguousarray(pts[r])], False,
                      (255, 200, 0), 1)
    for c in range(COLS):
        cv2.polylines(img, [np.ascontiguousarray(pts[:, c])], False,
                      (255, 200, 0), 1)
    flat = pts.reshape(-1, 2)
    for k, idx in enumerate(CORNERS):
        cv2.putText(img, str(idx), tuple(flat[idx] + [8, -8]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
    if tracker is None:
        tracker = MarkerTracker()
    mk = (tracker.update(marker_scores(gray, pts)) + marker_offset) % 4
    cv2.circle(img, tuple(flat[CORNERS[mk]]), 12, (0, 255, 0), 3)
    cv2.putText(img, 'M', tuple(flat[CORNERS[mk]] + [-30, 10]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    canon = reorder_canonical(centers, CORNERS[mk]).astype(np.int32)
    cv2.circle(img, tuple(canon[0]), 8, (0, 0, 255), 2)
    cv2.putText(img, '0', tuple(canon[0] + [10, -8]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    centre = flat.mean(axis=0).astype(int)
    cv2.drawMarker(img, tuple(centre), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
    return canon[0].astype(float)
