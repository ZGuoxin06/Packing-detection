# -*- coding: utf-8 -*-
"""
形状分类共享工具
================
根据点云XY截面的圆度判断立方体/圆柱体。

使用方式:
    from src.vision import classify_shape
    shape = classify_shape(cluster['points'])   # -> 'cube' 或 'cylinder'
"""

import numpy as np

# 圆度阈值: 高于此值判定为圆柱体
CIRCULARITY_CYLINDER = 0.85


def classify_shape(points: np.ndarray) -> str:
    """
    根据点云XY截面圆度分类形状

    Args:
        points: 点云 (N, 3) 或 (N, 2)

    Returns:
        shape_type: 'cube' 或 'cylinder'
    """
    xy = np.asarray(points)[:, :2]
    center_xy = xy.mean(axis=0)

    # 各点到中心的距离
    distances = np.linalg.norm(xy - center_xy, axis=1)
    radius_mean = distances.mean()
    radius_std = distances.std()

    # 圆度 = 1 - (std / mean)，越接近1越圆
    circularity = 1 - (radius_std / radius_mean) if radius_mean > 0 else 0

    return 'cylinder' if circularity > CIRCULARITY_CYLINDER else 'cube'