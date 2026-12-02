# -*- coding: utf-8 -*-
"""GeYolo 标定结果写入质量门（零 Qt）。"""

from __future__ import annotations

import math

from src.calibration.calibrate_handeye import MIN_POINTS, RECOMMEND_SPAN, WARN_MEAN_ERR


AFFINE_MIN_POINTS = MIN_POINTS
AFFINE_MIN_SPAN_PX = float(RECOMMEND_SPAN)
AFFINE_MAX_MEAN_ERR_MM = float(WARN_MEAN_ERR)
AFFINE_MAX_ERR_MM = 5.0

SE3_MIN_VALID = 3
SE3_MAX_MEAN_REPROJ_PX = 1.0
SE3_MAX_REPROJ_PX = 2.0
SE3_MAX_TRANS_CONSISTENCY_MM = 5.0
SE3_MAX_ROT_CONSISTENCY_DEG = 2.0


def _metric(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}缺失或无效") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label}缺失或无效")
    return number


def write_block_reason(mean_err_mm, max_err_mm, n_points, span_px, meta=None) -> str:
    """返回仿射结果拒绝写入的原因；空字符串表示通过。"""
    try:
        mean_err = _metric(mean_err_mm, "平均仿射残差")
        max_err = _metric(max_err_mm, "最大仿射残差")
        span = _metric(span_px, "样本像素跨度")
        count = int(n_points)
    except (TypeError, ValueError) as exc:
        return str(exc)
    if count < AFFINE_MIN_POINTS:
        return f"有效点 {count} 组，少于 {AFFINE_MIN_POINTS} 组"
    if span < AFFINE_MIN_SPAN_PX:
        return f"样本像素跨度 {span:.1f}px，小于 {AFFINE_MIN_SPAN_PX:.0f}px"
    if mean_err > AFFINE_MAX_MEAN_ERR_MM:
        return f"平均残差 {mean_err:.2f}mm，超过 {AFFINE_MAX_MEAN_ERR_MM:.1f}mm"
    if max_err > AFFINE_MAX_ERR_MM:
        return f"最大残差 {max_err:.2f}mm，超过 {AFFINE_MAX_ERR_MM:.1f}mm"
    return ""


def write_block_reason_se3(mean_reproj_px, max_reproj_px, trans_consistency_mm,
                           rot_consistency_deg, n_valid, intrinsics_filled) -> str:
    """返回 SE(3) 结果拒绝写入的原因；空字符串表示通过。"""
    if not intrinsics_filled:
        return "相机内参未填写，PnP 结果不可信"
    try:
        mean_reproj = _metric(mean_reproj_px, "平均重投影误差")
        max_reproj = _metric(max_reproj_px, "最大重投影误差")
        trans = _metric(trans_consistency_mm, "平均平移一致性")
        rot = _metric(rot_consistency_deg, "平均旋转一致性")
        count = int(n_valid)
    except (TypeError, ValueError) as exc:
        return str(exc)
    if count < SE3_MIN_VALID:
        return f"有效样本 {count} 组，少于 {SE3_MIN_VALID} 组"
    if mean_reproj > SE3_MAX_MEAN_REPROJ_PX:
        return f"平均重投影误差 {mean_reproj:.3f}px，超过 {SE3_MAX_MEAN_REPROJ_PX:.1f}px"
    if max_reproj > SE3_MAX_REPROJ_PX:
        return f"最大重投影误差 {max_reproj:.3f}px，超过 {SE3_MAX_REPROJ_PX:.1f}px"
    if trans > SE3_MAX_TRANS_CONSISTENCY_MM:
        return f"平均平移一致性 {trans:.2f}mm，超过 {SE3_MAX_TRANS_CONSISTENCY_MM:.1f}mm"
    if rot > SE3_MAX_ROT_CONSISTENCY_DEG:
        return f"平均旋转一致性 {rot:.2f}°，超过 {SE3_MAX_ROT_CONSISTENCY_DEG:.1f}°"
    return ""
