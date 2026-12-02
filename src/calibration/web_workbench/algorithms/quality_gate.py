"""Pure quality gates for persisting a hand-eye calibration."""
import math


# The strict acceptance report remains unchanged.  This is a separate,
# explicitly labelled operational write profile requested by the operator.
RELAXED_WRITE_THRESHOLDS = {
    'holdout_translation_median_mm': 3.0,
    'holdout_translation_p95_mm': 5.0,
    'holdout_rotation_p95_deg': 3.0,
    'training_translation_mean_mm': 5.0,
    'training_translation_p95_mm': 5.0,
    'training_rotation_mean_deg': 2.0,
    'training_rotation_p95_deg': 2.5,
    'minimum_rotation_axis_fraction': 0.04,
    'maximum_dominant_axis_fraction': 0.90,
    'agreeing_method_count': 3,
    'method_translation_difference_mm': 10.0,
    'method_rotation_difference_deg': 2.0,
}


def _nonnegative_number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def reprojection_write_block_reason(result):
    """Enforce the same pixel-level PnP limits for every write policy."""
    mean_value = result.get('mean_reprojection_error_px')
    max_value = result.get('max_reprojection_error_px')
    cameras = list(mean_value) if isinstance(mean_value, dict) else ['']
    if not cameras:
        return '重投影误差指标缺失'
    for camera in cameras:
        suffix = f'（相机 {camera}）' if camera else ''
        mean = _nonnegative_number(mean_value.get(camera) if camera else mean_value)
        maximum = _nonnegative_number(max_value.get(camera) if camera and isinstance(max_value, dict)
                                     else max_value if not camera else None)
        if mean is None:
            return f'平均重投影误差{suffix}缺失或无效'
        if maximum is None:
            return f'最大重投影误差{suffix}缺失或无效'
        if mean > 1.0:
            return f'平均重投影误差{suffix} {mean:.3f}px，超过 1.0px'
        if maximum > 2.0:
            return f'最大重投影误差{suffix} {maximum:.3f}px，超过 2.0px'
    return ''


def _relaxed_write_block_reason(result):
    reprojection_reason = reprojection_write_block_reason(result)
    if reprojection_reason:
        return reprojection_reason
    limits = RELAXED_WRITE_THRESHOLDS
    validation = result.get('independent_validation') or {}
    if not validation.get('available'):
        return validation.get('reason') or '独立留出集不可用'
    if validation.get('ambiguous_positions'):
        return '独立留出集存在圆点板方向歧义'
    for field, limit_key, label in (
        ('translation_median_mm', 'holdout_translation_median_mm', '留出平移中位数'),
        ('translation_p95_mm', 'holdout_translation_p95_mm', '留出平移 P95'),
        ('rotation_p95_deg', 'holdout_rotation_p95_deg', '留出旋转 P95'),
    ):
        value = _nonnegative_number(validation.get(field))
        if value is None:
            return f'{label}缺失或无效'
        if value > limits[limit_key]:
            return f'{label} {value:.3f} 超过宽松写入门槛 {limits[limit_key]:.3f}'

    methods = result.get('solver_method_crosscheck') or {}
    agreeing = 0
    for method in methods.values():
        if not isinstance(method, dict) or method.get('error'):
            continue
        dt = _nonnegative_number(method.get('translation_from_park_mm'))
        dr = _nonnegative_number(method.get('rotation_from_park_deg'))
        if (dt is not None and dr is not None and
                dt <= limits['method_translation_difference_mm'] and
                dr <= limits['method_rotation_difference_deg']):
            agreeing += 1
    if agreeing < limits['agreeing_method_count']:
        return '一致的手眼求解方法不足三种'

    coverage = result.get('rotation_axis_coverage') or {}
    low = _nonnegative_number(coverage.get('minimum_fraction'))
    high = _nonnegative_number(coverage.get('dominant_fraction'))
    if (int(coverage.get('pair_count') or 0) < 3 or low is None or high is None or
            low < limits['minimum_rotation_axis_fraction'] or
            high > limits['maximum_dominant_axis_fraction']):
        return '旋转轴覆盖不足或不可用'
    for field, limit_key, label in (
        ('translation_deviation_mm', 'training_translation_mean_mm', '平移均值'),
        ('translation_residual_p95_mm', 'training_translation_p95_mm', '平移 P95'),
        ('rotation_deviation_deg', 'training_rotation_mean_deg', '旋转均值'),
        ('rotation_residual_p95_deg', 'training_rotation_p95_deg', '旋转 P95'),
    ):
        value = _nonnegative_number(result.get(field))
        if value is None:
            return f'{label}缺失或无效'
        if value > limits[limit_key]:
            return f'{label} {value:.3f} 超过宽松写入门槛 {limits[limit_key]:.3f}'
    return ''


def handeye_write_block_reason(result, max_translation_mm=5.0,
                               max_rotation_deg=2.0,
                               max_translation_p95_mm=5.0,
                               max_rotation_p95_deg=0.5,
                               min_axis_fraction=0.05,
                               max_dominant_fraction=0.85, policy='strict'):
    """Return a human-readable reason when a result must not be written."""
    if result.get('orientation_ambiguous'):
        return '圆点板方向候选在多帧约束下仍有歧义'
    if result.get('tf_timestamp_unverified_samples'):
        return '部分样本的 TF 是否对应图像时间无法确认'
    if policy == 'relaxed':
        return _relaxed_write_block_reason(result)
    if policy != 'strict':
        raise ValueError('未知的手眼结果写入策略')
    reprojection_reason = reprojection_write_block_reason(result)
    if reprojection_reason:
        return reprojection_reason
    validation = result.get('independent_validation') or {}
    if not validation.get('available') or not validation.get('passed'):
        # Surface the actual failing held-out metric instead of the generic
        # validation failure; this does not change the acceptance decision.
        targets = validation.get('targets') or {}
        if validation.get('available') and not validation.get('ambiguous_positions'):
            for field, label, unit in (
                ('translation_median_mm', '留出集平移中位数', 'mm'),
                ('translation_p95_mm', '留出集平移 P95', 'mm'),
                ('rotation_p95_deg', '留出集旋转 P95', '°'),
            ):
                value = _nonnegative_number(validation.get(field))
                limit = _nonnegative_number(targets.get(field))
                if value is not None and limit is not None and value > limit:
                    return f'{label} {value:.3f}{unit}，超过目标 {limit:.3f}{unit}'
        return validation.get('reason') or '独立留出集精度未达到验收目标'
    method_results = [value for value in
                      (result.get('solver_method_crosscheck') or {}).values()
                      if isinstance(value, dict) and not value.get('error')]
    if len(method_results) < 3:
        return '可用的独立手眼求解方法不足三种，无法交叉验证'
    if any(float(value.get('translation_from_park_mm') or 0.0) > 10.0 or
           float(value.get('rotation_from_park_deg') or 0.0) > 2.0
           for value in method_results):
        return '不同成熟手眼求解方法的结果差异过大'
    coverage = result.get('rotation_axis_coverage') or {}
    if (int(coverage.get('pair_count') or 0) >= 3 and
            (float(coverage.get('minimum_fraction') or 0.0) < min_axis_fraction or
             float(coverage.get('dominant_fraction') or 0.0) >
             max_dominant_fraction)):
        fractions = coverage.get('eigenvalue_fractions') or []
        detail = (' / '.join(f'{float(value) * 100:.1f}%'
                             for value in fractions)
                  if len(fractions) == 3 else '单轴主导')
        return f'旋转轴覆盖不足（{detail}）；请补采绕不同关节轴的姿态'
    translation = result.get('translation_deviation_mm')
    rotation = result.get('rotation_deviation_deg')
    if (translation is not None and
            float(translation) > max_translation_mm):
        return (f'平移一致性偏差 {float(translation):.2f} mm，'
                f'超过 {max_translation_mm:.1f} mm')
    translation_p95 = result.get('translation_residual_p95_mm')
    if (translation_p95 is not None and
            float(translation_p95) > max_translation_p95_mm):
        return (f'平移残差 P95 {float(translation_p95):.2f} mm，'
                f'超过 {max_translation_p95_mm:.1f} mm')
    if rotation is not None and float(rotation) > max_rotation_deg:
        return (f'旋转一致性偏差 {float(rotation):.2f}°，'
                f'超过 {max_rotation_deg:.1f}°')
    rotation_p95 = result.get('rotation_residual_p95_deg')
    if (rotation_p95 is not None and
            float(rotation_p95) > max_rotation_p95_deg):
        return (f'旋转残差 P95 {float(rotation_p95):.3f}°，'
                f'超过 {max_rotation_p95_deg:.1f}°')
    return ''
