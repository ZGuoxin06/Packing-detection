"""Web 标定工作台纯算法包。

仅导出无 Qt、无 ROS、无相机/机械臂连接的函数。模拟任务与历史姿态预览需
显式导入对应模块，避免导入包时创建线程或触发任何硬件访问。
"""

from .board_detect import (
    MarkerTracker,
    draw_overlay,
    find_grid,
    grid_symmetry_permutations,
    marker_scores,
    orientation_candidates,
    reorder_canonical,
)
from .config import (
    ARM_LABELS,
    BOARD_GRID,
    BOARD_PITCH_MM,
    COLS,
    DUAL_ARM,
    EYE_IN_HAND,
    EYE_TO_HAND,
    MIN_SOLVE_SAMPLES,
    MODE_LABELS,
    ROWS,
    STEREO,
    TARGET_SAMPLES,
    WORKFLOWS,
)
from .handeye_solver import (
    assess_controller_pose_records,
    reject_inconsistent_samples,
    rotation_axis_coverage,
    solve_handeye,
    timestamp_skew_ms,
    validate_handeye_holdout,
)
from .pnp import (
    board_object_points,
    detect_centers,
    pnp_candidates,
    pnp_pose,
    validate_intrinsics,
)
from .quality_gate import (
    RELAXED_WRITE_THRESHOLDS,
    handeye_write_block_reason,
)
from .stereo_solver import (
    average_transforms,
    compose_external_bridge,
    compose_external_pair,
    compose_wrist_stereo,
    invert,
    matrix_from_xyz_quat,
    solve_stereo_from_camera_board_poses,
    solve_stereo_with_orientation_candidates,
    xyz_quat_from_matrix,
)

__all__ = [
    'EYE_IN_HAND', 'EYE_TO_HAND', 'STEREO', 'DUAL_ARM',
    'WORKFLOWS', 'MODE_LABELS', 'ARM_LABELS',
    'ROWS', 'COLS', 'BOARD_GRID', 'BOARD_PITCH_MM',
    'MIN_SOLVE_SAMPLES', 'TARGET_SAMPLES',
    'board_object_points', 'detect_centers', 'validate_intrinsics',
    'pnp_pose', 'pnp_candidates',
    'find_grid', 'marker_scores', 'MarkerTracker', 'reorder_canonical',
    'grid_symmetry_permutations', 'orientation_candidates', 'draw_overlay',
    'solve_handeye', 'validate_handeye_holdout',
    'reject_inconsistent_samples', 'rotation_axis_coverage',
    'timestamp_skew_ms', 'assess_controller_pose_records',
    'matrix_from_xyz_quat', 'xyz_quat_from_matrix', 'invert',
    'average_transforms', 'solve_stereo_from_camera_board_poses',
    'solve_stereo_with_orientation_candidates', 'compose_external_pair',
    'compose_wrist_stereo', 'compose_external_bridge',
    'handeye_write_block_reason', 'RELAXED_WRITE_THRESHOLDS',
]
