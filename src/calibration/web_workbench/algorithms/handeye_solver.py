#!/usr/bin/env python3
"""Pure hand-eye math shared by the GUI and offline checks.

samples is a list of (T_base_tcp, T_cam_board) 4x4 transforms recorded from
the same camera/mode/arm.  The result follows the OpenCV hand-eye convention:

  eye_in_hand : returns T_tcp_cam   (camera pose in the TCP frame)
  eye_to_hand : returns T_base_cam  (camera pose in the arm base frame)

Translations are in metres; SciPy quaternions use xyzw order.
"""

import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from .config import EYE_IN_HAND, MIN_SOLVE_SAMPLES


MAX_MOTION_MISMATCH_DEG = 15.0


def timestamp_skew_ms(stamp_a_ns, stamp_b_ns):
    """Absolute skew for two ROS nanosecond stamps; None means untestable."""
    if not stamp_a_ns or not stamp_b_ns:
        return None
    return abs(int(stamp_a_ns) - int(stamp_b_ns)) / 1_000_000.0


def assess_controller_pose_records(records, max_skew_ms=50.0,
                                   max_translation_spread_mm=2.0,
                                   max_rotation_spread_deg=0.5):
    """Check whether SDK Cartesian records can serve as a coherent TCP source.

    The service must have explicitly read in BASE, be stamped close to the
    image, and differ from same-time TF by one stable transform.  The returned
    offsets map controller-reported TCP coordinates into configured TF TCP.
    """
    offsets = []
    for record in records:
        native = record.get('tcp_native') or {}
        debug = native.get('debug') or {}
        skew = record.get('native_image_skew_ms')
        if record.get('native_pose_stamp_source') != 'controller_service':
            return {'eligible': False, 'reason': '缺少带时间戳的控制器位姿服务样本'}
        if debug.get('frame_type_used') != 5:
            return {'eligible': False, 'reason': '控制器位姿未确认在 BASE 坐标系读取'}
        if skew is None or float(skew) > max_skew_ms:
            return {'eligible': False, 'reason': '控制器位姿与图像时间差超过限制'}
        tf_pose = record.get('tcp_tf_now')
        if not tf_pose:
            return {'eligible': False, 'reason': '缺少控制器时间戳对应的 TF'}
        T_native = np.eye(4)
        T_native[:3, :3] = Rotation.from_quat(
            native['quat_xyzw']).as_matrix()
        T_native[:3, 3] = native['xyz']
        T_tf = np.eye(4)
        T_tf[:3, :3] = Rotation.from_quat(
            tf_pose['quat_xyzw']).as_matrix()
        T_tf[:3, 3] = tf_pose['xyz']
        offsets.append(np.linalg.inv(T_tf) @ T_native)
    if len(offsets) < 3:
        return {'eligible': False, 'reason': '控制器位姿源至少需要三组样本'}
    translations = np.asarray([T[:3, 3] for T in offsets])
    center_t = np.median(translations, axis=0)
    rotations = [Rotation.from_matrix(T[:3, :3]) for T in offsets]
    center_r = rotations[int(np.argmin(np.linalg.norm(
        translations - center_t, axis=1)))]
    translation_spread = float(np.mean(np.linalg.norm(
        translations - center_t, axis=1)) * 1000.0)
    rotation_spread = float(np.mean([
        (center_r.inv() * value).magnitude() for value in rotations
    ]) * 180.0 / math.pi)
    eligible = (translation_spread <= max_translation_spread_mm and
                rotation_spread <= max_rotation_spread_deg)
    return {
        'eligible': eligible,
        'reason': '' if eligible else '控制器 TCP 与 TF 的相对变换不稳定',
        'translation_spread_mm': translation_spread,
        'rotation_spread_deg': rotation_spread,
        'offset_transforms': offsets,
    }


def _rotation_angle_deg(matrix):
    return math.degrees(Rotation.from_matrix(matrix[:3, :3]).magnitude())


def rotation_axis_coverage(transforms, min_angle_deg=5.0,
                           max_angle_deg=175.0):
    """Measure how broadly pairwise TCP rotations excite 3D rotation axes.

    Relative axes are expressed in the common base frame.  The eigenvalues of
    their sign-invariant scatter matrix sum to one: a value near one on a
    single eigenvector means the dataset mostly rotates about one axis.
    """
    axes = []
    minimum = math.radians(min_angle_deg)
    maximum = math.radians(max_angle_deg)
    rotations = [np.asarray(transform, dtype=float)[:3, :3]
                 for transform in transforms]
    for i in range(len(rotations)):
        for j in range(i + 1, len(rotations)):
            delta = rotations[j] @ rotations[i].T
            vector = Rotation.from_matrix(delta).as_rotvec()
            angle = float(np.linalg.norm(vector))
            if minimum <= angle <= maximum:
                axes.append(vector / angle)
    if not axes:
        return {
            'pair_count': 0,
            'eigenvalue_fractions': [0.0, 0.0, 0.0],
            'minimum_fraction': 0.0,
            'dominant_fraction': 0.0,
        }
    axis_matrix = np.asarray(axes)
    eigenvalues = np.linalg.eigvalsh(axis_matrix.T @ axis_matrix)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    total = float(eigenvalues.sum())
    fractions = (eigenvalues / total if total > 0.0
                 else np.zeros(3, dtype=float))
    return {
        'pair_count': len(axes),
        'eigenvalue_fractions': fractions.tolist(),
        'minimum_fraction': float(fractions[0]),
        'dominant_fraction': float(fractions[-1]),
    }


def reject_inconsistent_samples(samples, max_mismatch_deg=MAX_MOTION_MISMATCH_DEG):
    """Drop samples with physically inconsistent board detections.

    A mirrored board detection (symmetric dot boards are prone to this)
    keeps the PnP reprojection error near zero, so it cannot be caught from
    residuals alone.  The rotation angle of a relative motion is invariant
    under the unknown extrinsic in both workflows (fixed board for
    eye-in-hand, board held by the TCP for eye-to-hand), so the TCP and
    camera relative-motion angles must agree.

    Returns the kept samples and the rejected positions in the input list.
    """
    rejected = []
    if len(samples) < 3:
        return samples, rejected
    keep = list(range(len(samples)))
    mismatch = {}
    for a in range(len(samples)):
        for b in range(a + 1, len(samples)):
            motion_tcp = np.linalg.inv(samples[a][0]) @ samples[b][0]
            motion_cam = np.linalg.inv(samples[a][1]) @ samples[b][1]
            mismatch[(a, b)] = abs(
                _rotation_angle_deg(motion_tcp) -
                _rotation_angle_deg(motion_cam))
    scores = {}
    for a in keep:
        values = [mismatch[(min(a, b), max(a, b))]
                  for b in keep if b != a]
        scores[a] = float(np.median(values)) / max_mismatch_deg
    while len(keep) > 3:
        worst = max(keep, key=lambda index: scores[index])
        if scores[worst] <= 1.0:
            break
        keep.remove(worst)
        rejected.append(worst)
    if len(keep) >= 3:
        worst = max(keep, key=lambda index: scores[index])
        if scores[worst] > 1.0:
            raise ValueError(
                f'样本几何一致性太差：剔除后仍有中位运动角差 '
                f'{scores[worst] * max_mismatch_deg:.1f}°'
                f'（上限 {max_mismatch_deg:.0f}°），'
                '请检查标定板是否被镜像识别或机械臂位姿是否同步。')
    return [samples[index] for index in keep], rejected


def _opencv_handeye(samples, mode, method=cv2.CALIB_HAND_EYE_PARK):
    gripper_inputs = []
    for T_base_tcp, _ in samples:
        if mode == EYE_IN_HAND:
            gripper_inputs.append(T_base_tcp)
        else:
            R_inv = T_base_tcp[:3, :3].T
            t_inv = -R_inv @ T_base_tcp[:3, 3]
            T_tcp_base = np.eye(4)
            T_tcp_base[:3, :3] = R_inv
            T_tcp_base[:3, 3] = t_inv
            gripper_inputs.append(T_tcp_base)
    R_x, t_x = cv2.calibrateHandEye(
        [matrix[:3, :3] for matrix in gripper_inputs],
        [matrix[:3, 3] for matrix in gripper_inputs],
        [matrix[:3, :3] for _, matrix in samples],
        [matrix[:3, 3] for _, matrix in samples],
        method=method)
    T_x = np.eye(4)
    T_x[:3, :3] = R_x
    T_x[:3, 3] = np.asarray(t_x).reshape(3)
    return T_x


def _opencv_method_crosscheck(samples, mode, reference):
    methods = (
        ('Tsai', cv2.CALIB_HAND_EYE_TSAI),
        ('Park', cv2.CALIB_HAND_EYE_PARK),
        ('Horaud', cv2.CALIB_HAND_EYE_HORAUD),
        ('Andreff', cv2.CALIB_HAND_EYE_ANDREFF),
        ('Daniilidis', cv2.CALIB_HAND_EYE_DANIILIDIS),
    )
    report = {}
    for name, method in methods:
        try:
            estimate = _opencv_handeye(samples, mode, method)
            angle = math.degrees(Rotation.from_matrix(
                reference[:3, :3].T @ estimate[:3, :3]).magnitude())
            report[name] = {
                'translation_from_park_mm': float(np.linalg.norm(
                    estimate[:3, 3] - reference[:3, 3]) * 1000.0),
                'rotation_from_park_deg': float(angle),
            }
        except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
            report[name] = {'error': str(exc)}
    return report


def _fixed_pose_set(samples, T_x, mode):
    """The nuisance transform that must be constant for each workflow."""
    if mode == EYE_IN_HAND:
        return [T_base_tcp @ T_x @ T_cam_board
                for T_base_tcp, T_cam_board in samples]
    return [np.linalg.inv(T_base_tcp) @ T_x @ T_cam_board
            for T_base_tcp, T_cam_board in samples]


def _pose_distance(a, b, translation_scale_m=0.005,
                   rotation_scale_rad=math.radians(1.0)):
    delta = np.linalg.inv(a) @ b
    angle = float(Rotation.from_matrix(delta[:3, :3]).magnitude())
    distance = float(np.linalg.norm(delta[:3, 3]))
    return math.hypot(distance / translation_scale_m,
                      angle / rotation_scale_rad)


def _robust_pose_center(poses):
    translations = np.asarray([pose[:3, 3] for pose in poses])
    center_t = np.median(translations, axis=0)
    rotations = [Rotation.from_matrix(pose[:3, :3]) for pose in poses]
    ref = rotations[int(np.argmin(np.linalg.norm(
        translations - center_t, axis=1)))]
    # Sign-invariant robust rotation center, iterated on SO(3).
    for _ in range(8):
        errors = np.asarray([(ref.inv() * rot).as_rotvec()
                             for rot in rotations])
        norms = np.linalg.norm(errors, axis=1)
        weights = np.minimum(1.0, math.radians(3.0) /
                             np.maximum(norms, 1e-12))
        update = np.average(errors, axis=0, weights=weights)
        ref = ref * Rotation.from_rotvec(update)
        if np.linalg.norm(update) < 1e-8:
            break
    result = np.eye(4)
    result[:3, :3] = ref.as_matrix()
    result[:3, 3] = center_t
    return result


def _refine_fixed_board(samples, T_x_initial, mode):
    """Robust SE(3) refinement of hand-eye and the shared board pose."""
    nuisance = _robust_pose_center(
        _fixed_pose_set(samples, T_x_initial, mode))
    parameters = np.concatenate((
        Rotation.from_matrix(T_x_initial[:3, :3]).as_rotvec(),
        T_x_initial[:3, 3],
        Rotation.from_matrix(nuisance[:3, :3]).as_rotvec(),
        nuisance[:3, 3],
    ))
    translation_scale_m = 0.003
    rotation_scale_rad = math.radians(0.5)

    def make_transform(rotvec, translation):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
        T[:3, 3] = translation
        return T

    def residual(values):
        X = make_transform(values[:3], values[3:6])
        shared = make_transform(values[6:9], values[9:12])
        output = []
        for A, C in samples:
            if mode == EYE_IN_HAND:
                error = np.linalg.inv(shared) @ A @ X @ C
            else:
                error = np.linalg.inv(A @ shared) @ X @ C
            output.extend(Rotation.from_matrix(
                error[:3, :3]).as_rotvec() / rotation_scale_rad)
            output.extend(error[:3, 3] / translation_scale_m)
        return np.asarray(output)

    refined = least_squares(
        residual, parameters, loss='soft_l1', f_scale=1.0,
        max_nfev=500, xtol=1e-11, ftol=1e-11, gtol=1e-11)
    return make_transform(refined.x[:3], refined.x[3:6])


def _resolve_orientation_candidates(robot_poses, candidate_poses, mode):
    """Jointly resolve symmetric planar-board labels under fixed-board geometry.

    Coordinate descent is initialized from every single-sample D4 alternative
    (plus the detector's original labels).  Each iteration solves the hand-eye
    transform, estimates the shared nuisance pose robustly, and reassigns each
    image to the candidate most consistent with that shared pose.
    """
    count = len(robot_poses)
    if len(candidate_poses) != count or any(not options for options in candidate_poses):
        raise ValueError('每个样本至少需要一个 PnP 候选')

    def run(seed):
        assignment = [0] * count
        if seed is not None:
            index, option = seed
            assignment[index] = option
        previous = None
        for _ in range(12):
            samples = [(robot_poses[i], candidate_poses[i][assignment[i]])
                       for i in range(count)]
            T_x = _opencv_handeye(samples, mode)
            fixed = _fixed_pose_set(samples, T_x, mode)
            center = _robust_pose_center(fixed)
            updated = []
            margins = []
            for i, options in enumerate(candidate_poses):
                scored = sorted((_pose_distance(
                    center,
                    _fixed_pose_set([(robot_poses[i], option)], T_x, mode)[0]),
                    j) for j, option in enumerate(options))
                updated.append(scored[0][1])
                margins.append((scored[1][0] - scored[0][0])
                               if len(scored) > 1 else float('inf'))
            if updated == assignment or updated == previous:
                assignment = updated
                break
            previous, assignment = assignment, updated
        samples = [(robot_poses[i], candidate_poses[i][assignment[i]])
                   for i in range(count)]
        T_x = _opencv_handeye(samples, mode)
        fixed = _fixed_pose_set(samples, T_x, mode)
        center = _robust_pose_center(fixed)
        costs = np.asarray([_pose_distance(center, pose) for pose in fixed])
        # Huberized score prevents a single false label from selecting a bad
        # global basin while still preferring a coherent assignment.
        score = float(np.sum(np.where(costs <= 2.0, costs ** 2,
                                      4.0 * costs - 4.0)))
        return score, assignment, margins, T_x

    # Seed alternatives only for frames whose relative-motion angle is
    # inconsistent with the robot more than the best available hypothesis.
    # This keeps solve time bounded for 20+ samples while still exploring all
    # D4/IPPE candidates on frames that can break global fixed-board geometry.
    def motion_angle_mismatch(sample_i, candidate_i):
        values = []
        for other in range(count):
            if other == sample_i:
                continue
            robot_delta = np.linalg.inv(robot_poses[sample_i]) @ robot_poses[other]
            camera_delta = np.linalg.inv(candidate_poses[sample_i][candidate_i]) @ \
                candidate_poses[other][0]
            values.append(abs(_rotation_angle_deg(robot_delta) -
                              _rotation_angle_deg(camera_delta)))
        return float(np.median(values)) if values else 0.0

    seeds = [None]
    for i, options in enumerate(candidate_poses):
        if len(options) < 2:
            continue
        scores = [motion_angle_mismatch(i, j) for j in range(len(options))]
        best_score = min(scores)
        baseline = scores[0]
        if baseline > 10.0 or baseline - best_score > 5.0:
            plausible = [j for j, score in enumerate(scores)
                         if j != 0 and score <= best_score + 3.0]
            seeds.extend((i, j) for j in plausible[:4])
    results = []
    for seed in seeds:
        try:
            results.append(run(seed))
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            continue
    if not results:
        raise ValueError('对称圆点板方向候选无法形成固定板解')
    results.sort(key=lambda item: item[0])
    best = results[0]

    def same_global_board_relabel(assignment_a, assignment_b):
        # A D4 relabel applied identically to every image only changes the
        # arbitrary board coordinate origin/axes.  It does not make the
        # hand-eye transform ambiguous.  Only sample-varying relabelings count.
        deltas = [np.linalg.inv(candidate_poses[i][assignment_a[i]]) @
                  candidate_poses[i][assignment_b[i]]
                  for i in range(count)]
        reference = deltas[0]
        return all(
            np.linalg.norm(delta[:3, 3] - reference[:3, 3]) < 1e-5 and
            Rotation.from_matrix(reference[:3, :3].T @ delta[:3, :3]).magnitude()
            < math.radians(0.01)
            for delta in deltas[1:])

    # Different per-sample assignments with nearly identical global score are
    # genuinely ambiguous; a shared D4 change is just a board-frame gauge.
    competing = next((item for item in results[1:]
                      if item[1] != best[1] and
                      not same_global_board_relabel(best[1], item[1])), None)
    ambiguous = bool(competing and
                     competing[0] - best[0] < max(0.25, best[0] * 0.01))
    return best[1], best[0], ambiguous


def solve_handeye(samples, mode, candidate_poses=None):
    if len(samples) < MIN_SOLVE_SAMPLES:
        raise ValueError(f'至少需要 {MIN_SOLVE_SAMPLES} 组样本，当前 {len(samples)} 组')
    input_samples = len(samples)
    if candidate_poses is not None:
        if len(candidate_poses) != len(samples):
            raise ValueError('PnP 候选数量必须与样本数量一致')
        assignments, candidate_score, orientation_ambiguous = \
            _resolve_orientation_candidates(
                [item[0] for item in samples], candidate_poses, mode)
        samples = [(item[0], candidate_poses[i][assignments[i]])
                   for i, item in enumerate(samples)]
    else:
        assignments = [0] * len(samples)
        candidate_score = None
        orientation_ambiguous = False
    samples, rejected_positions = reject_inconsistent_samples(samples)
    if len(samples) < MIN_SOLVE_SAMPLES:
        raise ValueError(
            f'剔除几何不一致样本后仅剩 {len(samples)} 组，至少需要 {MIN_SOLVE_SAMPLES} 组')

    T_x_park = _opencv_handeye(samples, mode)
    method_crosscheck = _opencv_method_crosscheck(
        samples, mode, T_x_park)
    park_rotation = np.asarray(T_x_park[:3, :3], dtype=float)
    if (not np.isfinite(T_x_park).all() or
            abs(float(np.linalg.det(park_rotation)) - 1.0) > 1e-4):
        # Park can return a non-rigid seed on degenerate eye-to-hand samples.
        # Keep its report, but initialize the same SE(3) refinement from a
        # finite proper rotation instead of passing an invalid matrix to SciPy.
        try:
            seed = _opencv_handeye(
                samples, mode, cv2.CALIB_HAND_EYE_DANIILIDIS)
        except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError(f'手眼求解失败：Park 初值无效且备用方法失败：{exc}') from exc
        if not np.isfinite(seed).all():
            raise ValueError('手眼求解失败：备用方法输出了非有限初值')
        u, _, vt = np.linalg.svd(seed[:3, :3])
        seed[:3, :3] = u @ vt
        if np.linalg.det(seed[:3, :3]) < 0:
            vt[-1] *= -1
            seed[:3, :3] = u @ vt
        T_x_park = seed
    T_x = _refine_fixed_board(samples, T_x_park, mode)
    R_x, t_x = T_x[:3, :3], T_x[:3, 3]
    if not np.all(np.isfinite(R_x)) or not np.all(np.isfinite(t_x)):
        raise ValueError('手眼求解失败：旋转或平移输出了非有限值')
    det = float(np.linalg.det(R_x))
    if abs(det - 1.0) > 1e-4:
        raise ValueError(
            f'手眼求解退化：旋转矩阵行列式 {det:.6f}（应为 +1），'
            '不是刚体旋转，结果不可用；请检查样本姿态一致性后重新采集。')
    T_x = np.eye(4)
    T_x[:3, :3] = R_x
    T_x[:3, 3] = t_x.reshape(3)

    positions = []
    rotations = []
    for T_base_tcp, T_cam_board in samples:
        if mode == EYE_IN_HAND:
            # Board pose in the base frame: base<-tcp * tcp<-cam * cam<-board
            board_pose = T_base_tcp @ T_x @ T_cam_board
        else:
            # Board pose in the TCP frame should be constant:
            # tcp<-base * base<-cam * cam<-board
            board_pose = np.linalg.inv(T_base_tcp) @ T_x @ T_cam_board
        positions.append(board_pose[:3, 3])
        rotations.append(Rotation.from_matrix(board_pose[:3, :3]))

    positions = np.asarray(positions)
    mean_pos = positions.mean(axis=0)
    translation_deviation_mm = float(
        np.mean(np.linalg.norm(positions - mean_pos, axis=1)) * 1000.0)
    translation_residuals_mm = np.linalg.norm(
        positions - mean_pos, axis=1) * 1000.0
    mean_matrix = np.mean([item.as_matrix() for item in rotations], axis=0)
    u, _, vt = np.linalg.svd(mean_matrix)
    mean_rotation = Rotation.from_matrix(u @ vt)
    rotation_deviation_deg = float(
        np.mean([(mean_rotation.inv() * item).magnitude()
                 for item in rotations]) * 180.0 / math.pi)
    rotation_residuals_deg = np.asarray([
        (mean_rotation.inv() * item).magnitude() * 180.0 / math.pi
        for item in rotations])

    result = {
        'translation_xyz_m': t_x.reshape(3).tolist(),
        'rotation_xyzw': Rotation.from_matrix(R_x).as_quat().tolist(),
        'translation_deviation_mm': translation_deviation_mm,
        'translation_residual_median_mm': float(
            np.median(translation_residuals_mm)),
        'translation_residual_p95_mm': float(
            np.percentile(translation_residuals_mm, 95)),
        'translation_residual_max_mm': float(
            np.max(translation_residuals_mm)),
        'rotation_deviation_deg': rotation_deviation_deg,
        'rotation_residual_p95_deg': float(
            np.percentile(rotation_residuals_deg, 95)),
        'rotation_residual_max_deg': float(
            np.max(rotation_residuals_deg)),
        'input_samples': input_samples,
        'rejected_sample_positions': rejected_positions,
        'orientation_candidate_indices': list(assignments),
        'orientation_candidate_score': candidate_score,
        'orientation_ambiguous': orientation_ambiguous,
        'solver_method_crosscheck': method_crosscheck,
        'refinement': 'robust fixed-board SE(3) soft-L1',
    }
    return result


def validate_handeye_holdout(samples, mode, candidate_poses=None,
                             holdout_stride=5,
                             translation_target_mm=3.0,
                             p95_target_mm=5.0,
                             rotation_target_deg=0.5):
    """Fit on a deterministic subset and evaluate untouched fixed-board poses.

    Candidate orientations for held-out images are selected only after fitting
    the training set.  The final calibration must not use these metrics as a
    training score or call the result successful when validation fails.
    """
    count = len(samples)
    validation_indices = list(range(holdout_stride - 1, count, holdout_stride))
    training_indices = [i for i in range(count) if i not in validation_indices]
    if len(validation_indices) < 2 or len(training_indices) < 3:
        return {'available': False, 'passed': False,
                'reason': '样本不足以建立独立留出集',
                'training_samples': len(training_indices),
                'validation_samples': len(validation_indices)}
    train_samples = [samples[i] for i in training_indices]
    train_candidates = (None if candidate_poses is None else
                        [candidate_poses[i] for i in training_indices])
    try:
        trained = solve_handeye(train_samples, mode, train_candidates)
    except (ValueError, cv2.error) as exc:
        return {'available': False, 'passed': False,
                'reason': f'训练子集无法求解：{exc}',
                'training_samples': len(training_indices),
                'validation_samples': len(validation_indices)}
    T_x = np.eye(4)
    T_x[:3, :3] = Rotation.from_quat(trained['rotation_xyzw']).as_matrix()
    T_x[:3, 3] = trained['translation_xyz_m']
    if train_candidates is None:
        chosen_train = train_samples
    else:
        train_assignments = trained['orientation_candidate_indices']
        chosen_train = [(train_samples[j][0], train_candidates[j][idx])
                        for j, idx in enumerate(train_assignments)]
    center = _robust_pose_center(_fixed_pose_set(chosen_train, T_x, mode))
    t_errors, r_errors, ambiguous_indices, sample_residuals = [], [], [], []
    for input_index in validation_indices:
        A, default_C = samples[input_index]
        options = ([default_C] if candidate_poses is None else
                   candidate_poses[input_index])
        scored = []
        for candidate_index, C in enumerate(options):
            fixed_pose = _fixed_pose_set([(A, C)], T_x, mode)[0]
            scored.append((_pose_distance(center, fixed_pose), candidate_index,
                           fixed_pose))
        scored.sort(key=lambda item: item[0])
        if (len(scored) > 1 and
                scored[1][0] - scored[0][0] <
                max(0.25, scored[0][0] * 0.01)):
            ambiguous_indices.append(input_index)
        residual = np.linalg.inv(center) @ scored[0][2]
        t_errors.append(float(np.linalg.norm(residual[:3, 3]) * 1000.0))
        r_errors.append(float(math.degrees(Rotation.from_matrix(
            residual[:3, :3]).magnitude())))
        sample_residuals.append({
            'position': input_index,
            'candidate_index': scored[0][1],
            'translation_mm': t_errors[-1],
            'rotation_deg': r_errors[-1],
        })
    t_median = float(np.median(t_errors))
    t_p95 = float(np.percentile(t_errors, 95))
    r_median = float(np.median(r_errors))
    r_p95 = float(np.percentile(r_errors, 95))
    passed = (not ambiguous_indices and t_median <= translation_target_mm and
              t_p95 <= p95_target_mm and r_p95 <= rotation_target_deg)
    return {
        'available': True,
        'passed': bool(passed),
        'training_samples': len(training_indices),
        'validation_samples': len(validation_indices),
        'validation_positions': validation_indices,
        'translation_median_mm': t_median,
        'translation_p95_mm': t_p95,
        'translation_max_mm': float(np.max(t_errors)),
        'rotation_median_deg': r_median,
        'rotation_p95_deg': r_p95,
        'rotation_max_deg': float(np.max(r_errors)),
        'ambiguous_positions': ambiguous_indices,
        'sample_residuals': sample_residuals,
        'targets': {
            'translation_median_mm': translation_target_mm,
            'translation_p95_mm': p95_target_mm,
            'rotation_p95_deg': rotation_target_deg,
        },
    }
