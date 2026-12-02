#!/usr/bin/env python3
"""Stereo extrinsics and dual-arm base composition.

All matrices are 4x4 homogeneous transforms written as T_parent_child,
i.e. they map a point from the child frame into the parent frame. Translations
are in metres and SciPy quaternions use xyzw order.

Stereo calibration here uses the shared 7x7 board: for every captured pair
we solve PnP in each camera and compose

    T_camA_camB = T_camA_board @ inv(T_camB_board)

then average the relative transforms over all pairs. This is a pose average,
not the same objective as a joint pixel-level stereo calibration.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation


def matrix_from_xyz_quat(xyz, quat):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(quat).as_matrix()
    matrix[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return matrix


def xyz_quat_from_matrix(matrix):
    return (matrix[:3, 3].tolist(),
            Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist())


def average_transforms(transforms):
    """Average translation and rotation; also return the spread."""
    if not transforms:
        raise ValueError('没有可平均的位姿变换')
    positions = np.asarray([matrix[:3, 3] for matrix in transforms])
    mean_pos = positions.mean(axis=0)
    translation_deviation_mm = float(
        np.mean(np.linalg.norm(positions - mean_pos, axis=1)) * 1000.0)

    rotations = [Rotation.from_matrix(matrix[:3, :3]) for matrix in transforms]
    mean_matrix = np.mean([item.as_matrix() for item in rotations], axis=0)
    u, _, vt = np.linalg.svd(mean_matrix)
    mean_rotation = Rotation.from_matrix(u @ vt)
    rotation_deviation_deg = float(np.mean([
        (mean_rotation.inv() * item).magnitude() for item in rotations
    ]) * 180.0 / math.pi)

    average = np.eye(4)
    average[:3, :3] = mean_rotation.as_matrix()
    average[:3, 3] = mean_pos
    return average, translation_deviation_mm, rotation_deviation_deg


def solve_stereo_from_camera_board_poses(poses):
    """poses: list of (T_camA_board, T_camB_board).

    Returns T_camA_camB plus the translation/rotation spread across pairs.

    One synchronized pair already fixes the relative pose:
    T_camA_camB = T_camA_board @ inv(T_camB_board).  Extra pairs only add
    redundancy — with a single pair the spread is undefined (returned as
    None) because there is nothing to average against.
    """
    if len(poses) < 1:
        raise ValueError('至少需要一对双目样本')
    relative = [T_cam_a_board @ np.linalg.inv(T_cam_b_board)
                for T_cam_a_board, T_cam_b_board in poses]
    T_parent_child, trans_mm, rot_deg = average_transforms(relative)
    single = len(relative) == 1
    return {
        'T_parent_child': T_parent_child,
        'baseline_m': float(np.linalg.norm(T_parent_child[:3, 3])),
        'pairs': len(relative),
        'single_pair': single,
        'translation_deviation_mm': None if single else trans_mm,
        'rotation_deviation_deg': None if single else rot_deg,
    }


def solve_stereo_with_orientation_candidates(candidate_pairs):
    """Resolve each pair's relative D4 label using a fixed-camera constraint.

    Each item contains (candidate_index, T_camA_board, T_camB_board) tuples.
    Every pair contributes to the final average, including outliers. A
    multi-start truncated objective is used only for selecting labels; it is
    not an accuracy measurement or independent validation.
    """
    if not candidate_pairs or any(not row for row in candidate_pairs):
        raise ValueError('每对双目样本至少需要一个候选')
    relative = [[(idx, a @ np.linalg.inv(b)) for idx, a, b in row]
                for row in candidate_pairs]

    def errors(anchor, candidate):
        distance = float(np.linalg.norm(anchor[:3, 3] - candidate[:3, 3]) * 1000)
        angle = math.degrees(Rotation.from_matrix(
            anchor[:3, :3].T @ candidate[:3, :3]).magnitude())
        return distance, angle

    def assignments(anchor):
        selected = []
        for row in relative:
            costs = [sum(v * v for v in (d / 30.0, a / 10.0))
                     for _, transform in row for d, a in [errors(anchor, transform)]]
            selected.append(int(np.argmin(costs)))
        return tuple(selected)

    def evaluate(indices):
        transforms = [row[index][1] for row, index in zip(relative, indices)]
        center, trans, rot = average_transforms(transforms)
        residuals = [errors(center, t) for t in transforms]
        score = sum(min((d / 30.0)**2 + (a / 10.0)**2, 100.0)
                    for d, a in residuals)
        return score, center, trans, rot, residuals

    solutions = {}
    for row in relative:
        for _, seed in row:
            indices = assignments(seed)
            for _ in range(12):
                _, center, _, _, _ = evaluate(indices)
                updated = assignments(center)
                if updated == indices:
                    break
                indices = updated
            solutions[indices] = evaluate(indices)
    ordered = sorted(solutions.items(), key=lambda item: item[1][0])
    indices, (score, center, trans, rot, residuals) = ordered[0]
    alternative = next((values[0] for _, values in ordered[1:]
                        if errors(center, values[1])[0] > 30.0 or
                        errors(center, values[1])[1] > 10.0), None)
    ambiguous = (len(relative) < 3 or trans > 30.0 or rot > 5.0 or
                 (alternative is not None and alternative <= score * 1.25 + 1.0))
    return {
        'T_parent_child': center,
        'baseline_m': float(np.linalg.norm(center[:3, 3])),
        'single_pair': len(relative) == 1,
        'translation_deviation_mm': None if len(relative) == 1 else trans,
        'rotation_deviation_deg': None if len(relative) == 1 else rot,
        'orientation_candidate_indices': [row[i][0] for row, i in zip(relative, indices)],
        'orientation_ambiguous': bool(ambiguous),
        'orientation_score': float(score),
        'orientation_alternative_score': (float(alternative)
                                          if alternative is not None else None),
        'pair_residuals': [{'translation_mm': d, 'rotation_deg': a}
                           for d, a in residuals],
    }


def compose_external_pair(T_left_base_camera, T_right_base_camera):
    """Dual-arm base transform from one external camera calibrated against
    both arm bases.

    T_left_base_right_base = T_left_base_camera @ inv(T_right_base_camera)
    """
    return T_left_base_camera @ np.linalg.inv(T_right_base_camera)


def compose_wrist_stereo(T_left_tcp_left_cam, T_right_tcp_right_cam,
                         T_left_cam_right_cam,
                         T_left_base_left_tcp, T_right_base_right_tcp):
    """Dual-arm base transform from two eye-in-hand results + wrist stereo.

    T_left_base_right_base =
        T_left_base_left_tcp
        @ T_left_tcp_left_cam
        @ T_left_cam_right_cam
        @ inv(T_right_tcp_right_cam)
        @ inv(T_right_base_right_tcp)
    """
    return (T_left_base_left_tcp
            @ T_left_tcp_left_cam
            @ T_left_cam_right_cam
            @ np.linalg.inv(T_right_tcp_right_cam)
            @ np.linalg.inv(T_right_base_right_tcp))


def compose_external_bridge(T_base_tcp, T_tcp_wrist_cam,
                            T_wrist_cam_external):
    """Fixed external camera extrinsic via a wrist camera bridge.

    The board stays fixed in the world and never moves with the arm, so the
    external camera cannot be solved with a classic eye-to-hand fit.  Instead:

      T_base_external = T_base_tcp @ T_tcp_wrist_cam @ T_wrist_cam_external

    where the stereo term is captured at one stationary pose and the TCP pose
    is the one recorded with those stereo samples.  Every factor is a fixed
    quantity, so the composed result stays valid for any later arm pose.
    """
    return T_base_tcp @ T_tcp_wrist_cam @ T_wrist_cam_external


def invert(matrix):
    return np.linalg.inv(matrix)
