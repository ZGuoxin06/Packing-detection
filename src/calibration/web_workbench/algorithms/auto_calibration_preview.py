"""Offline inspection of recorded TCP or legacy joint poses; never sends motion."""

import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(value, length):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if result.shape != (length,) or not np.isfinite(result).all():
        return None
    return result


def _same_pose(target, candidate):
    if target["kind"] != candidate["kind"]:
        return False
    if target["kind"] == "joint_pose":
        return bool(np.max(np.abs(np.asarray(target["joints_rad"])
                                  - np.asarray(candidate["joints_rad"])))
                   < math.radians(2.0))
    xyz = np.asarray(target["xyz_m"]) - np.asarray(candidate["xyz_m"])
    quat_a = np.asarray(target["quat_xyzw"])
    quat_b = np.asarray(candidate["quat_xyzw"])
    angle = 2.0 * math.acos(float(np.clip(abs(np.dot(quat_a, quat_b)), 0.0, 1.0)))
    return bool(np.linalg.norm(xyz) < 0.001 and angle < math.radians(2.0))


def _tcp_target(record, pose):
    xyz = _vector(pose.get("xyz_m"), 3)
    quat = _vector(pose.get("quat_xyzw"), 4)
    if xyz is None or quat is None or np.linalg.norm(quat) < 1e-9:
        return None
    quat = quat / np.linalg.norm(quat)
    native_xyz = _vector(pose.get("native_xyz_mm"), 3)
    native_angles = _vector(pose.get("native_rx_ry_rz_deg"), 3)
    if native_xyz is None:
        native_xyz = xyz * 1000.0
    display_angles = Rotation.from_quat(quat).as_euler("xyz", degrees=True)
    target = {
        "sample": record.get("index"), "kind": "tcp_pose",
        "xyz_m": xyz.tolist(), "quat_xyzw": quat.tolist(),
        "xyz_rxryrz": np.concatenate((native_xyz, display_angles)).tolist(),
        "euler_convention": "xyz_extrinsic_deg",
        "source_euler_convention": pose.get("euler_convention", "unknown"),
        "source": pose.get("source", record.get("pose_source", "unknown")),
        "timestamp_ns": pose.get("timestamp_ns"),
        "timing_verified": pose.get("timing_verified") is True,
    }
    if native_angles is not None:
        target["native_rx_ry_rz_deg"] = native_angles.tolist()
    return target


def _joint_target(record, joints):
    return {
        "sample": record.get("index"), "kind": "joint_pose",
        "joints_rad": joints.tolist(),
        "joints_deg": np.degrees(joints).tolist(),
        "source": record.get("pose_source", "legacy_joint_record"),
        "timestamp_ns": record.get("timestamp_ns"),
        "timing_verified": record.get("timing_verified") is True,
    }


def recorded_pose_preview(records, side, camera_id, limit=30):
    """List distinct historical targets for review, without path validation."""
    if side not in ("left", "right") or not camera_id:
        raise ValueError("请选择机械臂和相机")
    try:
        limit = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValueError("预览数量必须是整数") from exc
    if limit <= 0:
        raise ValueError("预览数量必须大于零")
    selected = []
    for record in records:
        if (record.get("kind") != "single" or record.get("side") != side or
                record.get("camera_id") != camera_id or
                record.get("workflow") != "eye_in_hand"):
            continue
        pose = record.get("pose")
        target = _tcp_target(record, pose) if isinstance(pose, dict) else None
        if target is None:
            joints = _vector(record.get("joints_rad"), 6)
            target = _joint_target(record, joints) if joints is not None else None
        if target is None or any(_same_pose(target, old) for old in selected):
            continue
        selected.append(target)
        if len(selected) >= limit:
            break
    canonical = json.dumps(selected, sort_keys=True, separators=(",", ":"),
                           allow_nan=False).encode("utf-8")
    return {
        "kind": "historical_pose_preview", "side": side,
        "camera_id": camera_id, "targets": selected,
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "executable": False,
        "blockers": [
            "仅列出历史 TCP 或关节位置，未验证关节限位、碰撞或连接路径",
            "控制器实际插补轨迹尚未验证",
            "控制器停止、取消和通信故障处理尚未验证",
            "SDK 与 TF 的坐标系和 TCP 关系尚未独立确认",
            "相机视野、现场障碍物和线缆尚未建模",
        ],
    }
