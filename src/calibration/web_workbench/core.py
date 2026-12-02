# -*- coding: utf-8 -*-
"""Windows 本地标定工作台核心：无 ROS、无运动控制。"""

from __future__ import annotations

import copy
import cv2
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from config import PROJECT_ROOT
from src.cameras.camera_hub import CameraHub
from src.calibration.calibrate_handeye import resolve_output_file, save_se3_result
from src.calibration.web_workbench.algorithms.auto_calibration_preview import recorded_pose_preview
from src.calibration.web_workbench.algorithms.auto_calibration_sim import OfflineCalibrationTask
from src.calibration.web_workbench.algorithms.board_detect import find_grid
from src.calibration.web_workbench.algorithms.config import (
    BOARD_PITCH_MM,
    DUAL_ARM,
    EYE_IN_HAND,
    EYE_TO_HAND,
    MIN_SOLVE_SAMPLES,
    STEREO,
    TARGET_SAMPLES,
    WORKFLOWS,
)
from src.calibration.web_workbench.algorithms.handeye_solver import (
    rotation_axis_coverage,
    solve_handeye,
    validate_handeye_holdout,
)
from src.calibration.web_workbench.algorithms.pnp import (
    board_object_points,
    detect_centers,
    pnp_candidates,
    pnp_pose,
    validate_intrinsics,
)
from src.calibration.web_workbench.algorithms.quality_gate import (
    handeye_write_block_reason,
    reprojection_write_block_reason,
)
from src.calibration.web_workbench.algorithms.stereo_solver import (
    compose_external_bridge,
    compose_external_pair,
    compose_wrist_stereo,
    matrix_from_xyz_quat,
    solve_stereo_with_orientation_candidates,
    xyz_quat_from_matrix,
)
from src.calibration.web_workbench.models import (
    CalibrationError,
    Session,
    Solution,
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    load_json,
    load_jsonl,
    safe_component,
    sha256_bytes,
    sha256_file,
    utc_now,
)


SITE_KEYS = ("site_1", "site_2", "site_3", "site_4")
SITE_LABELS = {
    "site_1": "Site1",
    "site_2": "Site2",
    "site_3": "Site3",
    "site_4": "Site4",
}
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def open_in_file_manager(path: Path) -> None:
    target = str(Path(path))
    if sys.platform.startswith("win"):
        os.startfile(target)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        subprocess.Popen(["xdg-open", target])


def _natural_key(text: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def _matrix_from_pose(pose: dict) -> np.ndarray:
    if not isinstance(pose, dict):
        raise CalibrationError("位姿必须是对象")
    if pose.get("matrix") is not None:
        matrix = np.asarray(pose["matrix"], dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise CalibrationError("位姿矩阵必须是有限的 4×4 矩阵")
        rotation = matrix[:3, :3]
        if (not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6)
                or abs(float(np.linalg.det(rotation)) - 1.0) > 1e-4
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)):
            raise CalibrationError("位姿矩阵必须是有效的刚体齐次变换")
        return matrix
    xyz = pose.get("xyz_m", pose.get("xyz"))
    quat = pose.get("quat_xyzw")
    if xyz is None or quat is None:
        raise CalibrationError("位姿缺少 xyz 与 quat_xyzw")
    xyz = np.asarray(xyz, dtype=np.float64).reshape(3)
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    if not np.isfinite(xyz).all() or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-9:
        raise CalibrationError("位姿包含非有限值或零四元数")
    return matrix_from_xyz_quat(xyz, quat / np.linalg.norm(quat))


def _pose_dict(matrix: np.ndarray) -> dict:
    xyz, quat = xyz_quat_from_matrix(matrix)
    return {"xyz_m": xyz, "quat_xyzw": quat}


def _validate_transform_result(result: dict) -> str:
    parent = result.get("parent_frame")
    child = result.get("child_frame")
    if not parent or not child or parent == child:
        return "父子坐标系为空或相同"
    try:
        xyz = np.asarray(result["translation_xyz_m"], dtype=np.float64).reshape(3)
        quat = np.asarray(result["rotation_xyzw"], dtype=np.float64).reshape(4)
    except (KeyError, TypeError, ValueError) as exc:
        return f"变换数据缺失或无效：{exc}"
    if not np.isfinite(xyz).all() or not np.isfinite(quat).all():
        return "变换包含非有限值"
    if abs(float(np.linalg.norm(quat)) - 1.0) > 1e-3:
        return "四元数未归一化"
    return ""


class WorkbenchCore:
    """一个 Qt 进程拥有的工作台状态机；HTTP 服务只是它的适配层。"""

    def __init__(self, camera_hub: CameraHub, project_root: str | Path | None = None):
        self.project_root = Path(project_root or PROJECT_ROOT).resolve()
        self.camera_hub = camera_hub
        self.sessions_root = self.project_root / "calibration_data" / "web_sessions"
        self.results_root = self.project_root / "config" / "calibration_results"
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        self.results_root.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._action_lock = threading.RLock()
        self._logs: deque[dict] = deque(maxlen=200)
        self._intrinsics: dict[str, dict] = {}
        self._marker_offsets: dict[str, int] = {}
        self._board_status: dict[str, str] = {}
        self._last_solution: Solution | None = None
        self._session: Session | None = None
        self._robots: dict[str, Any] = {}
        self._robot_ips = {"left": "192.168.10.200", "right": "192.168.10.200"}
        self._robot_errors: dict[str, str] = {}
        self._auto_task = OfflineCalibrationTask()

        cameras = self._ordered_cameras()
        ids = [item["id"] for item in cameras]
        self.workflow = EYE_IN_HAND
        self.side = "left"
        self.camera_count = 2 if len(ids) > 1 else 1
        self.site_count = 2 if len(ids) > 1 else 1
        self.sites = {site: "" for site in SITE_KEYS}
        for site, camera_id in zip(SITE_KEYS, ids[:self.site_count]):
            self.sites[site] = camera_id
        self.site_a = SITE_KEYS[0]
        self.site_b = SITE_KEYS[1]
        self.camera_a = ""
        self.camera_b = ""
        self.board_pitch_mm = BOARD_PITCH_MM
        self.pose_source = "offline_or_readonly_controller"
        self._apply_default_selection()

    # ------------------------------------------------------------------ state
    def _ordered_cameras(self) -> list[dict]:
        cameras = self.camera_hub.list_cameras()
        return sorted(
            cameras,
            key=lambda item: 0 if item.get("driver") == "hikvision" else 1,
        )

    def _site_for_camera(self, camera_id: str) -> str:
        return next((site for site in SITE_KEYS if self.sites.get(site) == camera_id), "")

    def _apply_default_selection(self) -> None:
        if self.workflow == DUAL_ARM:
            self.camera_a = ""
            self.camera_b = ""
            return
        self.camera_a = self.sites.get(self.site_a) or ""
        self.camera_b = (self.sites.get(self.site_b) or "") if self.workflow == STEREO else ""

    def _mark_stale(self) -> None:
        if self._last_solution is not None:
            self._last_solution.stale = True

    def log(self, message: str, level: str = "info") -> None:
        item = {"t": utc_now(), "level": level, "message": str(message)}
        with self._lock:
            self._logs.append(item)

    def _active_cameras(self) -> list[str]:
        if self.workflow == STEREO:
            return [cid for cid in (self.camera_a, self.camera_b) if cid]
        return [self.camera_a] if self.camera_a else []

    def _camera_sites(self, camera_ids: list[str]) -> dict[str, str]:
        ids = set(camera_ids)
        return {
            camera_id: site
            for site, camera_id in self.sites.items()
            if camera_id and camera_id in ids
        }

    def _dataset_hash(self) -> str:
        if self._session is None or not self._session.records_path.is_file():
            return ""
        return sha256_file(self._session.records_path)

    def _robot_pose(self, side: str) -> dict | None:
        robot = self._robots.get(side)
        if robot is None:
            return None
        try:
            values = np.asarray(robot.get_pose(), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            self._robot_errors[side] = f"机械臂反馈格式无效：{exc}"
            return None
        if values.shape != (6,) or not np.isfinite(values).all():
            self._robot_errors[side] = "机械臂反馈必须包含 6 个有限数值"
            return None
        xyz_mm = values[:3]
        angles_deg = values[3:]
        quat = Rotation.from_euler("xyz", angles_deg, degrees=True).as_quat()
        return {
            "xyz_m": (xyz_mm * 0.001).tolist(),
            "quat_xyzw": quat.tolist(),
            "xyz_rxryrz": np.concatenate((xyz_mm, angles_deg)).tolist(),
            "euler_convention": "xyz_extrinsic_deg",
            "native_xyz_mm": xyz_mm.tolist(),
            "native_rx_ry_rz_deg": angles_deg.tolist(),
            "source": "readonly_controller",
            "timestamp_ns": time.time_ns(),
            "timing_verified": False,
        }

    def _session_summary(self) -> dict | None:
        if self._session is None:
            return None
        return {
            "dir": str(self._session.path),
            "name": self._session.path.name,
            "records": len(self._session.records()),
            "next_sample": self._session.next_index(),
        }

    def _write_review(self, solution: Solution) -> tuple[str, list[str], str]:
        result = solution.result
        hard = _validate_transform_result(result)
        if solution.kind in ("handeye", "stereo"):
            if not solution.dataset_hash or solution.dataset_hash != self._dataset_hash():
                hard = hard or "样本集已变化，请重新求解"
        warnings: list[str] = []

        def add(message: str) -> None:
            if message and message not in warnings:
                warnings.append(message)

        if solution.kind == "handeye":
            strict_reason = handeye_write_block_reason(result, policy="strict")
            numeric = copy.deepcopy(result)
            numeric["tf_timestamp_unverified_samples"] = []
            numeric_reason = handeye_write_block_reason(numeric, policy="relaxed")
            add(strict_reason)
            add(numeric_reason)
            if result.get("timing_verified") is not True:
                add("图像与机械臂位姿的时钟同步未经 ROS/TF 独立验证；档案将记录 timing_verified=false")
            if result.get("valid_samples", 0) < TARGET_SAMPLES:
                add(f"有效样本仅 {result.get('valid_samples', 0)} 组，建议补采到 {TARGET_SAMPLES} 组")
            if numeric_reason:
                hard = hard or numeric_reason
        elif solution.kind == "stereo":
            if result.get("orientation_ambiguous"):
                hard = hard or "圆点板方向候选仍存在歧义"
            if int(result.get("valid_pairs", 0)) < 3:
                hard = hard or "至少需要 3 对有效双目样本"
            reprojection_reason = reprojection_write_block_reason(result)
            if reprojection_reason:
                hard = hard or reprojection_reason
            try:
                if float(result.get("translation_deviation_mm")) > 5.0:
                    hard = hard or "双目平移离散超过 5 mm"
                if float(result.get("rotation_deviation_deg")) > 1.0:
                    hard = hard or "双目旋转离散超过 1°"
            except (TypeError, ValueError):
                hard = hard or "双目离散指标缺失"
            if result.get("timing_verified") is not True:
                add("双目图像为顺序采集或离线导入，曝光同步未独立验证")
            if int(result.get("valid_pairs", 0)) < TARGET_SAMPLES:
                add(f"有效双目样本仅 {result.get('valid_pairs', 0)} 对，建议补采到 {TARGET_SAMPLES} 对")
        elif solution.kind == "dual_arm":
            inputs = result.get("inputs") or []
            if not inputs:
                hard = hard or "双臂组合缺少输入结果"
            for item in inputs:
                try:
                    path = Path(item["path"]).resolve()
                    expected_hash = str(item["sha256"])
                except (KeyError, TypeError, ValueError):
                    hard = hard or "双臂组合输入结果记录无效"
                    continue
                if self.results_root.resolve() not in path.parents or not path.is_file():
                    hard = hard or "双臂组合输入结果已丢失"
                elif sha256_file(path) != expected_hash:
                    hard = hard or "双臂组合输入结果已变化，请重新组合"
            add("双臂组合结果继承输入结果的时间同步与精度限制")
            if result.get("timing_verified") is not True:
                add("组合结果未获得独立的时间同步验证")
        else:
            hard = hard or "未知标定结果类型"

        payload = {
            "kind": solution.kind,
            "result": _jsonable(result),
            "target": str(solution.target_path),
            "dataset_hash": solution.dataset_hash,
            "npy_path": str(solution.npy_path or ""),
        }
        token = sha256_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":"), allow_nan=False).encode("utf-8"))
        return hard, warnings, token

    def state(self) -> dict:
        with self._lock:
            cameras = self.camera_hub.list_cameras()
            ordered = sorted(
                cameras,
                key=lambda item: 0 if item.get("driver") == "hikvision" else 1,
            )
            channels = {}
            for item in cameras:
                cid = item["id"]
                channel = self.camera_hub.channel_state(cid)
                intrinsics = self._get_intrinsics(cid)
                channel["intrinsics_ready"] = intrinsics is not None
                channel["intrinsics_source"] = (
                    str(intrinsics.get("source") or "unknown") if intrinsics is not None else "missing")
                channel["intrinsics_message"] = ""
                if intrinsics is None:
                    try:
                        channel["intrinsics_message"] = str(
                            self.camera_hub.intrinsics_detail(cid).get("message") or "")
                    except (ValueError, TypeError):
                        channel["intrinsics_message"] = ""
                channel["intrinsics"] = None if intrinsics is None else {
                    "fx": float(intrinsics["camera_matrix"][0][0]),
                    "fy": float(intrinsics["camera_matrix"][1][1]),
                    "cx": float(intrinsics["camera_matrix"][0][2]),
                    "cy": float(intrinsics["camera_matrix"][1][2]),
                    "width": intrinsics.get("width") or channel["width"],
                    "height": intrinsics.get("height") or channel["height"],
                    "distortion": intrinsics.get("distortion", []),
                    "manual": bool(intrinsics.get("manual")),
                    "source": channel["intrinsics_source"],
                }
                channel["board_status"] = self._board_status.get(cid, "未采集")
                channel["marker_offset"] = self._marker_offsets.get(cid, 0)
                channels[cid] = channel
            arms = {}
            for side in ("left", "right"):
                pose = self._robot_pose(side)
                arms[side] = {
                    "connected": side in self._robots,
                    "ip": self._robot_ips[side],
                    "pose": None if pose is None else {
                        "xyz_mm": pose["native_xyz_mm"],
                        "rx_ry_rz_deg": pose["native_rx_ry_rz_deg"],
                        "xyz_rxryrz": pose["xyz_rxryrz"],
                        "xyz_m": pose["xyz_m"],
                        "quat_xyzw": pose["quat_xyzw"],
                    },
                    "feedback_only": True,
                    "last_error": self._robot_errors.get(side, ""),
                }
            hard, warnings, token = ("", [], "")
            if self._last_solution is not None:
                hard, warnings, token = self._write_review(self._last_solution)
            return {
                "workflows": WORKFLOWS,
                "mode_labels": {key: value["label"] for key, value in WORKFLOWS.items()},
                "cameras": {item["id"]: item for item in cameras},
                "applied": self._applied(),
                "workflow": self.workflow,
                "side": self.side,
                "camera_a": self.camera_a,
                "camera_b": self.camera_b,
                "camera_count": self.camera_count,
                "camera_order": [item["id"] for item in ordered],
                "visible_cameras": [item["id"] for item in ordered[:self.camera_count]],
                "site_count": self.site_count,
                "sites": {site: self.sites.get(site, "") for site in SITE_KEYS},
                "site_labels": dict(SITE_LABELS),
                "active_cameras": self._active_cameras(),
                "channels": channels,
                "arms": arms,
                "session": self._session_summary(),
                "solution_ready": self._last_solution is not None,
                "solution_stale": bool(self._last_solution and self._last_solution.stale),
                "solution_write_policy": "operator_confirmed_warning" if warnings else "standard",
                "solution_write_target": str(self._last_solution.target_path) if self._last_solution else "",
                "solution_write_block_reason": hard,
                "solution_write_warnings": warnings,
                "solution_write_confirmation_token": token,
                "board_pitch_mm": self.board_pitch_mm,
                "pose_source": self.pose_source,
                "pose_source_options": ["offline", "readonly_controller"],
                "auto_calibration_simulation": self._auto_task.snapshot(),
                "min_solve_samples": MIN_SOLVE_SAMPLES,
                "target_samples": TARGET_SAMPLES,
                "results": self._list_results(),
                "dual_arm": self._dual_arm_state(),
                "logs": list(self._logs),
                "safety": {
                    "motion_enabled": False,
                    "loopback_only": True,
                    "timing_verification": "not_available",
                    "robot_mode": "feedback_only",
                },
                "server_time": utc_now(),
            }

    # -------------------------------------------------------------- selection
    def select(self, workflow: str, camera_a: str = "", camera_b: str = "", side: str = "left") -> dict:
        with self._action_lock:
            if workflow not in WORKFLOWS:
                raise CalibrationError("未知标定流程")
            known = {item["id"] for item in self.camera_hub.list_cameras()}
            if workflow == DUAL_ARM:
                camera_a = ""
                camera_b = ""
            elif workflow != STEREO:
                camera_b = ""
            for cid in (camera_a, camera_b):
                if cid and cid not in known:
                    raise CalibrationError(f"未知相机：{cid}")
            if not side:
                side = self.side
            if side not in ("left", "right"):
                raise CalibrationError("机械臂侧别必须是 left 或 right")
            kind = WORKFLOWS[workflow]["kind"]
            if kind == "capture" and not camera_a:
                raise CalibrationError("请选择相机A")
            if workflow == STEREO and (not camera_b or camera_a == camera_b):
                raise CalibrationError("双目标定必须选择两台不同相机")
            site_a = self._site_for_camera(camera_a)
            if site_a:
                self.site_a = site_a
            site_b = self._site_for_camera(camera_b)
            if site_b:
                self.site_b = site_b
            changed = (workflow, camera_a, camera_b, side) != (
                self.workflow, self.camera_a, self.camera_b, self.side)
            self.workflow = workflow
            self.camera_a = camera_a
            self.camera_b = camera_b
            self.side = side
            if changed:
                self._mark_stale()
            self.log(f"已选择 {WORKFLOWS[workflow]['label']}：{camera_a or '组合'}"
                     + (f" + {camera_b}" if camera_b else ""))
            return {"ok": True, "message": "标定配置已应用", "applied": self._applied()}

    def connect_cameras(self, camera_ids: list[str]) -> dict:
        ids = []
        for camera_id in camera_ids or []:
            cid = str(camera_id or "").strip()
            if cid and cid not in ids:
                ids.append(cid)
        known = {item["id"] for item in self.camera_hub.list_cameras()}
        results = {}
        with self._action_lock:
            for cid in ids:
                if cid not in known:
                    results[cid] = {"ok": False, "error": f"未知相机：{cid}"}
                    continue
                try:
                    ok = bool(self.camera_hub.connect(cid, owner="web"))
                except Exception as exc:
                    ok = False
                    error = str(exc)
                else:
                    error = ""
                if not ok:
                    error = error or self.camera_hub.channel_state(cid).get(
                        "last_error") or "相机连接失败"
                    self.log(f"相机 {cid} 连接失败：{error}", "error")
                results[cid] = {"ok": ok, "error": error}
        overall = bool(results) and all(item["ok"] for item in results.values())
        return {
            "ok": overall,
            "message": "相机已连接" if overall else "部分相机连接失败",
            "results": results,
        }

    def _applied(self) -> dict:
        return {
            "workflow": self.workflow,
            "camera_a": self.camera_a,
            "camera_b": self.camera_b,
            "site_a": self.site_a,
            "site_b": self.site_b,
            "side": self.side,
            "cameras": self._active_cameras(),
            "session_dir": str(self._session.path) if self._session else "",
        }

    def set_sites(self, site_count: int | None = None, camera_count: int | None = None,
                  sites: dict | None = None) -> dict:
        with self._action_lock:
            try:
                site_count = int(self.site_count if site_count is None else site_count)
                camera_count = int(self.camera_count if camera_count is None else camera_count)
            except (TypeError, ValueError) as exc:
                raise CalibrationError("相机与 Site 数量必须是数字") from exc
            if camera_count not in (1, 2, 4):
                raise CalibrationError("相机数量只能是 1、2 或 4")
            if site_count not in (1, 2, 4):
                raise CalibrationError("Site 数量只能是 1、2 或 4")
            if sites is not None and (not isinstance(sites, dict) or set(sites) - set(SITE_KEYS)):
                raise CalibrationError("Site 绑定字段无效")
            known = {item["id"] for item in self.camera_hub.list_cameras()}
            visible_ids = [item["id"] for item in self._ordered_cameras()[:camera_count]]
            enabled = SITE_KEYS[:site_count]
            updated = {site: self.sites.get(site, "") for site in SITE_KEYS}
            for site in enabled:
                if not sites or site not in sites:
                    continue
                camera_id = str(sites.get(site) or "")
                if camera_id:
                    if camera_id not in known:
                        raise CalibrationError(f"未知相机：{camera_id}")
                    if camera_id not in visible_ids:
                        raise CalibrationError("只能绑定当前显示范围内的相机")
                if camera_id == updated.get(site):
                    continue
                if camera_id:
                    holder = next((other for other in enabled
                                   if other != site and updated.get(other) == camera_id), None)
                    if holder is not None:
                        updated[site], updated[holder] = updated[holder], updated[site]
                    else:
                        updated[site] = camera_id
                else:
                    updated[site] = ""
            for site in SITE_KEYS:
                if site not in enabled or updated.get(site) not in visible_ids:
                    updated[site] = ""
            used = [updated[site] for site in enabled if updated[site]]
            if len(used) != len(set(used)):
                raise CalibrationError("同一台相机不能同时绑定多个 Site")
            new_site_a = self.site_a
            if new_site_a not in enabled or not updated.get(new_site_a):
                new_site_a = next((site for site in enabled if updated.get(site)), enabled[0])
            new_site_b = self.site_b
            if new_site_b not in enabled or not updated.get(new_site_b) or new_site_b == new_site_a:
                new_site_b = next((site for site in enabled
                                   if site != new_site_a and updated.get(site)), "")
            camera_a = updated.get(new_site_a) or ""
            camera_b = updated.get(new_site_b) or ""
            if self.workflow == STEREO:
                if not camera_a or not camera_b or camera_a == camera_b:
                    raise CalibrationError("双目标定需要两个 Site 各绑定一台不同相机；请先切换流程")
            elif self.workflow != DUAL_ARM and not camera_a:
                raise CalibrationError("请先为采集 Site 绑定相机")
            self.camera_count = camera_count
            self.site_count = site_count
            self.sites = updated
            self.site_a = new_site_a
            self.site_b = new_site_b
            self._apply_default_selection()
            self._mark_stale()
            self.log(f"相机显示 {camera_count} 台，Site {site_count} 个")
            return {
                "ok": True,
                "message": "相机与 Site 配置已更新",
                "camera_count": camera_count,
                "site_count": site_count,
                "sites": dict(self.sites),
                "applied": self._applied(),
            }

    def set_board_pitch(self, pitch_mm: float) -> dict:
        try:
            value = float(pitch_mm)
        except (TypeError, ValueError) as exc:
            raise CalibrationError("圆点间距必须是数字") from exc
        if not math.isfinite(value) or value <= 0 or value > 500:
            raise CalibrationError("圆点间距应在 0–500 mm 之间")
        with self._action_lock:
            self.board_pitch_mm = value
            self._mark_stale()
            return {"ok": True, "board_pitch_mm": value, "message": "标定板间距已更新"}

    def rotate_marker(self, camera_id: str) -> dict:
        if camera_id not in {item["id"] for item in self.camera_hub.list_cameras()}:
            raise CalibrationError("未知相机")
        with self._action_lock:
            self._marker_offsets[camera_id] = (self._marker_offsets.get(camera_id, 0) + 1) % 4
            self._mark_stale()
            return {"ok": True, "marker_offset": self._marker_offsets[camera_id],
                    "message": "已旋转 marker 90°；新采集样本使用新编号"}

    # ---------------------------------------------------------------- sessions
    def new_session(self) -> dict:
        with self._action_lock:
            if self.workflow == DUAL_ARM:
                raise CalibrationError("双臂组合流程不采集样本")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            suffix = "_".join(safe_component(cid) for cid in self._active_cameras())
            base = f"calibrate_{self.workflow}_{suffix}_{self.side}_{stamp}"
            path = self.sessions_root / base
            counter = 1
            while path.exists():
                path = self.sessions_root / f"{base}_{counter}"
                counter += 1
            self._session = Session(path, self.workflow, self._active_cameras(),
                                    self.side, self.board_pitch_mm)
            self._session.ensure_dirs()
            self._session.metadata["workflow_label"] = WORKFLOWS[self.workflow]["label"]
            self._session.write_metadata()
            self._last_solution = None
            self.log(f"新建样本集：{path.name}")
            return {"ok": True, "message": f"已新建样本集 {path.name}",
                    "session": self._session_summary()}

    def open_session(self, path: str) -> dict:
        with self._action_lock:
            directory = Path(path).resolve()
            root = self.sessions_root.resolve()
            if directory != root and root not in directory.parents:
                raise CalibrationError("样本集路径不在本地工作台目录内")
            if not directory.is_dir() or not (directory / "session_meta.json").is_file():
                raise CalibrationError("该目录不是有效样本集")
            meta = load_json(directory / "session_meta.json", {}) or {}
            workflow = meta.get("workflow")
            if workflow not in (EYE_IN_HAND, EYE_TO_HAND, STEREO):
                raise CalibrationError("样本集流程不受支持")
            cameras = [str(item) for item in (meta.get("cameras") or []) if item]
            if not cameras:
                raise CalibrationError("样本集缺少相机绑定")
            self._session = Session(directory, workflow, cameras,
                                    str(meta.get("side") or "left"),
                                    float(meta.get("board_pitch_mm") or BOARD_PITCH_MM), meta)
            self._session.ensure_dirs()
            self.workflow = workflow
            self.camera_a = cameras[0]
            self.camera_b = cameras[1] if len(cameras) > 1 else ""
            site_a = self._site_for_camera(self.camera_a)
            if site_a:
                self.site_a = site_a
            site_b = self._site_for_camera(self.camera_b)
            if site_b:
                self.site_b = site_b
            self.side = self._session.side
            self.board_pitch_mm = self._session.board_pitch_mm
            self._last_solution = None
            self.log(f"打开样本集：{directory.name}")
            return {"ok": True, "message": f"已打开 {directory.name}",
                    "session": self._session_summary(), "applied": self._applied()}

    def list_sessions(self) -> dict:
        entries = []
        current = self._session.path.resolve() if self._session else None
        for meta_path in self.sessions_root.glob("*/session_meta.json"):
            directory = meta_path.parent
            meta = load_json(meta_path, {}) or {}
            workflow = meta.get("workflow") or ""
            session = Session(directory, workflow,
                              [str(item) for item in (meta.get("cameras") or [])],
                              str(meta.get("side") or "left"),
                              float(meta.get("board_pitch_mm") or BOARD_PITCH_MM), meta)
            summary = session.summary(directory.resolve() == current)
            summary["workflow_label"] = WORKFLOWS.get(workflow, {}).get("label", workflow)
            entries.append(summary)
        entries.sort(key=lambda item: (item["records"] > 0, item["updated_utc"], item["name"]),
                     reverse=True)
        return {"root": str(self.sessions_root), "sessions": entries}

    # --------------------------------------------------------------- captures
    def _get_intrinsics(self, camera_id: str) -> dict | None:
        if camera_id in self._intrinsics:
            return copy.deepcopy(self._intrinsics[camera_id])
        try:
            detail = self.camera_hub.intrinsics_detail(camera_id)
            raw = detail.get("values")
            if raw is None:
                return None
            channel = self.camera_hub.channel_state(camera_id)
            shape = (channel["height"], channel["width"]) if channel["width"] and channel["height"] else None
            normalized = self._normalize_intrinsics(raw, shape, manual=False)
            normalized["source"] = detail.get("source") or "profile"
            return normalized
        except (CalibrationError, TypeError, ValueError):
            return None

    def set_intrinsics(self, camera_id: str, intrinsics: dict) -> dict:
        if camera_id not in {item["id"] for item in self.camera_hub.list_cameras()}:
            raise CalibrationError("未知相机")
        if not isinstance(intrinsics, dict):
            raise CalibrationError("内参必须是对象")
        channel = self.camera_hub.channel_state(camera_id)
        shape = (channel["height"], channel["width"]) if channel["width"] and channel["height"] else None
        try:
            normalized = self._normalize_intrinsics(intrinsics, shape, manual=True)
        except (TypeError, ValueError) as exc:
            raise CalibrationError(f"内参无效：{exc}") from exc
        with self._action_lock:
            normalized["source"] = "manual"
            self._intrinsics[camera_id] = normalized
            self._mark_stale()
        return {"ok": True, "message": "内参已保存，后续新采集样本将使用该内参",
                "source": "manual", "intrinsics": normalized}

    def auto_intrinsics(self, camera_id: str) -> dict:
        if camera_id not in {item["id"] for item in self.camera_hub.list_cameras()}:
            raise CalibrationError("未知相机")
        with self._action_lock:
            existing = self._intrinsics.get(camera_id)
            if existing is not None and existing.get("manual"):
                return {"ok": True, "source": "manual",
                        "message": "当前会话已手动保存内参，自动读取不会覆盖",
                        "intrinsics": copy.deepcopy(existing)}
            detail = self.camera_hub.intrinsics_detail(camera_id)
            values = detail.get("values")
            if values is None:
                raise CalibrationError(str(detail.get("message") or "没有可用的内参数据"))
            channel = self.camera_hub.channel_state(camera_id)
            shape = (channel["height"], channel["width"]) if channel["width"] and channel["height"] else None
            try:
                normalized = self._normalize_intrinsics(values, shape, manual=False)
            except (CalibrationError, TypeError, ValueError) as exc:
                raise CalibrationError(f"读取到的内参不可用：{exc}") from exc
            normalized["source"] = detail.get("source") or "profile"
            self._intrinsics[camera_id] = normalized
            self._mark_stale()
            self.log(f"相机 {camera_id} 内参自动读取：{normalized['source']}")
            return {
                "ok": True,
                "source": normalized["source"],
                "message": detail.get("message") or "内参已自动读取",
                "intrinsics": copy.deepcopy(normalized),
            }

    def open_data_folder(self) -> dict:
        target = self.project_root / "calibration_data"
        target.mkdir(parents=True, exist_ok=True)
        try:
            open_in_file_manager(target)
        except OSError as exc:
            raise CalibrationError(f"无法打开标定数据目录：{exc}") from exc
        self.log(f"打开标定数据目录：{target}")
        return {
            "ok": True,
            "path": str(target),
            "results_path": str(self.results_root),
            "message": (f"已打开 {target.relative_to(self.project_root).as_posix()}；"
                        f"结果 YAML 在 {self.results_root.relative_to(self.project_root).as_posix()}"),
        }

    def _require_session(self) -> Session:
        if self._session is None:
            self.new_session()
        assert self._session is not None
        if self._session.workflow != self.workflow:
            raise CalibrationError("当前样本集与所选流程不一致，请新建样本集")
        if self._session.cameras != self._active_cameras() or self._session.side != self.side:
            raise CalibrationError("当前样本集与相机或机械臂侧别不一致，请新建样本集")
        return self._session

    def _capture_frame(self, camera_id: str) -> dict:
        frame = self.camera_hub.capture(camera_id)
        if frame is None or frame.get("image") is None:
            raise CalibrationError(f"相机 {camera_id} 暂无可用画面，请先显式连接")
        image = np.asarray(frame["image"])
        if image.ndim != 3 or image.size == 0:
            raise CalibrationError("相机画面为空")
        return frame

    def _detect(self, camera_id: str, image: np.ndarray) -> tuple[np.ndarray, str]:
        found, centers = detect_centers(image)
        if not found or centers is None:
            self._board_status[camera_id] = "未检测到 7×7 圆点板"
            raise CalibrationError(f"相机 {camera_id} 未检测到完整 7×7 圆点板")
        self._board_status[camera_id] = "已检测"
        return centers, "ok"

    def _save_image(self, session: Session, index: int, camera_id: str,
                    image: np.ndarray) -> tuple[str, str]:
        suffix = ".png"
        name = f"{index:04d}_{safe_component(camera_id)}{suffix}"
        path = session.images_dir / name
        if not cv2.imwrite(str(path), image):
            raise CalibrationError(f"图像写入失败：{name}")
        return name, sha256_file(path)

    def capture(self) -> dict:
        with self._action_lock:
            session = self._require_session()
            index = session.next_index()
            if self.workflow in (EYE_IN_HAND, EYE_TO_HAND):
                camera_id = self.camera_a
                frame = self._capture_frame(camera_id)
                image = frame["image"]
                centers, _ = self._detect(camera_id, image)
                intrinsics = self._get_intrinsics(camera_id)
                pose = self._robot_pose(self.side)
                image_name, image_hash = self._save_image(session, index, camera_id, image)
                image_timestamp_ns = frame.get("timestamp_ns")
                pose_timestamp_ns = None if pose is None else pose.get("timestamp_ns")
                image_pose_skew_ms = (abs(int(image_timestamp_ns) - int(pose_timestamp_ns)) / 1_000_000.0
                                      if image_timestamp_ns is not None and pose_timestamp_ns is not None else None)
                record = {
                    "index": index,
                    "kind": "single",
                    "workflow": self.workflow,
                    "camera_id": camera_id,
                    "side": self.side,
                    "image": image_name,
                    "image_sha256": image_hash,
                    "image_points_px": centers.tolist(),
                    "image_width": int(image.shape[1]),
                    "image_height": int(image.shape[0]),
                    "camera_matrix": None if intrinsics is None else intrinsics.get("camera_matrix"),
                    "distortion": None if intrinsics is None else intrinsics.get("distortion", []),
                    "intrinsics_width": None if intrinsics is None else intrinsics.get("width"),
                    "intrinsics_height": None if intrinsics is None else intrinsics.get("height"),
                    "intrinsics_source": ("missing" if intrinsics is None else
                                          "camera_hub" if not intrinsics.get("manual") else "manual"),
                    "board_pitch_mm": self.board_pitch_mm,
                    "captured_utc": utc_now(),
                    "image_timestamp_ns": image_timestamp_ns,
                    "image_clock_domain": "host_wallclock_hub_receive",
                    "pose_clock_domain": "unknown" if pose is None else "host_wallclock_read_after_capture",
                    "image_pose_skew_ms": image_pose_skew_ms,
                    "timestamp_source": frame.get("source", "hub_receive"),
                    "pose": pose,
                    "pose_source": "readonly_controller" if pose else "missing",
                    "timing_verified": False,
                    "tf_check": "not_available",
                    "enabled": True,
                }
                append_jsonl(session.records_path, record)
                session.write_metadata()
                self._mark_stale()
                self.log(f"采集样本 {index}：{camera_id}" + ("（缺少机械臂位姿）" if pose is None else ""),
                         "warn" if pose is None else "info")
                return {"ok": True, "index": index, "samples": len(session.records()),
                        "message": f"已采集样本 {index}" + ("，但缺少机器人位姿" if pose is None else "")}

            if self.workflow == STEREO:
                camera_ids = self._active_cameras()
                frames = {cid: self._capture_frame(cid) for cid in camera_ids}
                centers = {cid: self._detect(cid, frames[cid]["image"])[0] for cid in camera_ids}
                intrinsics = {cid: self._get_intrinsics(cid) for cid in camera_ids}
                images, hashes = {}, {}
                image_sizes, intrinsics_sizes, image_pose_skews = {}, {}, {}
                for cid in camera_ids:
                    images[cid], hashes[cid] = self._save_image(session, index, cid, frames[cid]["image"])
                    image_sizes[cid] = [int(frames[cid]["image"].shape[1]), int(frames[cid]["image"].shape[0])]
                    intrinsics_sizes[cid] = ([intrinsics[cid].get("width"), int(intrinsics[cid].get("height"))]
                                             if intrinsics[cid] and intrinsics[cid].get("width") is not None
                                             and intrinsics[cid].get("height") is not None else None)
                tcp_poses = {side: self._robot_pose(side) for side in ("left", "right")}
                for cid in camera_ids:
                    image_stamp = frames[cid].get("timestamp_ns")
                    pose_stamps = [pose.get("timestamp_ns") for pose in tcp_poses.values()
                                   if pose and pose.get("timestamp_ns") is not None]
                    image_pose_skews[cid] = (min(abs(int(image_stamp) - int(stamp)) for stamp in pose_stamps) / 1_000_000.0
                                             if image_stamp is not None and pose_stamps else None)
                record = {
                    "index": index,
                    "kind": "stereo",
                    "workflow": STEREO,
                    "images": images,
                    "image_sha256": hashes,
                    "image_points_px": {cid: centers[cid].tolist() for cid in camera_ids},
                    "image_size": image_sizes,
                    "camera_matrix": {cid: None if intrinsics[cid] is None else intrinsics[cid].get("camera_matrix")
                                      for cid in camera_ids},
                    "distortion": {cid: None if intrinsics[cid] is None else intrinsics[cid].get("distortion", [])
                                   for cid in camera_ids},
                    "intrinsics_size": intrinsics_sizes,
                    "board_pitch_mm": self.board_pitch_mm,
                    "captured_utc": utc_now(),
                    "image_timestamp_ns": {cid: frames[cid].get("timestamp_ns") for cid in camera_ids},
                    "image_clock_domain": "host_wallclock_hub_receive_sequential",
                    "pose_clock_domain": "host_wallclock_read_after_capture" if any(tcp_poses.values()) else "unknown",
                    "image_pose_skew_ms": image_pose_skews,
                    "timestamp_source": "sequential_hub_receive",
                    "tcp_poses": tcp_poses,
                    "camera_sites": self._camera_sites(camera_ids),
                    "timing_verified": False,
                    "tf_check": "not_available",
                    "enabled": True,
                }
                append_jsonl(session.records_path, record)
                session.write_metadata()
                self._mark_stale()
                self.log(f"采集双目样本 {index}：{' + '.join(camera_ids)}")
                return {"ok": True, "index": index, "samples": len(session.records()),
                        "message": f"已采集双目样本 {index}（顺序曝光，同步未验证）"}
            raise CalibrationError("当前流程不采集样本")

    # ----------------------------------------------------------- offline import
    def _parse_intrinsics_payload(self, payload: Any) -> dict[str, dict]:
        if payload is None:
            return {}
        if isinstance(payload, bytes):
            try:
                payload = json.loads(payload.decode("utf-8-sig"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise CalibrationError(f"内参 JSON 无法解析：{exc}") from exc
        if not isinstance(payload, dict):
            raise CalibrationError("内参 JSON 必须是对象")
        if isinstance(payload.get("cameras"), dict):
            return {str(key): value for key, value in payload["cameras"].items() if isinstance(value, dict)}
        camera_id = payload.get("camera_id")
        active = set(self._active_cameras())
        if camera_id in active:
            return {str(camera_id): payload}
        if camera_id is None and len(active) == 1:
            return {next(iter(active)): payload}
        return {}

    @staticmethod
    def _normalize_intrinsics(value: dict, image_shape: tuple[int, int] | None = None,
                              manual: bool = True) -> dict:
        if "camera_matrix" in value or "K" in value:
            K = np.asarray(value.get("camera_matrix", value.get("K")), dtype=np.float64)
            distortion = np.asarray(value.get("distortion", value.get("D", [])), dtype=np.float64).reshape(-1)
        else:
            try:
                K = np.asarray([[float(value["fx"]), 0.0, float(value["cx"])],
                                [0.0, float(value["fy"]), float(value["cy"])],
                                [0.0, 0.0, 1.0]], dtype=np.float64)
            except (KeyError, TypeError, ValueError) as exc:
                raise CalibrationError("内参缺少 fx/fy/cx/cy 或 camera_matrix") from exc
            distortion = np.asarray(value.get("distortion", value.get("D", [])), dtype=np.float64).reshape(-1)
        shape = image_shape
        if value.get("width") and value.get("height"):
            try:
                declared_shape = (int(value["height"]), int(value["width"]))
            except (TypeError, ValueError, OverflowError) as exc:
                raise CalibrationError("内参分辨率必须是正整数") from exc
            if declared_shape[0] <= 0 or declared_shape[1] <= 0:
                raise CalibrationError("内参分辨率必须大于零")
            if shape is not None and tuple(int(v) for v in shape) != declared_shape:
                raise CalibrationError("内参分辨率与图像尺寸不匹配")
            shape = declared_shape
        K, distortion = validate_intrinsics(K, distortion, shape)
        return {
            "camera_matrix": K.tolist(),
            "distortion": distortion.tolist(),
            "manual": manual,
            "width": None if shape is None else int(shape[1]),
            "height": None if shape is None else int(shape[0]),
        }

    @staticmethod
    def _pose_from_json_item(item: dict, euler_seq: str) -> dict:
        if not isinstance(item, dict):
            raise CalibrationError("位姿 JSON 行必须是对象")
        pose = item.get("pose") if isinstance(item.get("pose"), dict) else item
        if pose.get("matrix") is not None:
            return {**_pose_dict(_matrix_from_pose(pose)),
                    "euler_convention": "matrix", "source": "offline_import",
                    "timestamp_ns": None, "timing_verified": False}
        if pose.get("xyz_m") is not None and pose.get("quat_xyzw") is not None:
            return {**_pose_dict(_matrix_from_pose({"xyz_m": pose["xyz_m"], "quat_xyzw": pose["quat_xyzw"]})),
                    "euler_convention": "quat_xyzw", "source": "offline_import",
                    "timestamp_ns": None, "timing_verified": False}
        if pose.get("xyz") is not None and pose.get("quat_xyzw") is not None:
            return {**_pose_dict(_matrix_from_pose({"xyz_m": pose["xyz"], "quat_xyzw": pose["quat_xyzw"]})),
                    "euler_convention": "quat_xyzw", "source": "offline_import",
                    "timestamp_ns": None, "timing_verified": False}
        try:
            xyz_mm = np.asarray([pose["x"], pose["y"], pose["z"]], dtype=np.float64)
            angles = np.asarray([pose["rx"], pose["ry"], pose["rz"]], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationError("位姿需要 matrix、xyz+quat_xyzw 或 x/y/z/rx/ry/rz") from exc
        if not np.isfinite(xyz_mm).all() or not np.isfinite(angles).all():
            raise CalibrationError("位姿包含非有限值")
        quat = Rotation.from_euler(euler_seq, angles, degrees=True).as_quat()
        matrix = matrix_from_xyz_quat(xyz_mm * 0.001, quat)
        return {**_pose_dict(matrix), "euler_convention": euler_seq,
                "native_xyz_mm": xyz_mm.tolist(), "native_rx_ry_rz_deg": angles.tolist(),
                "source": "offline_import", "timestamp_ns": None, "timing_verified": False}

    def _parse_poses(self, content: bytes, euler_seq: str, image_names: list[str]) -> dict[str, dict]:
        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise CalibrationError("位姿文件必须是 UTF-8 文本") from exc
        if not text:
            return {}
        poses: dict[str, dict] = {}
        if text.lstrip().startswith(("{", "[")):
            try:
                payload = json.loads(text)
            except ValueError as exc:
                raise CalibrationError(f"位姿 JSON 无法解析：{exc}") from exc
            rows = payload.get("poses") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise CalibrationError("位姿 JSON 必须是列表或包含 poses 列表")
            for row in rows:
                if not isinstance(row, dict):
                    raise CalibrationError("位姿 JSON 行必须是对象")
                key = str(row.get("image") or row.get("name") or row.get("key") or "").strip()
                if not key:
                    raise CalibrationError("位姿 JSON 每行需要 image/name/key")
                poses[Path(key).stem.lower()] = self._pose_from_json_item(row, euler_seq)
            return poses

        stems = {Path(name).stem.lower() for name in image_names}
        for line_number, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = [part for part in re.split(r"[\s,]+", line) if part]
            key = None
            numbers = parts
            if parts and not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", parts[0]):
                key = Path(parts[0]).stem.lower()
                numbers = parts[1:]
            elif len(parts) == 7:
                key = str(int(float(parts[0])) - 1)
                numbers = parts[1:]
            if len(numbers) != 6:
                raise CalibrationError(f"位姿文件第 {line_number} 行需要 图片名 + 6 个数，或序号 + 6 个数")
            try:
                values = [float(value) for value in numbers]
            except ValueError as exc:
                raise CalibrationError(f"位姿文件第 {line_number} 行包含非数值") from exc
            if key is None:
                if len(poses) >= len(image_names):
                    raise CalibrationError("位姿行数多于图片数")
                key = Path(image_names[len(poses)]).stem.lower()
            elif key.isdigit():
                index = int(key)
                if index < 0 or index >= len(image_names):
                    raise CalibrationError(f"位姿文件第 {line_number} 行序号 {index + 1} 超出图片范围")
                key = Path(image_names[index]).stem.lower()
            if key not in stems:
                raise CalibrationError(f"位姿文件第 {line_number} 行名称找不到对应图片")
            xyz_mm = np.asarray(values[:3], dtype=np.float64)
            angles = np.asarray(values[3:], dtype=np.float64)
            if not np.isfinite(xyz_mm).all() or not np.isfinite(angles).all():
                raise CalibrationError(f"位姿文件第 {line_number} 行包含非有限值")
            quat = Rotation.from_euler(euler_seq, angles, degrees=True).as_quat()
            matrix = matrix_from_xyz_quat(xyz_mm * 0.001, quat)
            poses[key] = {**_pose_dict(matrix), "euler_convention": euler_seq,
                          "native_xyz_mm": xyz_mm.tolist(), "native_rx_ry_rz_deg": angles.tolist(),
                          "source": "offline_import", "timestamp_ns": None, "timing_verified": False}
        return poses

    def import_offline(self, images: list[tuple[str, bytes]], pose_content: bytes | None,
                       intrinsics_payload: Any = None, euler_seq: str = "ZYZ",
                       selection: dict | None = None, pitch_mm: float | None = None) -> dict:
        with self._action_lock:
            if selection is not None:
                if not isinstance(selection, dict):
                    raise CalibrationError("离线导入配置无效")
                self.select(str(selection.get("workflow") or self.workflow),
                            str(selection.get("camera_a") or ""),
                            str(selection.get("camera_b") or ""),
                            str(selection.get("side") or ""))
            if pitch_mm is not None:
                self.set_board_pitch(pitch_mm)
            if self.workflow == DUAL_ARM:
                raise CalibrationError("双臂组合流程不导入图片")
            if not images:
                raise CalibrationError("请至少选择一张图片")
            if self.workflow in (EYE_IN_HAND, EYE_TO_HAND) and not pose_content:
                raise CalibrationError("单手眼离线导入需要位姿文件")
            decoded: dict[str, np.ndarray] = {}
            for name, data in images:
                suffix = Path(name).suffix.lower()
                if suffix not in _IMAGE_EXTENSIONS:
                    raise CalibrationError(f"不支持的图片格式：{name}")
                array = np.frombuffer(data, dtype=np.uint8)
                image = cv2.imdecode(array, cv2.IMREAD_COLOR)
                if image is None:
                    raise CalibrationError(f"图片无法解码：{name}")
                decoded[name] = image
            session = self._require_session()
            intrinsics_map = self._parse_intrinsics_payload(intrinsics_payload)
            if self.workflow in (EYE_IN_HAND, EYE_TO_HAND):
                ordered = sorted(decoded, key=_natural_key)
                poses = self._parse_poses(pose_content or b"", euler_seq, ordered)
                imported = 0
                for name in ordered:
                    image = decoded[name]
                    centers, _ = self._detect(self.camera_a, image)
                    raw_intrinsics = intrinsics_map.get(self.camera_a)
                    try:
                        intrinsics = (self._normalize_intrinsics(raw_intrinsics, image.shape[:2])
                                      if raw_intrinsics else self._get_intrinsics(self.camera_a))
                    except (TypeError, ValueError) as exc:
                        raise CalibrationError(f"图片 {name} 的内参无效：{exc}") from exc
                    index = session.next_index()
                    image_name, image_hash = self._save_image(session, index, self.camera_a, image)
                    record = {
                        "index": index,
                        "kind": "single",
                        "workflow": self.workflow,
                        "camera_id": self.camera_a,
                        "side": self.side,
                        "image": image_name,
                        "image_sha256": image_hash,
                        "image_points_px": centers.tolist(),
                        "image_width": int(image.shape[1]),
                        "image_height": int(image.shape[0]),
                        "camera_matrix": None if intrinsics is None else intrinsics.get("camera_matrix"),
                        "distortion": None if intrinsics is None else intrinsics.get("distortion", []),
                        "intrinsics_width": None if intrinsics is None else intrinsics.get("width"),
                        "intrinsics_height": None if intrinsics is None else intrinsics.get("height"),
                        "intrinsics_source": "missing" if intrinsics is None else
                                             "offline_import" if raw_intrinsics else "camera_hub",
                        "board_pitch_mm": self.board_pitch_mm,
                        "captured_utc": utc_now(),
                        "image_timestamp_ns": None,
                        "image_clock_domain": "unknown",
                        "pose_clock_domain": "unknown",
                        "image_pose_skew_ms": None,
                        "timestamp_source": "unknown",
                        "pose": poses.get(Path(name).stem.lower()),
                        "pose_source": "offline_import" if Path(name).stem.lower() in poses else "missing",
                        "timing_verified": False,
                        "tf_check": "not_available",
                        "source_filename": name,
                        "enabled": True,
                    }
                    append_jsonl(session.records_path, record)
                    imported += 1
                session.write_metadata()
                self._mark_stale()
                missing = imported - len(poses)
                self.log(f"离线导入 {imported} 张图片" + (f"，{missing} 张缺少位姿" if missing else ""),
                         "warn" if missing else "info")
                return {"ok": True, "message": f"已导入 {imported} 张图片",
                        "samples": len(session.records()), "missing_poses": missing}

            grouped: dict[str, dict[str, tuple[str, np.ndarray]]] = {}
            for name, image in decoded.items():
                stem = Path(name).stem
                match = re.search(r"(\d+)$", stem)
                if not match:
                    raise CalibrationError("双目图片名必须以相同数字结尾，例如 cam_a_001.png / cam_b_001.png")
                pair_key = match.group(1)
                lower = stem.lower()
                if self.camera_a.lower() in lower:
                    cid = self.camera_a
                elif self.camera_b.lower() in lower:
                    cid = self.camera_b
                elif lower.startswith("a_"):
                    cid = self.camera_a
                elif lower.startswith("b_"):
                    cid = self.camera_b
                else:
                    raise CalibrationError("双目图片名需包含 camera_a/camera_b 或使用 a_/b_ 前缀")
                grouped.setdefault(pair_key, {})[cid] = (name, image)
            if not grouped:
                raise CalibrationError("没有可配对的双目图片")
            imported = 0
            for pair_key in sorted(grouped, key=lambda value: int(value)):
                pair = grouped[pair_key]
                if set(pair) != {self.camera_a, self.camera_b}:
                    raise CalibrationError(f"双目编号 {pair_key} 缺少一台相机图片")
                index = session.next_index()
                record = {
                    "index": index, "kind": "stereo", "workflow": STEREO,
                    "images": {}, "image_sha256": {}, "image_points_px": {},
                    "image_size": {}, "intrinsics_size": {},
                    "camera_matrix": {}, "distortion": {}, "source_filenames": {},
                    "board_pitch_mm": self.board_pitch_mm, "captured_utc": utc_now(),
                    "image_timestamp_ns": {}, "image_clock_domain": "unknown",
                    "pose_clock_domain": "unknown", "image_pose_skew_ms": {},
                    "timestamp_source": "unknown",
                    "tcp_poses": {},
                    "camera_sites": self._camera_sites([self.camera_a, self.camera_b]),
                    "timing_verified": False, "tf_check": "not_available",
                    "enabled": True,
                }
                for cid in (self.camera_a, self.camera_b):
                    name, image = pair[cid]
                    centers, _ = self._detect(cid, image)
                    raw_intrinsics = intrinsics_map.get(cid)
                    try:
                        intrinsics = (self._normalize_intrinsics(raw_intrinsics, image.shape[:2])
                                      if raw_intrinsics else self._get_intrinsics(cid))
                    except (TypeError, ValueError) as exc:
                        raise CalibrationError(f"图片 {name} 的内参无效：{exc}") from exc
                    image_name, image_hash = self._save_image(session, index, cid, image)
                    record["images"][cid] = image_name
                    record["image_sha256"][cid] = image_hash
                    record["image_points_px"][cid] = centers.tolist()
                    record["image_size"][cid] = [int(image.shape[1]), int(image.shape[0])]
                    record["intrinsics_size"][cid] = (
                        [int(intrinsics.get("width")), int(intrinsics.get("height"))]
                        if intrinsics and intrinsics.get("width") is not None
                        and intrinsics.get("height") is not None else None)
                    record["camera_matrix"][cid] = None if intrinsics is None else intrinsics.get("camera_matrix")
                    record["distortion"][cid] = None if intrinsics is None else intrinsics.get("distortion", [])
                    record["image_timestamp_ns"][cid] = None
                    record["image_pose_skew_ms"][cid] = None
                    record["source_filenames"][cid] = name
                append_jsonl(session.records_path, record)
                imported += 1
            session.write_metadata()
            self._mark_stale()
            self.log(f"离线导入 {imported} 对双目图片")
            return {"ok": True, "message": f"已导入 {imported} 对双目图片",
                    "samples": len(session.records())}

    # ------------------------------------------------------------------ solve
    def _record_intrinsics(self, record: dict, camera_id: str) -> tuple[np.ndarray, np.ndarray]:
        value = record.get("camera_matrix")
        if isinstance(value, dict):
            value = value.get(camera_id)
        distortion = record.get("distortion", [])
        if isinstance(distortion, dict):
            distortion = distortion.get(camera_id, [])
        if value is None:
            raise CalibrationError(f"样本 {record.get('index')} 的相机 {camera_id} 缺少内参")
        image_size = [record.get("image_width"), record.get("image_height")]
        intrinsics_size = [record.get("intrinsics_width"), record.get("intrinsics_height")]
        if isinstance(record.get("image_size"), dict):
            image_size = record["image_size"].get(camera_id)
        if isinstance(record.get("intrinsics_size"), dict):
            intrinsics_size = record["intrinsics_size"].get(camera_id)
        image_shape = None
        if image_size and all(item is not None for item in image_size):
            try:
                image_shape = (int(image_size[1]), int(image_size[0]))
            except (TypeError, ValueError, OverflowError) as exc:
                raise CalibrationError(f"样本 {record.get('index')} 的图像尺寸无效") from exc
        if (image_shape is not None and intrinsics_size
                and all(item is not None for item in intrinsics_size)
                and tuple(int(item) for item in reversed(intrinsics_size)) != image_shape):
            raise CalibrationError(f"样本 {record.get('index')} 的内参分辨率与图像尺寸不匹配")
        return validate_intrinsics(value, distortion, image_shape)

    def _record_centers(self, record: dict, camera_id: str) -> np.ndarray:
        value = record.get("image_points_px")
        if isinstance(value, dict):
            value = value.get(camera_id)
        centers = np.asarray(value, dtype=np.float64)
        if centers.shape != (49, 2):
            raise CalibrationError(f"样本 {record.get('index')} 的圆点数据不完整")
        return centers

    @staticmethod
    def _pose_diversity(transforms: list[np.ndarray]) -> tuple[float, float]:
        max_translation = 0.0
        max_rotation = 0.0
        for i in range(len(transforms)):
            for j in range(i + 1, len(transforms)):
                delta = np.linalg.inv(transforms[i]) @ transforms[j]
                max_translation = max(max_translation, float(np.linalg.norm(delta[:3, 3]) * 1000.0))
                max_rotation = max(max_rotation, float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())))
        return max_translation, max_rotation

    def _solve_handeye(self) -> Solution:
        if self._session is None:
            raise CalibrationError("请先新建或打开样本集")
        records = [record for record in self._session.records()
                   if record.get("kind") == "single" and record.get("camera_id") == self.camera_a
                   and record.get("side") == self.side and record.get("enabled", True)]
        samples, candidate_sets, sample_records, candidate_errors = [], [], [], []
        rejected = []
        for record in records:
            pose = record.get("pose")
            if not pose:
                rejected.append(record.get("index"))
                continue
            try:
                K, distortion = self._record_intrinsics(record, self.camera_a)
                centers = self._record_centers(record, self.camera_a)
                candidates = pnp_candidates(centers, K, distortion, float(record.get("board_pitch_mm") or self.board_pitch_mm))
                if not candidates:
                    raise CalibrationError("没有有效 PnP 候选")
            except (CalibrationError, ValueError, cv2.error) as exc:
                rejected.append(record.get("index"))
                self.log(f"样本 {record.get('index')} 跳过：{exc}", "warn")
                continue
            samples.append((_matrix_from_pose(pose), candidates[0]["T_cam_board"]))
            candidate_sets.append([item["T_cam_board"] for item in candidates])
            candidate_errors.append([item["reprojection_error_px"] for item in candidates])
            sample_records.append(record.get("index"))
        if len(samples) < MIN_SOLVE_SAMPLES:
            raise CalibrationError(f"有效样本不足：{len(samples)} 组，至少需要 {MIN_SOLVE_SAMPLES} 组")
        validation = validate_handeye_holdout(samples, self.workflow, candidate_poses=candidate_sets)
        solved = solve_handeye(samples, self.workflow, candidate_poses=candidate_sets)
        inconsistent = set(solved.get("rejected_sample_positions", []))
        for position in sorted(inconsistent):
            rejected.append(sample_records[position])
        kept = [index for index in range(len(samples)) if index not in inconsistent]
        if len(kept) < MIN_SOLVE_SAMPLES:
            raise CalibrationError("剔除几何不一致样本后不足 3 组")
        chosen_errors = [candidate_errors[index][candidate_index]
                         for index, candidate_index in enumerate(solved.get("orientation_candidate_indices", []))
                         if index not in inconsistent]
        robot_transforms = [samples[index][0] for index in kept]
        move_mm, move_deg = self._pose_diversity(robot_transforms)
        if move_deg < 1.0 and move_mm < 20.0:
            raise CalibrationError(f"机械臂位姿几乎相同（{move_mm:.1f} mm / {move_deg:.2f}°），无法稳定求解")
        kept_ids = {sample_records[item] for item in kept}
        kept_records = [record for record in records if record.get("index") in kept_ids]
        parent_frame = "tcp" if self.workflow == EYE_IN_HAND else "base"
        result = {
            **solved,
            "type": self.workflow,
            "mode": self.workflow,
            "kind": "handeye",
            "camera_id": self.camera_a,
            "side": self.side,
            "parent_frame": parent_frame,
            "child_frame": f"camera_{safe_component(self.camera_a)}_optical",
            "input_samples": len(records),
            "valid_samples": len(kept),
            "rejected_samples": rejected,
            "robust_rejected_samples": [sample_records[position] for position in sorted(inconsistent)],
            "mean_reprojection_error_px": float(np.mean(chosen_errors)),
            "max_reprojection_error_px": float(max(chosen_errors)),
            "independent_validation": validation,
            "rotation_axis_coverage": rotation_axis_coverage(robot_transforms),
            "pose_change_translation_mm": move_mm,
            "pose_change_rotation_deg": move_deg,
            "pose_source": "offline_or_readonly_controller",
            "tf_timestamp_unverified_samples": [record.get("index") for record in kept_records],
            "timing_verified": False,
            "tf_check": "not_available",
            "reference_arm_poses": {self.side: {
                "parent_frame": parent_frame if self.workflow == EYE_TO_HAND else "base",
                "child_frame": "tcp",
                "translation_xyz_m": kept_records[0]["pose"]["xyz_m"],
                "rotation_xyzw": kept_records[0]["pose"]["quat_xyzw"],
            }} if kept_records and kept_records[0].get("pose") else {},
            "source_session": str(self._session.path),
            "written_utc": utc_now(),
        }
        profile = next((item.get("calib_profile") for item in self.camera_hub.list_cameras()
                        if item["id"] == self.camera_a), "default")
        filename = f"handeye_{safe_component(self.camera_a)}_{self.workflow}_{self.side}.yaml"
        target = self.results_root / filename
        npy_path = Path(resolve_output_file(profile or "default"))
        return Solution("handeye", result, target, "", self._dataset_hash(), profile, npy_path)

    def _solve_stereo(self) -> Solution:
        if self._session is None:
            raise CalibrationError("请先新建或打开样本集")
        records = [record for record in self._session.records()
                   if record.get("kind") == "stereo" and record.get("enabled", True)]
        pair_candidates, kept, kept_candidates = [], [], []
        errors = {self.camera_a: [], self.camera_b: []}
        rejected = []
        for record in records:
            try:
                per_camera = {}
                for cid in (self.camera_a, self.camera_b):
                    K, distortion = self._record_intrinsics(record, cid)
                    centers = self._record_centers(record, cid)
                    per_camera[cid] = pnp_candidates(
                        centers, K, distortion,
                        float(record.get("board_pitch_mm") or self.board_pitch_mm))
                    if not per_camera[cid]:
                        raise CalibrationError("没有有效 PnP 候选")
                rows = []
                for index_a, candidate_a in enumerate(per_camera[self.camera_a]):
                    for index_b, candidate_b in enumerate(per_camera[self.camera_b]):
                        rows.append((f"{index_a}:{index_b}", candidate_a["T_cam_board"],
                                     candidate_b["T_cam_board"]))
                pair_candidates.append(rows)
                kept.append(record)
                kept_candidates.append(per_camera)
            except (CalibrationError, ValueError, cv2.error) as exc:
                rejected.append(record.get("index"))
                self.log(f"双目样本 {record.get('index')} 跳过：{exc}", "warn")
        if not pair_candidates:
            raise CalibrationError("没有有效双目样本")
        solved = solve_stereo_with_orientation_candidates(pair_candidates)
        for per_camera, label in zip(kept_candidates, solved["orientation_candidate_indices"]):
            try:
                index_a, index_b = (int(value) for value in str(label).split(":", 1))
                errors[self.camera_a].append(
                    per_camera[self.camera_a][index_a]["reprojection_error_px"])
                errors[self.camera_b].append(
                    per_camera[self.camera_b][index_b]["reprojection_error_px"])
            except (TypeError, ValueError, IndexError) as exc:
                raise CalibrationError("双目方向候选索引无效") from exc
        camera_a, camera_b = sorted((self.camera_a, self.camera_b))
        matrix = solved["T_parent_child"]
        if (camera_a, camera_b) != (self.camera_a, self.camera_b):
            matrix = np.linalg.inv(matrix)
        xyz, quat = xyz_quat_from_matrix(matrix)
        pair_residuals = solved["pair_residuals"]
        reference_arm_poses = None
        camera_sites = None
        for record in kept:
            poses = record.get("tcp_poses") or {}
            if any(poses.values()):
                reference_arm_poses = {}
                for side, pose in poses.items():
                    if pose:
                        reference_arm_poses[side] = {
                            "parent_frame": "base", "child_frame": "tcp",
                            "translation_xyz_m": pose["xyz_m"],
                            "rotation_xyzw": pose["quat_xyzw"],
                        }
                camera_sites = record.get("camera_sites") or None
                break
        result = {
            **solved,
            "type": STEREO,
            "kind": "stereo",
            "camera_a": camera_a,
            "camera_b": camera_b,
            "parent_frame": f"camera_{safe_component(camera_a)}_optical",
            "child_frame": f"camera_{safe_component(camera_b)}_optical",
            "translation_xyz_m": xyz,
            "rotation_xyzw": quat,
            "input_pairs": len(records),
            "valid_pairs": len(kept),
            "rejected_samples": rejected,
            "mean_reprojection_error_px": {
                self.camera_a: float(np.mean(errors[self.camera_a])),
                self.camera_b: float(np.mean(errors[self.camera_b])),
            },
            "max_reprojection_error_px": {
                self.camera_a: float(max(errors[self.camera_a])),
                self.camera_b: float(max(errors[self.camera_b])),
            },
            "camera_sites": camera_sites,
            "translation_residual_median_mm": float(np.median([item["translation_mm"] for item in pair_residuals])),
            "translation_residual_p95_mm": float(np.percentile([item["translation_mm"] for item in pair_residuals], 95)),
            "translation_residual_max_mm": float(max(item["translation_mm"] for item in pair_residuals)),
            "rotation_residual_p95_deg": float(np.percentile([item["rotation_deg"] for item in pair_residuals], 95)),
            "rotation_residual_max_deg": float(max(item["rotation_deg"] for item in pair_residuals)),
            "reference_arm_poses": reference_arm_poses,
            "timing_verified": False,
            "tf_check": "not_available",
            "source_session": str(self._session.path),
            "written_utc": utc_now(),
        }
        filename = f"stereo_{safe_component(camera_a)}_{safe_component(camera_b)}.yaml"
        return Solution("stereo", result, self.results_root / filename, "", self._dataset_hash())

    def solve(self) -> dict:
        with self._action_lock:
            if self.workflow == DUAL_ARM:
                raise CalibrationError("双臂组合请使用组合按钮")
            solution = self._solve_handeye() if self.workflow in (EYE_IN_HAND, EYE_TO_HAND) else self._solve_stereo()
            hard, warnings, _ = self._write_review(solution)
            solution.warning = "；".join(warnings)
            self._last_solution = solution
            result_name = "handeye" if self.workflow in (EYE_IN_HAND, EYE_TO_HAND) else "stereo"
            atomic_write_json(self._session.results_dir / f"{result_name}_result.json", solution.result)
            self.log(f"求解完成（未写入）：{solution.result.get('valid_samples', solution.result.get('valid_pairs', 0))} 组")
            return {"ok": True, "message": "求解完成，尚未写入配置", "result": solution.result,
                    "config_path": str(solution.target_path), "written": False,
                    "warning": solution.warning, "block_reason": hard}

    # ------------------------------------------------------------- composition
    def _list_results(self) -> list[dict]:
        entries = []
        for path in self.results_root.glob("*.yaml"):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            if not isinstance(data, dict):
                continue
            entries.append({
                "path": str(path), "name": path.name, "type": data.get("type", ""),
                "workflow": data.get("type", ""),
                "workflow_label": WORKFLOWS.get(data.get("type"), {}).get("label", data.get("type", "")),
                "side": data.get("side", ""), "camera_id": data.get("camera_id", ""),
                "camera_a": data.get("camera_a", ""), "camera_b": data.get("camera_b", ""),
                "updated_utc": data.get("written_utc", ""),
            })
        entries.sort(key=lambda item: (item["updated_utc"], item["name"]), reverse=True)
        return entries

    def _written_results(self) -> list[tuple[Path, dict]]:
        entries = []
        for path in self.results_root.glob("*.yaml"):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                modified = path.stat().st_mtime_ns
            except (OSError, yaml.YAMLError):
                continue
            if isinstance(data, dict):
                entries.append((path, data, modified))
        entries.sort(key=lambda item: item[2], reverse=True)
        return [(path, data) for path, data, _ in entries]

    def _load_written_result(self, predicate: Callable[[dict], bool]) -> tuple[Path, dict]:
        for path, data in self._written_results():
            if predicate(data):
                return path, data
        raise CalibrationError("缺少已写入且符合条件的输入标定结果，请先完成并写入手眼/双目标定")

    @staticmethod
    def _stereo_between(stereo: dict, first_camera: str, second_camera: str) -> np.ndarray:
        camera_a = str(stereo.get("camera_a") or "")
        camera_b = str(stereo.get("camera_b") or "")
        if not first_camera or not second_camera or first_camera == second_camera:
            raise CalibrationError("双臂组合的相机身份缺失或相同")
        if (camera_a, camera_b) == (first_camera, second_camera):
            return WorkbenchCore._result_matrix(stereo)
        if (camera_a, camera_b) == (second_camera, first_camera):
            return np.linalg.inv(WorkbenchCore._result_matrix(stereo))
        raise CalibrationError("手眼结果相机与双目标定的相机顺序或身份不匹配")

    @staticmethod
    def _validate_camera_side(stereo: dict, camera_id: str, side: str) -> None:
        mapping = stereo.get("camera_arm_sides")
        if isinstance(mapping, dict) and mapping:
            if mapping.get(camera_id) != side:
                raise CalibrationError(f"相机 {camera_id} 与 {side} 腕部角色不一致")

    def _dual_arm_state(self) -> dict:
        written = self._written_results()

        def latest(predicate):
            return next(((path, data) for path, data in written if predicate(data)), (None, None))

        def item(label, found):
            path, data = found
            return {"label": label, "name": path.name if path else label,
                    "path": str(path) if path else "", "ready": data is not None}

        left_external = latest(lambda data: data.get("type") == EYE_TO_HAND and data.get("side") == "left")
        right_external = latest(lambda data: data.get("type") == EYE_TO_HAND and data.get("side") == "right")
        left_wrist = latest(lambda data: data.get("type") == EYE_IN_HAND and data.get("side") == "left")
        right_wrist = latest(lambda data: data.get("type") == EYE_IN_HAND and data.get("side") == "right")
        stereo = latest(lambda data: data.get("type") == STEREO
                        and {"left", "right"}.issubset((data.get("reference_arm_poses") or {}).keys()))
        handeye = latest(lambda data: data.get("type") == EYE_IN_HAND)
        bridge_stereo = latest(lambda data: data.get("type") == STEREO
                               and handeye[1] is not None
                               and handeye[1].get("side") in (data.get("reference_arm_poses") or {}))
        groups = {
            "external_pair": ("手外双目组合", [
                item("左臂手外结果", left_external), item("右臂手外结果", right_external)]),
            "wrist_stereo": ("腕部双目组合", [
                item("左腕手眼结果", left_wrist), item("右腕手眼结果", right_wrist),
                item("含左右臂参考位姿的双目结果", stereo)]),
            "external_bridge": ("手外 ← 腕部桥接", [
                item("腕部手眼结果", handeye), item("含对应臂参考位姿的双目结果", bridge_stereo)]),
        }

        def side_matches(data, camera_id, side):
            mapping = data.get("camera_arm_sides") if data else None
            return not isinstance(mapping, dict) or not mapping or mapping.get(camera_id) == side

        ready = {source: all(entry["ready"] for entry in items)
                 for source, (_, items) in groups.items()}
        if left_external[1] is not None and right_external[1] is not None:
            ready["external_pair"] = bool(left_external[1].get("camera_id")) and (
                left_external[1].get("camera_id") == right_external[1].get("camera_id"))
        if left_wrist[1] is not None and right_wrist[1] is not None and stereo[1] is not None:
            left_camera = left_wrist[1].get("camera_id")
            right_camera = right_wrist[1].get("camera_id")
            ready["wrist_stereo"] = (
                bool(left_camera and right_camera and left_camera != right_camera)
                and {stereo[1].get("camera_a"), stereo[1].get("camera_b")} == {left_camera, right_camera}
                and side_matches(stereo[1], left_camera, "left")
                and side_matches(stereo[1], right_camera, "right"))
        if handeye[1] is not None and bridge_stereo[1] is not None:
            camera_id = handeye[1].get("camera_id")
            side = handeye[1].get("side")
            ready["external_bridge"] = (
                bool(camera_id and side in ("left", "right"))
                and camera_id in (bridge_stereo[1].get("camera_a"), bridge_stereo[1].get("camera_b"))
                and side_matches(bridge_stereo[1], camera_id, side))
        return {source: {"label": label, "items": items, "ready": ready[source]}
                for source, (label, items) in groups.items()}

    @staticmethod
    def _result_matrix(result: dict) -> np.ndarray:
        return _matrix_from_pose({"xyz_m": result.get("translation_xyz_m"),
                                  "quat_xyzw": result.get("rotation_xyzw")})

    def compose(self, source: str, confirm_write: bool = False) -> dict:
        with self._action_lock:
            input_files: list[tuple[Path, dict]] = []
            if source == "external_pair":
                left_path, left = self._load_written_result(
                    lambda item: item.get("type") == EYE_TO_HAND and item.get("side") == "left")
                if not left.get("camera_id"):
                    raise CalibrationError("左臂手外结果缺少相机身份")
                right_path, right = self._load_written_result(
                    lambda item: item.get("type") == EYE_TO_HAND
                    and item.get("side") == "right"
                    and item.get("camera_id") == left.get("camera_id"))
                matrix = compose_external_pair(self._result_matrix(left), self._result_matrix(right))
                parent, child = "left_base", "right_base"
                input_files = [(left_path, left), (right_path, right)]
            elif source == "wrist_stereo":
                left_path, left = self._load_written_result(
                    lambda item: item.get("type") == EYE_IN_HAND and item.get("side") == "left")
                left_camera = str(left.get("camera_id") or "")
                if not left_camera:
                    raise CalibrationError("左腕手眼结果缺少相机身份")
                right_path, right = self._load_written_result(
                    lambda item: item.get("type") == EYE_IN_HAND
                    and item.get("side") == "right"
                    and item.get("camera_id")
                    and item.get("camera_id") != left_camera)
                right_camera = str(right.get("camera_id") or "")
                stereo_path, stereo = self._load_written_result(
                    lambda item: item.get("type") == STEREO
                    and {item.get("camera_a"), item.get("camera_b")} == {left_camera, right_camera}
                    and {"left", "right"}.issubset((item.get("reference_arm_poses") or {}).keys()))
                self._validate_camera_side(stereo, left_camera, "left")
                self._validate_camera_side(stereo, right_camera, "right")
                left_cam_right_cam = self._stereo_between(stereo, left_camera, right_camera)
                poses = stereo.get("reference_arm_poses") or {}
                if "left" not in poses or "right" not in poses:
                    raise CalibrationError("双目结果缺少左右臂参考位姿，无法桥接")
                matrix = compose_wrist_stereo(
                    self._result_matrix(left), self._result_matrix(right), left_cam_right_cam,
                    _matrix_from_pose(poses["left"]), _matrix_from_pose(poses["right"]))
                parent, child = "left_base", "right_base"
                input_files = [(left_path, left), (right_path, right), (stereo_path, stereo)]
            elif source == "external_bridge":
                stereo_path, stereo = self._load_written_result(
                    lambda item: item.get("type") == STEREO
                    and bool(item.get("reference_arm_poses")))
                poses = stereo.get("reference_arm_poses") or {}
                camera_a = str(stereo.get("camera_a") or "")
                camera_b = str(stereo.get("camera_b") or "")
                handeye_path, handeye = self._load_written_result(
                    lambda item: item.get("type") == EYE_IN_HAND
                    and item.get("camera_id") in (camera_a, camera_b)
                    and item.get("side") in poses)
                side = str(handeye.get("side") or "")
                camera_id = str(handeye.get("camera_id") or "")
                self._validate_camera_side(stereo, camera_id, side)
                if camera_id == camera_a:
                    other_camera = camera_b
                elif camera_id == camera_b:
                    other_camera = camera_a
                else:
                    raise CalibrationError("腕部手眼相机不属于该双目标定")
                wrist_external = self._stereo_between(stereo, camera_id, other_camera)
                matrix = compose_external_bridge(
                    _matrix_from_pose(poses[side]), self._result_matrix(handeye), wrist_external)
                parent, child = "base", "external_camera"
                input_files = [(handeye_path, handeye), (stereo_path, stereo)]
            else:
                raise CalibrationError("未知双臂组合来源")
            inputs = []
            for path, item in input_files:
                inputs.append({
                    "type": item.get("type"), "side": item.get("side"),
                    "camera_id": item.get("camera_id"),
                    "camera_a": item.get("camera_a"), "camera_b": item.get("camera_b"),
                    "path": str(path.resolve()), "sha256": sha256_file(path),
                })
            xyz, quat = xyz_quat_from_matrix(matrix)
            result = {
                "type": DUAL_ARM, "kind": "dual_arm", "source": source,
                "parent_frame": parent, "child_frame": child,
                "translation_xyz_m": xyz, "rotation_xyzw": quat,
                "inputs": inputs,
                "timing_verified": False, "tf_check": "not_available",
                "written_utc": utc_now(),
            }
            input_hash = sha256_bytes(json.dumps(_jsonable(inputs), ensure_ascii=False,
                                                 sort_keys=True, separators=(",", ":")).encode("utf-8"))
            solution = Solution("dual_arm", result,
                                self.results_root / f"dual_arm_{safe_component(source)}.yaml",
                                "", input_hash)
            hard, warnings, token = self._write_review(solution)
            solution.warning = "；".join(warnings)
            self._last_solution = solution
            if hard:
                raise CalibrationError("当前组合不可写入：" + hard)
            if confirm_write:
                return self.write_result(confirm_warning=True, confirmation_token=token)
            return {"ok": True, "message": "组合预览完成，尚未写入", "result": result,
                    "config_path": str(solution.target_path), "written": False,
                    "warning": solution.warning, "block_reason": hard}

    # ------------------------------------------------------------------ write
    @staticmethod
    def _backup(path: Path) -> Path:
        if not path.is_file():
            return path
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        backup = path.with_name(f"{path.name}.{stamp}.bak")
        shutil.copy2(path, backup)
        return backup

    def write_result(self, confirm_warning: bool = False, confirmation_token: str = "") -> dict:
        with self._action_lock:
            solution = self._last_solution
            if solution is None:
                raise CalibrationError("请先求解")
            if solution.stale:
                raise CalibrationError("样本或配置已变化，请重新求解")
            hard, warnings, token = self._write_review(solution)
            if hard:
                raise CalibrationError("当前结果不可写入：" + hard)
            if warnings and (confirm_warning is not True or confirmation_token != token):
                raise CalibrationError("写入前需确认当前质量警告，并重新获取确认令牌")
            written = copy.deepcopy(solution.result)
            written["timing_verified"] = bool(written.get("timing_verified", False))
            written["tf_check"] = written.get("tf_check", "not_available")
            if warnings:
                written["write_quality_policy"] = "operator_confirmed_warning"
                written["write_quality_warnings"] = warnings
                written["write_confirmation_utc"] = utc_now()
            else:
                written["write_quality_policy"] = "standard"
            if solution.kind == "handeye":
                strict_reason = handeye_write_block_reason(written, policy="strict")
                written["strict_quality_gate"] = "failed" if strict_reason else "passed"
                written["strict_quality_reason"] = strict_reason
                written["se3"] = {
                    "mounting": written.get("mode"),
                    "parent_frame": written.get("parent_frame"),
                    "child_frame": written.get("child_frame"),
                    "translation_xyz_m": written.get("translation_xyz_m"),
                    "rotation_xyzw": written.get("rotation_xyzw"),
                    "timing_verified": written.get("timing_verified", False),
                    "source_session": written.get("source_session"),
                }
                if solution.npy_path is not None:
                    self._backup(solution.npy_path)
                    save_se3_result(str(solution.npy_path), written["se3"], {
                        "profile": solution.profile or "default",
                        "source": "web_workbench",
                        "timing_verified": False,
                        "source_session": written.get("source_session"),
                    })
            backup = self._backup(solution.target_path)
            text = yaml.safe_dump(_jsonable(written), allow_unicode=True, sort_keys=False)
            atomic_write_text(solution.target_path, text)
            if self._session is not None:
                atomic_write_text(self._session.results_dir / solution.target_path.name, text)
            self.log(f"已写入 {solution.target_path.name}" + ("（已确认警告）" if warnings else ""))
            return {"ok": True, "message": f"已写入 {solution.target_path.name}",
                    "result": written, "config_path": str(solution.target_path),
                    "backup_path": str(backup) if backup != solution.target_path else "",
                    "written": True, "warning": "；".join(warnings)}

    # ------------------------------------------------------------ robots / auto
    def connect_robot(self, side: str, ip: str) -> dict:
        if side not in ("left", "right"):
            raise CalibrationError("机械臂侧别无效")
        address = str(ip or "").strip()
        if not address:
            raise CalibrationError("请填写机械臂 IP")
        with self._action_lock:
            if side in self._robots:
                self._robots[side].disconnect()
                self._robots.pop(side, None)
            from src.robot import create_robot
            robot = create_robot("primary_arm", ip=address)
            try:
                connected = bool(robot.connect_feedback_only())
            except Exception:
                connected = False
            if not connected:
                try:
                    robot.disconnect()
                except Exception:
                    pass
                self._robot_errors[side] = "只读反馈连接失败"
                raise CalibrationError("机械臂只读反馈连接失败")
            self._robots[side] = robot
            self._robot_ips[side] = address
            self._robot_errors[side] = ""
            self.log(f"{side} 机械臂只读反馈已连接：{address}")
            return {"ok": True, "message": "只读反馈已连接（无运动控制）"}

    def disconnect_robot(self, side: str) -> dict:
        if side not in ("left", "right"):
            raise CalibrationError("机械臂侧别无效")
        with self._action_lock:
            robot = self._robots.pop(side, None)
            if robot is not None:
                robot.disconnect()
            self.log(f"{side} 机械臂反馈已断开")
            return {"ok": True, "message": "反馈连接已断开"}

    def joints(self) -> dict:
        with self._lock:
            payload = {}
            for side in ("left", "right"):
                pose = self._robot_pose(side)
                payload[side] = None if pose is None else {**pose, "age_s": 0.0,
                                                           "connected": side in self._robots}
            return {**payload, "server_time": utc_now(), "motion_enabled": False,
                    "feedback_kind": "tcp_pose"}

    def auto_preview(self) -> dict:
        if self._session is None:
            raise CalibrationError("请先打开样本集")
        return recorded_pose_preview(self._session.records(), self.side, self.camera_a)

    def auto_simulation_start(self) -> dict:
        self._auto_task.start("synthetic")
        return {"ok": True, "message": "纯数学模拟已启动（不连接机械臂）"}

    def auto_simulation_cancel(self) -> dict:
        self._auto_task.cancel()
        return {"ok": True, "message": "已请求取消模拟"}

    # ---------------------------------------------------------------- readback
    def result_text(self, path: str) -> dict:
        target = Path(path).resolve()
        allowed_roots = [self.results_root.resolve()]
        if self._session is not None:
            allowed_roots.append(self._session.results_dir.resolve())
        if not any(target == root or root in target.parents for root in allowed_roots):
            raise CalibrationError("结果路径不在允许目录内")
        if not target.is_file():
            raise CalibrationError("结果文件不存在")
        if target.suffix.lower() not in {".yaml", ".yml", ".txt", ".json"}:
            raise CalibrationError("不支持的结果格式")
        if target.stat().st_size > 2 * 1024 * 1024:
            raise CalibrationError("结果文件过大")
        return {"path": str(target), "text": target.read_text(encoding="utf-8")}

    def shutdown(self) -> None:
        with self._action_lock:
            self._auto_task.shutdown()
            for side in list(self._robots):
                try:
                    self._robots[side].disconnect()
                except Exception:
                    pass
            self._robots.clear()
            self.camera_hub.shutdown()
