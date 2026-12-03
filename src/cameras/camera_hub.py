# -*- coding: utf-8 -*-
"""无 Qt 的相机共享中心：惰性 2D 实例、共享 D435、所有权与缓存帧。"""

from __future__ import annotations

import copy
import json
import os
import pickle
import re
import threading
import time
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np

from .camera_registry import (
    list_camera_configs,
    create_camera_by_id,
)


@dataclass
class _Channel:
    """相机状态仅由 CameraHub 的 RLock 保护；硬件调用不持有该锁。"""

    config: dict
    camera: object = None
    connected: bool = False
    owner: object = None
    frame: object = None
    timestamp_ns: object = None
    frame_index: int = 0
    frames_per_second: float = 0.0
    generation: int = 0
    last_error: object = None
    thread: object = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    operation_lock: threading.RLock = field(default_factory=threading.RLock)


class CameraHub:
    """把配置中的 2D 与已注册的 RealSense 统一为可共享的相机通道。

    构造和查询不会连接硬件。D435 只能通过 ``shared_cameras`` 或
    ``register_shared`` 注册；未共享的 2D 在首次连接时按 ID 创建。
    ``connect`` 发现相机已被其它 owner 使用时会复用连接而不夺取所有权。
    """

    _POLL_INTERVAL_S = 0.03
    _JOIN_TIMEOUT_S = 1.0
    _ERROR_INTERVAL_S = 0.25
    _D435_IDS = {"cam_b", "d435", "camera_b", "realsense", "realsense_d435"}

    def __init__(self, shared_cameras=None, project_root=None):
        self._explicit_project_root = project_root is not None
        self.project_root = os.path.abspath(os.fspath(project_root or "."))
        self._lock = threading.RLock()
        self._channels: dict[str, _Channel] = {}
        self._extra_channels: dict[str, _Channel] = {}
        self._load_config()

        for camera_id, camera in (shared_cameras or {}).items():
            self.register_shared(camera_id, camera)

    # ------------------------------------------------------------------
    # 配置与注册
    # ------------------------------------------------------------------
    def _load_config(self):
        config_path = Path(self.project_root) / "config" / "cameras.json"
        entries = None
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            entries = data.get("cameras") if isinstance(data, dict) else data
            if not isinstance(entries, list):
                raise ValueError("cameras 不是列表")
        except FileNotFoundError:
            entries = list_camera_configs()
        except (OSError, ValueError, TypeError) as exc:
            self._config_error = str(exc)
            entries = list_camera_configs()

        seen = set()
        position = 0
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            cid = str(entry.get("id") or "").strip()
            if not cid:
                continue
            position += 1
            if cid in seen:
                continue
            seen.add(cid)
            config = copy.deepcopy(entry)
            config["_kind"] = self._classify(None, config)
            label = str(config.get("label") or f"相机{self._camera_label(position)}").strip()
            config["label"] = label
            self._channels[cid] = _Channel(config=config)

    @staticmethod
    def _camera_label(number: int) -> str:
        """1=A, 2=B, ...；超过 26 继续使用 AA/AB 形式。"""
        result = ""
        value = int(number)
        while value > 0:
            value, remainder = divmod(value - 1, 26)
            result = chr(ord("A") + remainder) + result
        return result or "A"

    @staticmethod
    def _normalise_id(camera_id):
        cid = str(camera_id).strip()
        if not cid:
            raise ValueError("camera_id 不能为空")
        return cid

    @staticmethod
    def _classify(camera, config):
        declared = str(config.get("driver") or "").strip().lower()
        if (declared in CameraHub._D435_IDS
                or "realsense" in declared
                or "d435" in declared):
            return "depth"
        if camera is None:
            return "2d"
        name = f"{type(camera).__module__}.{type(camera).__name__}".lower()
        if "d435" in name or "realsense" in name:
            return "depth"
        if all(callable(getattr(camera, method, None))
               for method in ("start", "stop", "get_frames")):
            return "depth"
        return "2d"

    @staticmethod
    def _metadata(camera_id, camera, config):
        for key, default in (
            ("camera_id", camera_id),
            ("role", "realsense"),
            ("calib_profile", "default"),
            ("default_exposure_us", 0),
            ("default_gain_db", 0.0),
        ):
            if not hasattr(camera, key):
                try:
                    setattr(camera, key, default)
                except (AttributeError, TypeError):
                    pass

    def _default_config(self, camera_id, kind):
        suffix = camera_id.rsplit("_", 1)[-1].upper()
        if len(suffix) == 1 and "A" <= suffix <= "Z":
            label = f"相机{suffix}"
        else:
            position = len(self._channels) + len(self._extra_channels) + 1
            label = f"相机{self._camera_label(position)}"
        return {
            "id": camera_id,
            "label": label,
            "driver": "realsense" if kind == "depth" else "unknown",
            "role": "realsense" if kind == "depth" else "custom_2d",
            "calib_profile": "default",
            "resolution": [0, 0],
        }

    def _is_d435_channel(self, channel: _Channel) -> bool:
        return channel.config.get("_kind") == "depth"

    def register_dynamic(self, camera_id, camera, label, driver,
                         resolution=(640, 480), role="dynamic_2d"):
        """注册运行时发现的 2D 相机，并补全其通道配置。"""
        cid = self.register_shared(camera_id, camera) or self._normalise_id(camera_id)
        channel = self._channel(cid)
        if channel is None:
            return ""
        width, height = int(resolution[0]), int(resolution[1])
        with self._lock:
            channel.config.update({
                "id": cid,
                "label": str(label or cid),
                "driver": str(driver or "unknown"),
                "role": str(role),
                "calib_profile": "default",
                "resolution": [width, height],
                "_kind": "2d",
            })
        self._metadata(cid, camera, channel.config)
        try:
            camera.driver = str(driver or "unknown")
        except Exception:
            pass
        return cid

    def register_webcam(self, index, label=None, resolution=(640, 480)):
        """按 OpenCV 索引注册一台未连接的电脑摄像头。"""
        index = int(index)
        cid = f"webcam_{index}"
        if self._channel(cid) is not None:
            return cid
        from .camera_base import build_camera
        camera = build_camera(
            "webcam", device_index=index,
            width=int(resolution[0]), height=int(resolution[1]),
            color_boost=1.0)
        return self.register_dynamic(
            cid, camera, label or f"电脑摄像头 {index}", "webcam",
            resolution=resolution, role="webcam_2d")

    def register_shared(self, camera_id, camera):
        """注册/替换共享实例；只建立引用，不连接、启动或停止设备。

        已连接的实例仅同步 Hub 的连接状态，owner 保持为 None；只有显式
        ``connect`` 成功后才启动 Hub 采集线程并记录 owner。
        """
        cid = self._normalise_id(camera_id)
        if camera is None:
            raise ValueError("camera 不能为 None")

        with self._lock:
            channel = self._channels.get(cid) or self._extra_channels.get(cid)
            if channel is None:
                config = self._default_config(cid, self._classify(camera, {}))
                channel = _Channel(config=config)
                self._extra_channels[cid] = channel
            kind = self._classify(camera, channel.config)
            channel.config["_kind"] = kind
            if kind == "depth":
                channel.config.setdefault("driver", "realsense")
                channel.config.setdefault("role", "realsense")
            self._metadata(cid, camera, channel.config)

            operation = channel.operation_lock
            with operation:
                old_camera = channel.camera
                old_kind = self._is_d435_channel(channel)
                old_owner = channel.owner
                old_connected = channel.connected
                old_thread = channel.thread
                old_stop_event = channel.stop_event
                if old_camera is not None and old_camera is not camera:
                    old_stop_event.set()
                    channel.thread = None
                    if old_thread is not None and old_thread.is_alive():
                        old_thread.join(self._JOIN_TIMEOUT_S)
                    if old_connected and old_owner is not None:
                        try:
                            if old_kind:
                                old_camera.stop()
                            else:
                                old_camera.disconnect()
                        except Exception:
                            pass

                channel.camera = camera
                channel.owner = None
                channel.connected = bool(
                    getattr(camera, "pipeline", None) is not None
                    or getattr(camera, "connected", False)
                )
                channel.frame = None
                channel.timestamp_ns = None
                channel.frame_index = 0
                channel.frames_per_second = 0.0
                channel.generation += 1
                channel.last_error = None
                channel.thread = None
                channel.stop_event = threading.Event()

    # ------------------------------------------------------------------
    # 连接生命周期
    # ------------------------------------------------------------------
    def _external_camera_connected(self, channel: _Channel) -> bool:
        camera = channel.camera
        if camera is None:
            return False
        if self._is_d435_channel(channel):
            return bool(getattr(camera, "pipeline", None) is not None)
        return bool(getattr(camera, "connected", False))

    def connect(self, camera_id, owner="web") -> bool:
        """显式连接；已连接则复用且不改变 owner。"""
        cid = self._normalise_id(camera_id)
        with self._lock:
            channel = self._channels.get(cid) or self._extra_channels.get(cid)
            if channel is None:
                channel = _Channel(config=self._default_config(cid, "2d"))
                self._extra_channels[cid] = channel
            operation = channel.operation_lock

        with operation:
            with self._lock:
                if channel.connected or self._external_camera_connected(channel):
                    channel.connected = True
                    if channel.thread is None or not channel.thread.is_alive():
                        channel.stop_event.clear()
                        self._start_thread_locked(channel)
                    return True

                depth_channel = self._is_d435_channel(channel)
                if depth_channel and channel.camera is None:
                    channel.last_error = "D435 未注册共享相机"
                    return False

                try:
                    if channel.camera is None:
                        channel.camera = create_camera_by_id(cid)
                        channel.config["_kind"] = "2d"
                        self._metadata(cid, channel.camera, channel.config)
                    camera = channel.camera
                except Exception as exc:
                    channel.last_error = str(exc)
                    return False

                # 硬件 connect/start 可能耗时；期间其它线程仍可读取状态/缓存帧。
                try:
                    if depth_channel:
                        result = camera.start()
                        connected = result is not False
                    else:
                        result = camera.connect()
                        connected = result is not False
                except Exception as exc:
                    channel.last_error = str(exc)
                    return False

                if not connected:
                    channel.last_error = (str(getattr(camera, "last_error", "") or "")
                                          or "相机连接失败")
                    return False

                with self._lock:
                    channel.connected = True
                    channel.owner = owner
                    channel.last_error = None
                    channel.frame = None
                    channel.timestamp_ns = None
                    channel.frame_index = 0
                    channel.frames_per_second = 0.0
                    channel.stop_event.clear()
                    self._start_thread_locked(channel)
                return True

    def _start_thread_locked(self, channel: _Channel):
        if channel.thread is not None and channel.thread.is_alive():
            return
        channel.stop_event.clear()
        thread = threading.Thread(
            target=self._capture_loop,
            args=(channel, channel.generation),
            name=f"CameraHub-{channel.config.get('id', 'camera')}",
            daemon=True,
        )
        channel.thread = thread
        thread.start()

    def _capture_loop(self, channel: _Channel, generation: int):
        index = 0
        previous_receive_ns = None
        measured_fps = 0.0
        last_error = None
        last_error_report = 0.0

        while not channel.stop_event.is_set():
            with self._lock:
                if channel.generation != generation:
                    return
            tick = time.monotonic()
            camera = channel.camera
            if camera is None:
                channel.stop_event.wait(self._POLL_INTERVAL_S)
                continue

            try:
                if self._is_d435_channel(channel):
                    frames = camera.get_frames()
                    if isinstance(frames, dict):
                        frame = next(iter(frames.values()), None)
                    elif isinstance(frames, (tuple, list)):
                        frame = frames[0] if frames else None
                    elif frames is not None and hasattr(frames, "__getitem__"):
                        frame = frames[0]
                    else:
                        frame = frames
                else:
                    frame = camera.get_frame()
                if frame is None:
                    raise RuntimeError("相机未返回图像")

                # 在驱动返回后立即记录实际缓存接收时间，不使用驱动内部时间戳。
                receive_ns = time.time_ns()
                image = np.asarray(frame)
                if image.ndim != 3 or image.shape[2] < 3 or image.size == 0:
                    raise RuntimeError("相机返回了无效图像")
                frame = np.ascontiguousarray(image[:, :, :3]).copy()
                height, width = frame.shape[:2]
                index += 1
                if previous_receive_ns is not None and receive_ns > previous_receive_ns:
                    instant_fps = 1_000_000_000.0 / (receive_ns - previous_receive_ns)
                    measured_fps = instant_fps if not measured_fps else 0.8 * measured_fps + 0.2 * instant_fps
                previous_receive_ns = receive_ns

                with self._lock:
                    if channel.generation != generation or channel.stop_event.is_set():
                        return
                    channel.frame = frame
                    channel.timestamp_ns = receive_ns
                    channel.frame_index = index
                    channel.frames_per_second = measured_fps
                    channel.last_error = None
                last_error = None
            except Exception as exc:
                message = str(exc) or type(exc).__name__
                now = time.monotonic()
                if message != last_error or now - last_error_report >= self._ERROR_INTERVAL_S:
                    with self._lock:
                        if channel.generation != generation or channel.stop_event.is_set():
                            return
                        channel.last_error = message
                    last_error = message
                    last_error_report = now
                # 2D 驱动失败常为 SDK 超时；失败后额外等待，避免疯狂空转。
                channel.stop_event.wait(self._POLL_INTERVAL_S)

            elapsed = time.monotonic() - tick
            if elapsed < self._POLL_INTERVAL_S:
                channel.stop_event.wait(self._POLL_INTERVAL_S - elapsed)

    def disconnect(self, camera_id, owner="web") -> bool:
        """仅 owner 匹配时停止采集并断开硬件。"""
        cid = self._normalise_id(camera_id)
        with self._lock:
            channel = self._channels.get(cid) or self._extra_channels.get(cid)
            if channel is None:
                return False
            if channel.owner != owner:
                return False
            operation = channel.operation_lock

        with operation:
            with self._lock:
                if channel.owner != owner:
                    return False
                channel.stop_event.set()
                thread = channel.thread
                channel.thread = None

            if thread is not None and thread.is_alive():
                thread.join(self._JOIN_TIMEOUT_S)
            if thread is not None and thread.is_alive():
                with self._lock:
                    channel.thread = thread
                    channel.last_error = "采集线程仍在停止，暂不断开硬件"
                return False

            camera = channel.camera
            try:
                if camera is not None:
                    if self._is_d435_channel(channel):
                        camera.stop()
                    else:
                        camera.disconnect()
            except Exception as exc:
                with self._lock:
                    channel.last_error = str(exc)
                    if (channel.owner == owner and channel.connected
                            and self._external_camera_connected(channel)):
                        self._start_thread_locked(channel)
                return False
            with self._lock:
                channel.connected = False
                channel.owner = None
                channel.frame = None
                channel.timestamp_ns = None
                channel.frame_index = 0
                channel.frames_per_second = 0.0
            return True

    def disconnect_owner(self, owner) -> None:
        """断开某 owner 拥有的全部相机。"""
        with self._lock:
            ids = [cid for cid, channel in self._channels.items()
                   if channel.owner == owner]
            ids.extend(cid for cid, channel in self._extra_channels.items()
                       if channel.owner == owner)
        for camera_id in ids:
            self.disconnect(camera_id, owner=owner)

    def shutdown(self) -> None:
        """停止全部 Hub 线程，仅断开由 Hub 连接的 owner。"""
        with self._lock:
            ids = list(dict.fromkeys([*self._channels, *self._extra_channels]))
        for camera_id in ids:
            channel = self._channel(camera_id)
            if channel is None:
                continue
            operation = channel.operation_lock
            with operation:
                with self._lock:
                    hub_thread = channel.thread
                    owner = channel.owner
                    channel.stop_event.set()
                    if hub_thread is not None:
                        channel.thread = None
                if hub_thread is not None and hub_thread.is_alive():
                    hub_thread.join(self._JOIN_TIMEOUT_S)
                if hub_thread is not None and hub_thread.is_alive():
                    with self._lock:
                        channel.thread = hub_thread
                        channel.last_error = "采集线程仍在停止， shutdown 保留硬件连接"
                    continue
                # 外部已连接且 owner 不属于 Hub：只停 Hub 线程，不碰硬件。
                if owner is None:
                    continue
                try:
                    if channel.camera is not None:
                        if self._is_d435_channel(channel):
                            channel.camera.stop()
                        else:
                            channel.camera.disconnect()
                except Exception as exc:
                    with self._lock:
                        channel.last_error = str(exc)
                    continue
                with self._lock:
                    channel.connected = False
                    channel.owner = None
                    channel.frame = None
                    channel.timestamp_ns = None
                    channel.frame_index = 0
                    channel.frames_per_second = 0.0

    # ------------------------------------------------------------------
    # 只读查询与图像访问
    # ------------------------------------------------------------------
    def _channel(self, camera_id):
        cid = self._normalise_id(camera_id)
        with self._lock:
            return self._channels.get(cid) or self._extra_channels.get(cid)

    @staticmethod
    def _size(channel: _Channel):
        frame = channel.frame
        if frame is not None:
            height, width = frame.shape[:2]
            return int(width), int(height)
        camera = channel.camera
        if camera is None:
            config = channel.config
            resolution = config.get("resolution") or []
            if isinstance(resolution, (list, tuple)) and len(resolution) >= 2:
                try:
                    return int(resolution[0]), int(resolution[1])
                except (TypeError, ValueError):
                    pass
            return 0, 0
        if channel.config.get("_kind") == "depth":
            try:
                width, height = camera.rgb_res
                return int(width), int(height)
            except (AttributeError, TypeError, ValueError):
                return 0, 0
        width = int(getattr(camera, "width", 0) or 0)
        height = int(getattr(camera, "height", 0) or 0)
        if width and height:
            return width, height
        config = channel.config
        resolution = config.get("resolution") or []
        if isinstance(resolution, (list, tuple)) and len(resolution) >= 2:
            try:
                return int(resolution[0]), int(resolution[1])
            except (TypeError, ValueError):
                pass
        return width, height

    def is_connected(self, camera_id) -> bool:
        channel = self._channel(camera_id)
        if channel is None:
            return False
        with self._lock:
            return bool(channel.connected)

    def list_2d_cameras(self) -> list[dict]:
        """只返回 2D 相机，保持配置顺序。"""
        return [item for item in self.list_cameras() if item.get("kind") == "2d"]

    def camera_instance(self, camera_id):
        """返回已创建的相机对象；未创建或未知 ID 返回 None。"""
        channel = self._channel(camera_id)
        return None if channel is None else channel.camera

    def disconnect_owned(self, owner) -> None:
        """断开指定 owner 拥有的全部相机。"""
        self.disconnect_owner(owner)

    def list_cameras(self) -> list[dict]:
        """按配置顺序返回只读状态摘要，不访问硬件。"""
        with self._lock:
            channels = list(self._channels.values())
            channels.extend(channel for cid, channel in self._extra_channels.items()
                            if cid not in self._channels)
            result = []
            for channel in channels:
                config = channel.config
                width, height = self._size(channel)
                result.append({
                    "id": config["id"],
                    "label": config.get("label") or config["id"],
                    "driver": config.get("driver") or "unknown",
                    "role": config.get("role") or "",
                    "connected": bool(channel.connected),
                    "width": width,
                    "height": height,
                    "kind": "depth" if self._is_d435_channel(channel) else "2d",
                    "calib_profile": config.get("calib_profile") or "default",
                    "last_error": channel.last_error,
                })
            return result

    def channel_state(self, camera_id) -> dict:
        channel = self._channel(camera_id)
        if channel is None:
            raise ValueError(f"未知相机 ID: {camera_id!r}")
        with self._lock:
            width, height = self._size(channel)
            age_s = None
            if channel.timestamp_ns is not None:
                age_s = max(0.0, (time.time_ns() - channel.timestamp_ns) / 1_000_000_000.0)
            return {
                "connected": bool(channel.connected),
                "has_image": channel.frame is not None,
                "width": width,
                "height": height,
                "fps": float(channel.frames_per_second),
                "age_s": age_s,
                "frame_index": int(channel.frame_index),
                "last_error": channel.last_error,
            }

    def get_frame(self, camera_id):
        """返回最新缓存 BGR 图像的副本；不访问硬件。"""
        channel = self._channel(camera_id)
        if channel is None:
            return None
        with self._lock:
            if channel.frame is None:
                return None
            return channel.frame.copy()

    def get_jpeg(self, camera_id, quality=80) -> bytes | None:
        frame = self.get_frame(camera_id)
        if frame is None:
            return None
        try:
            ok, encoded = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        except (cv2.error, TypeError, ValueError):
            return None
        return encoded.tobytes() if ok else None

    def capture(self, camera_id) -> dict | None:
        """读取缓存帧；时间戳未知时明确标记为 Hub 实际接收时间。"""
        channel = self._channel(camera_id)
        if channel is None:
            return None
        with self._lock:
            if channel.frame is None:
                return None
            frame = channel.frame.copy()
            height, width = frame.shape[:2]
            return {
                "image": frame,
                "timestamp_ns": int(channel.timestamp_ns),
                "source": "hub_receive",
                "frame_index": int(channel.frame_index),
                "width": int(width),
                "height": int(height),
            }

    # ------------------------------------------------------------------
    # 内参
    # ------------------------------------------------------------------
    @staticmethod
    def _field(value, *names):
        for name in names:
            item = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
            if item is not None:
                return item
        return None

    def _project_intrinsics_path(self, profile):
        if self._explicit_project_root:
            if not profile or str(profile) == "default":
                return Path(self.project_root) / "handeye_calibration.npy"
            safe = re.sub(r"[^0-9A-Za-z_.-]", "_", str(profile))
            return Path(self.project_root) / "calibration_data" / "handeye" / f"{safe}.npy"
        try:
            module = import_module("src.calibration.calibrate_handeye")
            return Path(module.resolve_output_file(profile))
        except (ImportError, AttributeError, OSError, ValueError):
            if not profile or str(profile) == "default":
                return Path("handeye_calibration.npy")
            safe = re.sub(r"[^0-9A-Za-z_.-]", "_", str(profile))
            return Path("calibration_data") / "handeye" / f"{safe}.npy"

    @staticmethod
    def _pick_intrinsics(data):
        for key in ("intrinsics", "camera_intrinsics", "camera_matrix", "K"):
            if key in data:
                return data[key]
        return None

    @staticmethod
    def _intrinsics_values(raw):
        if raw is None:
            return None
        matrix = CameraHub._field(raw, "camera_matrix", "K")
        if matrix is None and isinstance(raw, (list, tuple, np.ndarray)):
            array = np.asarray(raw)
            if array.shape == (3, 3):
                matrix = array
        values = {}
        if matrix is not None:
            try:
                matrix = np.asarray(matrix, dtype=float)
                values.update(fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
                              cx=float(matrix[0, 2]), cy=float(matrix[1, 2]))
            except (TypeError, ValueError, IndexError):
                pass
        for output, names in {
            "fx": ("fx",), "fy": ("fy",),
            "cx": ("cx", "ppx"), "cy": ("cy", "ppy"),
            "width": ("width",), "height": ("height",),
            "model": ("model",),
            "distortion": ("distortion", "dist_coeffs", "coeffs"),
        }.items():
            value = CameraHub._field(raw, *names)
            if value is not None:
                if isinstance(value, np.ndarray):
                    value = value.tolist()
                elif isinstance(value, np.generic):
                    value = value.item()
                values[output] = value
        if not all(key in values for key in ("fx", "fy", "cx", "cy")):
            return None
        return values

    def _load_project_intrinsics(self, profile):
        """按现有 profile 路径读取 npy/json；避免导入含 Qt 的标定页面。"""
        base = self._project_intrinsics_path(profile)
        candidates = [base, base.with_suffix(".json")]
        if str(profile) == "default":
            candidates.extend([
                Path(self.project_root) / "calibration_data" / "camera_intrinsics.npy",
                Path(self.project_root) / "calibration_data" / "camera_intrinsics.json",
                Path(self.project_root) / "calibration_data" / "intrinsics.json",
            ])
        for path in candidates:
            if not path.is_file():
                continue
            try:
                if path.suffix.lower() == ".npy":
                    loaded = np.load(path, allow_pickle=True)
                    data = loaded.item() if isinstance(loaded, np.ndarray) and loaded.shape == () else loaded
                    if not isinstance(data, dict):
                        continue
                else:
                    data = json.loads(path.read_text(encoding="utf-8"))
                values = self._intrinsics_values(self._pick_intrinsics(data))
                if values is None:
                    values = self._intrinsics_values(data)
                if values is not None:
                    return values
            except (OSError, ValueError, TypeError, EOFError, AttributeError, pickle.UnpicklingError):
                continue
        return None

    def intrinsics(self, camera_id) -> dict | None:
        channel = self._channel(camera_id)
        if channel is None:
            return None
        with self._lock:
            if self._is_d435_channel(channel):
                if channel.camera is None:
                    return None
                raw = getattr(channel.camera, "intrinsics", None)
                return self._intrinsics_values(raw)
            profile = channel.config.get("calib_profile") or "default"
            return self._load_project_intrinsics(profile)

    def intrinsics_detail(self, camera_id) -> dict:
        """返回内参及其真实来源；不猜测、不伪造数值。"""
        channel = self._channel(camera_id)
        if channel is None:
            return {"values": None, "source": "missing",
                    "message": f"未知相机：{camera_id}"}
        with self._lock:
            if self._is_d435_channel(channel):
                if channel.camera is None or not channel.connected:
                    return {"values": None, "source": "missing",
                            "message": "RealSense 未连接，请先连接相机再自动读取驱动内参"}
                values = self._intrinsics_values(getattr(channel.camera, "intrinsics", None))
                if values is None:
                    return {"values": None, "source": "missing",
                            "message": "RealSense 驱动未返回有效内参"}
                return {"values": values, "source": "driver",
                        "message": "已从 RealSense 驱动读取内参"}
            profile = channel.config.get("calib_profile") or "default"
            values = self._load_project_intrinsics(profile)
            if values is not None:
                return {"values": values, "source": "profile",
                        "message": f"已读取标定档案 {profile}"}
            driver = str(channel.config.get("driver") or "")
            if driver == "hikvision":
                message = "海康驱动无法直读内参；请先完成内参标定、导入 JSON，或手动填写"
            elif driver == "webcam":
                message = "电脑摄像头没有内参档案；请先标定、导入 JSON，或手动填写"
            else:
                message = "没有可用的驱动内参或标定档案；请先标定、导入 JSON，或手动填写"
            return {"values": None, "source": "missing", "message": message}
