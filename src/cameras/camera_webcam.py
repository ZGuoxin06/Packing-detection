# -*- coding: utf-8 -*-
"""电脑 USB/内置摄像头驱动（OpenCV）。"""

import os

import cv2
import numpy as np

from .camera_base import Camera2DBase


def _backend():
    if os.name == "nt":
        return getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)
    return getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)


class WebcamCamera(Camera2DBase):
    def __init__(self, device_index=0, width=640, height=480,
                 color_boost=1.0, fourcc="MJPG", **_kwargs):
        self.device_index = int(device_index)
        self.width = int(width or 0)
        self.height = int(height or 0)
        self.color_boost = float(color_boost or 1.0)
        self.fourcc = str(fourcc or "MJPG")
        self.connected = False
        self.last_error = ""
        self._cap = None

    def connect(self):
        if self.connected and self._cap is not None and self._cap.isOpened():
            return True
        self.disconnect()
        cap = cv2.VideoCapture(self.device_index, _backend())
        if not cap.isOpened() and _backend() != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            cap.release()
            self.last_error = f"无法打开电脑摄像头 {self.device_index}"
            return False
        try:
            if self.width > 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            if self.height > 0:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            try:
                cap.set(cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*self.fourcc[:4].ljust(4, " ")))
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            frame = None
            for _ in range(5):
                ok, candidate = cap.read()
                if ok and candidate is not None:
                    frame = candidate
                    break
            if frame is None:
                cap.release()
                self.last_error = f"电脑摄像头 {self.device_index} 无画面"
                return False
        except Exception as exc:
            cap.release()
            self.last_error = str(exc)
            return False
        self._cap = cap
        self.connected = True
        self.last_error = ""
        self._update_size(frame)
        return True

    def disconnect(self):
        cap, self._cap = self._cap, None
        self.connected = False
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def get_frame(self):
        if not self.connected or self._cap is None:
            return None
        try:
            ok, frame = self._cap.read()
        except Exception as exc:
            self.last_error = str(exc)
            return None
        if not ok or frame is None:
            return None
        self._update_size(frame)
        return self._normalise(frame)

    def _update_size(self, frame):
        if frame is not None and getattr(frame, "shape", None):
            self.height, self.width = int(frame.shape[0]), int(frame.shape[1])

    @staticmethod
    def _normalise(frame):
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return np.ascontiguousarray(frame)

    def ensure_color(self):
        return True

    def set_exposure(self, _exposure_us):
        return False

    def set_gain(self, _gain_db):
        return False

    def apply_fixed_settings(self, **_kwargs):
        return None

    def pixel_format_name(self):
        if self._cap is None:
            return "unknown"
        try:
            code = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        except Exception:
            return "unknown"
        if not code:
            return "unknown"
        return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip()


def probe_webcams(max_index=10):
    """探测可读的电脑摄像头，返回 [(index, width, height), ...]。"""
    found = []
    backend = _backend()
    for index in range(int(max_index) + 1):
        cap = None
        try:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                continue
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, "shape", None):
                found.append((index, int(frame.shape[1]), int(frame.shape[0])))
        except Exception:
            continue
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return found
