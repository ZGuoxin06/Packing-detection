# -*- coding: utf-8 -*-
"""后台视觉检测线程与线程安全的“最新结果”缓冲区。"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass(frozen=True)
class DetectionSnapshot:
    """一帧完整视觉结果。时间戳使用 monotonic，避免系统时间跳变。"""

    sequence: int
    timestamp: float
    result: Dict[str, Any]
    frame: Any
    latency_ms: float
    fps: float
    frame_3d: Any = None

    @property
    def age(self) -> float:
        return max(0.0, time.monotonic() - self.timestamp)


class LatestResultBuffer:
    """只保留最新结果；机械臂永远不会排队消费旧帧。"""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._snapshot: Optional[DetectionSnapshot] = None

    def write(self, snapshot: DetectionSnapshot) -> None:
        with self._condition:
            self._snapshot = snapshot
            self._condition.notify_all()

    def read(
        self,
        max_age: Optional[float] = None,
        after_sequence: Optional[int] = None,
        timeout: float = 0.0,
    ) -> Optional[DetectionSnapshot]:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            while True:
                item = self._snapshot
                is_new = item is not None and (
                    after_sequence is None or item.sequence > after_sequence
                )
                is_fresh = item is not None and (
                    max_age is None or item.age <= max_age
                )
                if is_new and is_fresh:
                    return item
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)


class DetectionWorker:
    """持续执行采帧、YOLO、2D/3D融合，并发布最新完整结果。"""

    def __init__(
        self,
        process_frame: Callable[[], Optional[Dict[str, Any]]],
        buffer: LatestResultBuffer,
        target_fps: float = 12.0,
        log_interval: float = 5.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if target_fps < 0:
            raise ValueError("target_fps 不能小于 0；0 表示不限帧")
        self.process_frame = process_frame
        self.buffer = buffer
        self.target_fps = float(target_fps)
        self.log_interval = max(0.5, float(log_interval))
        self.logger = logger or logging.getLogger(__name__)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sequence = 0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="vision-detection", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout)

    def _run(self) -> None:
        recent_times = deque(maxlen=30)
        last_log = time.monotonic()
        while not self._stop_event.is_set():
            cycle_start = time.monotonic()
            try:
                payload = self.process_frame()
                completed_at = time.monotonic()
                latency_ms = (completed_at - cycle_start) * 1000.0
                recent_times.append(completed_at)
                fps = 0.0
                if len(recent_times) > 1:
                    fps = (len(recent_times) - 1) / (
                        recent_times[-1] - recent_times[0]
                    )

                if payload is not None:
                    self._sequence += 1
                    result = payload.get("result", payload)
                    frame = payload.get("frame")
                    frame_3d = payload.get("frame_3d")
                    self.buffer.write(
                        DetectionSnapshot(
                            sequence=self._sequence,
                            timestamp=completed_at,
                            result=result,
                            frame=frame,
                            latency_ms=latency_ms,
                            fps=fps,
                            frame_3d=frame_3d,
                        )
                    )

                if completed_at - last_log >= self.log_interval:
                    self.logger.info(
                        "[视觉性能] FPS=%.2f, 单帧延迟=%.1f ms, 目标FPS=%s",
                        fps,
                        latency_ms,
                        f"{self.target_fps:.1f}" if self.target_fps else "不限",
                    )
                    last_log = completed_at
            except Exception:
                self.logger.exception("检测线程单帧处理失败，线程将继续运行")

            if self.target_fps:
                period = 1.0 / self.target_fps
                self._stop_event.wait(max(0.0, period - (time.monotonic() - cycle_start)))
