"""Offline-only automatic hand-eye workflow; no robot interfaces are imported.

The analytical inputs exercise orchestration and solver wiring. They are not
images, robot trajectories, collision checks, or evidence of hardware safety.
"""
import copy
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .config import EYE_IN_HAND, TARGET_SAMPLES
from .handeye_solver import (rotation_axis_coverage, solve_handeye,
                             validate_handeye_holdout)


def _transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
    result[:3, 3] = translation
    return result


class OfflineCalibrationTask:
    """One process-owned synthetic task, isolated from all robot commands."""

    def __init__(self):
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._thread = None
        self._closed = False
        self._state = {'mode': 'synthetic', 'state': 'IDLE', 'valid': 0,
                       'invalid': 0, 'target': TARGET_SAMPLES, 'events': [],
                       'report': None, 'real_motion_available': False}

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self._state)

    def _transition(self, state, detail=''):
        with self._lock:
            self._state['state'] = state
            self._state['events'].append({'state': state, 'detail': detail,
                                          'monotonic_s': time.monotonic()})

    def start(self, mode='synthetic'):
        if mode != 'synthetic':
            raise ValueError('真实运动未开放：停止机制及实际轨迹尚未验证')
        with self._lock:
            if self._closed:
                raise ValueError('模拟任务已关闭')
            if self._thread and self._thread.is_alive():
                raise ValueError('模拟任务正在运行')
            self._cancel.clear()
            self._state = {'mode': 'synthetic', 'state': 'IDLE', 'valid': 0,
                           'invalid': 0, 'target': TARGET_SAMPLES, 'events': [],
                           'report': None, 'real_motion_available': False}
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def cancel(self):
        with self._lock:
            if not self._thread or not self._thread.is_alive():
                raise ValueError('没有运行中的模拟任务')
            self._cancel.set()

    def shutdown(self):
        with self._lock:
            self._closed = True
            thread = self._thread
            if thread is not None and thread.is_alive():
                self._cancel.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            if thread is not None and not thread.is_alive():
                self._thread = None

    def _checkpoint(self):
        if self._cancel.is_set():
            self._transition('STOPPING', '停止模拟任务，不涉及机械臂')
            self._transition('STOPPED', '模拟计算已停止')
            self._transition('CANCELLED')
            return True
        return False

    def _run(self):
        try:
            self._transition('PREFLIGHT', '纯数学模拟，无硬件安全检查')
            if self._checkpoint():
                return
            self._transition('PLANNED', '合成位姿，不代表机器人轨迹')
            self._transition('APPROVED', '仅模拟数据，无真实运动授权')
            rng = np.random.default_rng(20261116)
            X = _transform([0.2, -0.1, 0.3], [0.04, 0.02, 0.08])
            board = _transform([0.5, 0.2, -0.3], [0.4, -0.1, 0.8])
            samples = []
            for index in range(TARGET_SAMPLES):
                if self._checkpoint():
                    return
                self._transition('MOVING', f'合成姿态 {index + 1}')
                A = _transform(rng.normal(0, 0.55, 3),
                               rng.normal(0, 0.2, 3))
                self._transition('SETTLING', '无真实机械臂')
                self._transition('CAPTURING', '无真实图像')
                C = np.linalg.inv(X) @ np.linalg.inv(A) @ board
                self._transition('VALIDATING', '检查合成矩阵')
                if not np.isfinite(C).all():
                    raise ValueError('合成样本无效')
                samples.append((A, C))
                with self._lock:
                    self._state['valid'] = len(samples)
                self._transition('NEXT')
            if self._checkpoint():
                return
            self._transition('SOLVING')
            holdout = validate_handeye_holdout(samples, EYE_IN_HAND)
            result = solve_handeye(samples, EYE_IN_HAND)
            coverage = rotation_axis_coverage([item[0] for item in samples])
            if self._checkpoint():
                return
            with self._lock:
                self._state['report'] = {
                    'synthetic_only': True, 'samples': len(samples),
                    'holdout': holdout, 'rotation_axis_coverage': coverage,
                    'translation_xyz_m': result['translation_xyz_m'],
                    'rotation_xyzw': result['rotation_xyzw'],
                    'physical_accuracy_verified': False,
                }
            self._transition('COMPLETED' if holdout.get('passed') else 'FAULT',
                             '合成数据验收，不代表真实精度')
        except Exception as exc:
            self._transition('FAULT', f'{type(exc).__name__}: {exc}')
