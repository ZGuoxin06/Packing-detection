# -*- coding: utf-8 -*-

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.calibrate_handeye import (  # noqa: E402
    HandEyeCalibrator,
    save_se3_result,
)
from src.calibration.quality_gate import (  # noqa: E402
    write_block_reason,
    write_block_reason_se3,
)


class QualityGateTests(unittest.TestCase):
    def test_affine_gate_reports_specific_reasons(self):
        self.assertEqual(write_block_reason(0.2, 0.4, 9, 700.0), "")
        self.assertIn("有效点", write_block_reason(0.2, 0.4, 6, 700.0))
        self.assertIn("跨度", write_block_reason(0.2, 0.4, 9, 100.0))
        self.assertIn("平均残差", write_block_reason(2.1, 3.0, 9, 700.0))
        self.assertIn("最大残差", write_block_reason(0.2, 5.1, 9, 700.0))
        self.assertIn("缺失或无效", write_block_reason(float("nan"), 0.4, 9, 700.0))

    def test_se3_gate_reports_specific_reasons(self):
        good = (0.2, 0.4, 0.8, 0.3, 6, True)
        self.assertEqual(write_block_reason_se3(*good), "")
        self.assertIn("内参", write_block_reason_se3(0.2, 0.4, 0.8, 0.3, 6, False))
        self.assertIn("有效样本", write_block_reason_se3(0.2, 0.4, 0.8, 0.3, 2, True))
        self.assertIn("重投影", write_block_reason_se3(1.1, 1.2, 0.8, 0.3, 6, True))
        self.assertIn("平移", write_block_reason_se3(0.2, 0.4, 5.1, 0.3, 6, True))
        self.assertIn("旋转", write_block_reason_se3(0.2, 0.4, 0.8, 2.1, 6, True))


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "handeye_calibration.npy"
        self.matrix = np.array([[0.25, -0.5, 109.0], [-0.75, 0.125, 398.0]])
        self.scale = 0.08931758282139268
        self.calib = HandEyeCalibrator()
        self.calib.transform_matrix = self.matrix.copy()
        self.calib.pixel_to_mm_scale = self.scale

    def tearDown(self):
        self.tmp.cleanup()

    def _load(self):
        return np.load(self.path, allow_pickle=True).item()

    def test_affine_save_preserves_existing_se3(self):
        old_se3 = {"method": "Tsai", "T_cam2arm": np.eye(4).tolist()}
        np.save(self.path, {
            "transform_matrix": self.matrix.tolist(),
            "pixel_to_mm_scale": self.scale,
            "se3": old_se3,
            "meta": {"source": "old"},
        })
        self.calib.save_calibration(str(self.path), meta={"source": "table_planar"})
        data = self._load()
        np.testing.assert_array_equal(np.asarray(data["transform_matrix"]), self.matrix)
        self.assertEqual(data["pixel_to_mm_scale"], self.scale)
        self.assertEqual(data["se3"], old_se3)
        self.assertEqual(data["meta"]["source"], "table_planar")

    def test_se3_save_preserves_affine_and_other_keys(self):
        np.save(self.path, {
            "transform_matrix": self.matrix.tolist(),
            "pixel_to_mm_scale": self.scale,
            "custom": {"keep": True},
            "meta": {"profile": "default", "width": 2592},
        })
        save_se3_result(str(self.path), {
            "method": "Park", "T_cam2arm": np.eye(4),
            "mounting": "eye_to_hand", "arm_frame": "base",
        }, meta={"source": "table_se3"})
        data = self._load()
        np.testing.assert_array_equal(np.asarray(data["transform_matrix"]), self.matrix)
        self.assertEqual(data["pixel_to_mm_scale"], self.scale)
        self.assertEqual(data["custom"], {"keep": True})
        self.assertEqual(data["se3"]["T_cam2arm"], np.eye(4).tolist())
        self.assertEqual(data["se3"]["arm_frame"], "base")
        self.assertEqual(data["meta"], {
            "profile": "default", "width": 2592, "source": "table_se3"})

    def test_nondefault_profile_does_not_touch_root_archive(self):
        self.calib.save_calibration(str(self.path), meta={"source": "table_planar"})
        before = self.path.read_bytes()
        before_mtime = self.path.stat().st_mtime_ns
        other = self.root / "calibration_data" / "handeye" / "cam_b.npy"
        save_se3_result(str(other), {"method": "Tsai"}, meta={"profile": "cam_b"})
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.path.stat().st_mtime_ns, before_mtime)
        self.assertIn("se3", np.load(other, allow_pickle=True).item())

    def test_pure_se3_archive_is_rejected_by_affine_loader(self):
        save_se3_result(str(self.path), {"method": "Tsai"})
        with self.assertRaisesRegex(RuntimeError, "没有可用的平面仿射映射"):
            self.calib.load_calibration(str(self.path))


if __name__ == "__main__":
    unittest.main()
