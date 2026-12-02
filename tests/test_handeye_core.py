# -*- coding: utf-8 -*-
"""handeye_core 无头自测：合成标定板 + 已知手眼关系复原。

不依赖相机、不依赖机械臂，本机即可跑：
    python -m unittest tests.test_handeye_core -v
"""

import math
import sys
import unittest
from pathlib import Path
import tempfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.handeye_core import (  # noqa: E402
    BoardConfig,
    CalibrationSample,
    CameraIntrinsics,
    apply_poses,
    anchor_of,
    create_object_points,
    detect_board,
    euler_to_matrix,
    load_image_folder,
    make_transform,
    matrix_to_euler,
    parse_pose_txt,
    pose_to_transform,
    solve_handeye_se3,
    solve_planar_affine,
    solve_pnp,
)

K = np.array([[820.0, 0.0, 640.0],
              [0.0, 820.0, 512.0],
              [0.0, 0.0, 1.0]], dtype=np.float64)
DIST = np.zeros(5, dtype=np.float64)

# 已知手眼关系（eye-to-hand：相机装在法兰上）
T_CAM2GRIPPER_TRUE = make_transform(
    euler_to_matrix(12.0, -7.0, 95.0, "ZYZ"),
    np.array([35.5, -18.25, 120.0], dtype=np.float64).reshape(3, 1))
T_TARGET2BASE = make_transform(
    euler_to_matrix(0.0, 0.0, 20.0, "ZYZ"),
    np.array([250.0, 30.0, -60.0], dtype=np.float64).reshape(3, 1))

BOARD = BoardConfig(board_type="chessboard", rows=7, columns=9, spacing=10.0, unit="mm")

# 6 组不同的手臂姿态（beta≈180° → 法兰 +Z 朝下指向台面，相机才看得见标定板），
# 保证旋转与平移都有覆盖
GRIPPER_POSES = [
    (240.0, 40.0, 300.0, 5.0, 178.0, 10.0),
    (252.0, 26.0, 292.0, -12.0, 172.0, 35.0),
    (234.0, 55.0, 306.0, 20.0, 185.0, -25.0),
    (258.0, 34.0, 288.0, -30.0, 176.0, 60.0),
    (245.0, 48.0, 312.0, 40.0, 168.0, -55.0),
    (231.0, 22.0, 296.0, 15.0, 192.0, 90.0),
]


def _invert(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3:]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3:] = -R.T @ t
    return out


def _target2cam(pose, seq: str = "ZYZ") -> np.ndarray:
    x, y, z, a, b, c = pose
    _, _, T_gb = pose_to_transform(x, y, z, a, b, c, seq)
    return _invert(T_gb @ T_CAM2GRIPPER_TRUE) @ T_TARGET2BASE


def _synth_sample(idx: int, pose, seq: str = "ZYZ"):
    """由真值反推一行样本：gripper→base 位姿 + 该位姿下标定板的像素点。"""
    x, y, z, a, b, c = pose
    R_gb, t_gb, T_gb = pose_to_transform(x, y, z, a, b, c, seq)
    T_target2cam = _target2cam(pose, seq)
    rvec, _ = cv2.Rodrigues(T_target2cam[:3, :3])
    img_pts, _ = cv2.projectPoints(create_object_points(BOARD), rvec,
                                   T_target2cam[:3, 3:], K, DIST)
    sample = CalibrationSample(idx=idx, image_path=Path(f"synth_{idx}.png"),
                               image_name=f"synth_{idx}.png")
    sample.image_points = img_pts.reshape(-1, 2).astype(np.float32)
    sample.object_points = create_object_points(BOARD)
    sample.anchor_pixel = anchor_of(sample.image_points)
    sample.detect_status = "成功"
    sample.R_gripper2base, sample.t_gripper2base, sample.T_gripper2base = R_gb, t_gb, T_gb
    sample.x, sample.y, sample.z, sample.a_deg, sample.b_deg, sample.c_deg = pose
    sample.pose_status = "已导入"
    sample.R_target2cam = T_target2cam[:3, :3].copy()
    sample.t_target2cam = T_target2cam[:3, 3:].copy()
    sample.T_target2cam = T_target2cam.copy()
    sample.pnp_status = "成功"
    return sample


class TestEuler(unittest.TestCase):
    def test_roundtrip_both_sequences(self):
        for seq in ("ZYZ", "ZYX"):
            for pose in ((10.0, -20.0, 30.0), (0.0, 0.0, 90.0), (170.0, 5.0, -160.0)):
                R = euler_to_matrix(*pose, seq=seq)
                back = matrix_to_euler(R, seq=seq)
                R2 = euler_to_matrix(*back, seq=seq)
                self.assertTrue(np.allclose(R, R2, atol=1e-9),
                                f"{seq} {pose} → {back} 往返不一致")

    def test_zyx_matches_conventional_roll_pitch_yaw(self):
        r, p, y = math.radians(20.0), math.radians(-35.0), math.radians(60.0)
        Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
        Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
        self.assertTrue(np.allclose(euler_to_matrix(20.0, -35.0, 60.0, "ZYX"), Rz @ Ry @ Rx, atol=1e-12))


class TestTransformRoundtrip(unittest.TestCase):
    def test_pose_to_transform_inverse(self):
        for seq in ("ZYZ", "ZYX"):
            for pose in GRIPPER_POSES[:3]:
                R, t, T = pose_to_transform(*pose, seq=seq)
                self.assertTrue(np.allclose(make_transform(R, t), T))
                back = matrix_to_euler(R, seq=seq)
                self.assertTrue(np.allclose(pose_to_transform(*pose[:3], *back, seq=seq)[0],
                                            R, atol=1e-9))


class TestSe3Solver(unittest.TestCase):
    def test_recovers_known_cam2gripper(self):
        samples = [_synth_sample(i, p) for i, p in enumerate(GRIPPER_POSES, start=1)]
        for s in samples:
            solve_pnp(s, CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]))
            self.assertEqual(s.pnp_status, "成功")

        for method in ("Tsai", "Park", "Horaud", "Andreff", "Daniilidis"):
            result = solve_handeye_se3(samples, method, "ZYZ")
            self.assertAlmostEqual(result.T_cam2arm[0, 0], T_CAM2GRIPPER_TRUE[0, 0], places=4)
            err = np.abs(result.T_cam2arm - T_CAM2GRIPPER_TRUE).max()
            self.assertLess(err, 1e-3, f"{method} 复原误差 {err:.3e}")
            self.assertLess(result.mean_reproj_px, 1e-4)
            self.assertLess(result.mean_trans_consistency_mm, 1e-4)

    def test_rejects_when_too_few_valid(self):
        samples = [_synth_sample(i, p) for i, p in enumerate(GRIPPER_POSES[:2], start=1)]
        for s in samples:
            solve_pnp(s, CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]))
        with self.assertRaises(ValueError) as ctx:
            solve_handeye_se3(samples, "Tsai")
        self.assertIn("有效样本", str(ctx.exception))

    def test_disabled_sample_excluded(self):
        samples = [_synth_sample(i, p) for i, p in enumerate(GRIPPER_POSES, start=1)]
        cam = CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
        for s in samples:
            solve_pnp(s, cam)
        samples[0].enabled = False
        result = solve_handeye_se3(samples, "Tsai")
        self.assertEqual(result.n_valid, len(GRIPPER_POSES) - 1)


class TestEyeToHand(unittest.TestCase):
    """相机固定在支架上、工具带着标定板运动。"""

    T_CAM2BASE = make_transform(euler_to_matrix(10.0, 170.0, -25.0, "ZYZ"),
                                np.array([120.0, 40.0, 450.0], dtype=np.float64).reshape(3, 1))
    T_TOOL2TARGET = make_transform(np.eye(3),
                                   np.array([0.0, 0.0, 30.0], dtype=np.float64).reshape(3, 1))
    POSES = [(250.0 + 8 * i, 20.0 + 6 * i, 300.0 - 10 * i,
              5.0 + 4 * i, 178.0 - 3 * i, 10.0 + 7 * i) for i in range(8)]

    def _samples(self):
        cam = CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
        out = []
        for i, pose in enumerate(self.POSES, start=1):
            _, _, T_gb = pose_to_transform(*pose, seq="ZYZ")
            T_t2c = _invert(self.T_CAM2BASE) @ (T_gb @ self.T_TOOL2TARGET)
            rvec, _ = cv2.Rodrigues(T_t2c[:3, :3])
            ip, _ = cv2.projectPoints(create_object_points(BOARD), rvec, T_t2c[:3, 3:], K, DIST)
            s = CalibrationSample(idx=i, image_path=Path(f"e{i}.png"), image_name=f"e{i}.png")
            s.image_points = ip.reshape(-1, 2).astype(np.float32)
            s.object_points = create_object_points(BOARD)
            s.anchor_pixel = anchor_of(s.image_points)
            s.x, s.y, s.z, s.a_deg, s.b_deg, s.c_deg = pose
            R, t, T = pose_to_transform(*pose, seq="ZYZ")
            s.R_gripper2base, s.t_gripper2base, s.T_gripper2base = R, t, T
            s.pose_status = "已导入"
            out.append(s)
            solve_pnp(s, cam)
        return out

    def test_recovers_cam2base(self):
        samples = self._samples()
        for method in ("Tsai", "Park", "Andreff"):
            r = solve_handeye_se3(samples, method, "ZYZ", mounting="eye_to_hand")
            self.assertEqual(r.arm_frame, "base")
            self.assertLess(np.abs(r.T_cam2arm - self.T_CAM2BASE).max(), 1e-3,
                            f"{method} 未复原 T_cam2base")
            self.assertLess(r.mean_trans_consistency_mm, 1e-3)

    def test_wrong_mounting_gives_large_offset(self):
        """选错安装方式必须是「明显解不出来」而不是悄悄给出个错结果。"""
        samples = self._samples()
        wrong = solve_handeye_se3(samples, "Tsai", "ZYZ", mounting="eye_in_hand")
        self.assertEqual(wrong.arm_frame, "gripper")
        self.assertGreater(np.abs(wrong.T_cam2arm - self.T_CAM2BASE).max(), 10.0)
        self.assertGreater(wrong.mean_trans_consistency_mm, 0.05)

    def test_rejects_unknown_mounting(self):
        with self.assertRaises(ValueError):
            solve_handeye_se3(self._samples(), "Tsai", mounting="eye_on_table")


class TestPlanarAffine(unittest.TestCase):
    # 与生产档案同量级的真值：像素 → 机器人 (mm)
    A_TRUE = np.array([[0.0027204, -0.0897007, 109.69194],
                       [-0.0887981, -0.0041104, 398.50724]], dtype=np.float64)

    def _affine_samples(self, n=9):
        """固定相机、工具在等高平面内平移：像素↔(x,y) 严格满足仿射。"""
        samples = []
        for i in range(n):
            u = 420.0 + 220.0 * (i % 3)
            v = 560.0 + 280.0 * (i // 3)
            x, y = self.A_TRUE @ np.array([u, v, 1.0])
            s = CalibrationSample(idx=i + 1, image_path=Path(f"p{i}.png"),
                                  image_name=f"p{i}.png")
            s.anchor_pixel = (u, v)
            s.x, s.y = float(x), float(y)
            s.detect_status = "成功"
            s.pose_status = "已记录"
            samples.append(s)
        return samples

    def test_recovers_affine_from_anchors(self):
        samples = self._affine_samples()
        calib, info = solve_planar_affine(samples)
        self.assertEqual(info["n_points"], 9)
        self.assertLess(np.abs(np.asarray(calib.transform_matrix) - self.A_TRUE).max(), 1e-6)
        self.assertLess(info["mean_err_mm"], 1e-4)
        self.assertGreater(info["span_px"], 500.0)
        self.assertAlmostEqual(info["pixel_to_mm_scale"],
                               float(np.hypot(self.A_TRUE[0, 0], self.A_TRUE[1, 0])), places=5)
        for s in samples:
            self.assertIsNotNone(s.affine_err_mm)
        # 正逆变换闭合
        u, v = samples[4].anchor_pixel
        x, y = calib.pixel_to_robot(u, v)
        self.assertAlmostEqual(x, samples[4].x, places=3)
        self.assertAlmostEqual(y, samples[4].y, places=3)

    def test_disabled_rows_drop_out(self):
        samples = self._affine_samples()
        for s in samples[5:]:
            s.enabled = False
        _, info = solve_planar_affine(samples)
        self.assertEqual(info["n_points"], 5)
        self.assertEqual(info["sample_indices"], [1, 2, 3, 4, 5])

    def test_rows_without_pose_are_skipped(self):
        samples = self._affine_samples()
        samples[2].x = None
        _, info = solve_planar_affine(samples)
        self.assertEqual(info["n_points"], 8)
        self.assertNotIn(3, info["sample_indices"])

    def test_rejects_collinear_points(self):
        samples = []
        for i in range(5):
            s = _synth_sample(i + 1, GRIPPER_POSES[0])
            s.anchor_pixel = (300.0 + 40.0 * i, 400.0)
            s.x, s.y = 100.0 + 4.0 * i, 50.0
            samples.append(s)
        with self.assertRaises(ValueError):
            solve_planar_affine(samples)

    def test_rejects_too_few_rows(self):
        samples = [_synth_sample(i + 1, GRIPPER_POSES[i]) for i in range(2)]
        with self.assertRaises(ValueError) as ctx:
            solve_planar_affine(samples)
        self.assertIn("需 ≥3", str(ctx.exception))


class TestDetection(unittest.TestCase):
    def _draw_board(self, rows=7, cols=9, cell=40):
        """正视图棋盘格：cols 列方格 → cols-1 内角点列。"""
        h, w = rows * cell, cols * cell
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        for r in range(rows):
            for c in range(cols):
                if (r + c) % 2 == 0:
                    continue
                y0, x0 = r * cell, c * cell
                img[y0 + 1:y0 + cell, x0 + 1:x0 + cell] = 0
        cv2.putText(img, " ", (0, 0), cv2.FONT_HERSHEY_SIMPLEX, 0, (255, 255, 255), 1)
        return img

    def test_detects_chessboard_with_correct_pattern_order(self):
        cfg = BoardConfig(board_type="chessboard", rows=7, columns=9, spacing=10.0)
        img = self._draw_board(rows=8, cols=10, cell=40)  # 8×10 方格 → 7×9 内角点
        ok, pts, obj, annotated, msg = detect_board(img, cfg)
        self.assertTrue(ok, msg)
        self.assertEqual(pts.reshape(-1, 2).shape[0], 7 * 9)
        self.assertEqual(obj.shape, (7 * 9, 3))
        self.assertEqual(cfg.pattern, (9, 7), "pattern 必须是 (列, 行)")
        # 物点 x 随列变化，步长 = spacing
        obj2 = obj.reshape(7, 9, 3)
        self.assertAlmostEqual(float(obj2[0, 1, 0] - obj2[0, 0, 0]), 10.0, places=5)
        self.assertAlmostEqual(float(obj2[1, 0, 1] - obj2[0, 0, 1]), 10.0, places=5)
        self.assertIsNotNone(annotated)

    def test_spacing_in_meters_scales_object_points(self):
        mm = create_object_points(BoardConfig(spacing=10.0, unit="mm"))
        m = create_object_points(BoardConfig(spacing=0.01, unit="m"))
        self.assertTrue(np.allclose(mm, m))

    def test_asymmetric_circle_grid_layout(self):
        cfg = BoardConfig(board_type="circle_grid", circle_grid_type="asymmetric",
                          rows=4, columns=5, spacing=10.0)
        obj = create_object_points(cfg).reshape(4, 5, 3)
        self.assertAlmostEqual(float(obj[0, 1, 0]), 20.0)
        self.assertAlmostEqual(float(obj[1, 0, 0]), 10.0)


class TestPnPGuard(unittest.TestCase):
    def test_zero_intrinsics_raise_instead_of_silent_default(self):
        s = _synth_sample(1, GRIPPER_POSES[0])
        with self.assertRaises(ValueError) as ctx:
            solve_pnp(s, CameraIntrinsics())
        self.assertIn("相机内参未填写", str(ctx.exception))

    def test_behind_camera_input_never_yields_fake_success(self):
        """像素由相机后方投影构造时，不允许出现「状态成功 + 深度为负」。"""
        s = _synth_sample(1, GRIPPER_POSES[0])
        Tt2c = _target2cam(GRIPPER_POSES[0])
        R_flip = Tt2c[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        rvec, _ = cv2.Rodrigues(R_flip)
        pts, _ = cv2.projectPoints(s.object_points, rvec, -Tt2c[:3, 3:], K, DIST)
        s.image_points = pts.reshape(-1, 2).astype(np.float32)
        cam = CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
        solve_pnp(s, cam)
        if s.pnp_status == "成功":
            self.assertGreater(s.t_target2cam.reshape(3)[2], 0.0,
                               "状态成功却给出板在相机后方的解，镜像歧义漏判")
        else:
            self.assertIn("镜像解", s.message)

    def test_pnp_recovers_depth(self):
        s = _synth_sample(1, GRIPPER_POSES[0])
        cam = CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
        solve_pnp(s, cam)
        self.assertLess(s.reproj_err_px, 1e-4)
        true_t = _target2cam(GRIPPER_POSES[0])[:3, 3].reshape(3)
        self.assertGreater(s.t_target2cam.reshape(3)[2], 0.0)
        self.assertLess(np.abs(s.t_target2cam.reshape(3) - true_t).max(), 1e-4)
        self.assertLess(np.abs(s.R_target2cam - _target2cam(GRIPPER_POSES[0])[:3, :3]).max(), 1e-6)


class TestLoaders(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        img = np.full((60, 60, 3), 128, dtype=np.uint8)
        # 打乱写入顺序，验证自然序排序而不是字典序
        for name in ("10.png", "2.png", "1.png", "images.txt", "note.md"):
            (self.root / name).write_bytes(b"x")
        (self.root / "1.png").write_bytes(cv2.imencode(".png", img)[1].tobytes())
        (self.root / "2.png").write_bytes(cv2.imencode(".png", img)[1].tobytes())
        (self.root / "10.png").write_bytes(cv2.imencode(".png", img)[1].tobytes())

    def tearDown(self):
        self.tmp.cleanup()

    def test_natural_order_and_extension_filter(self):
        samples, notes = load_image_folder(self.root)
        self.assertEqual([s.image_name for s in samples], ["1.png", "2.png", "10.png"])
        self.assertEqual([s.idx for s in samples], [1, 2, 3])
        self.assertTrue(any("非图片文件" in n for n in notes))

    def test_empty_folder_raises(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            load_image_folder(empty)

    def test_three_txt_formats(self):
        cases = {
            "bare.txt": "240 40 300 175 5 10\n250 25 290 170 -8 -15\n",
            "location.txt": ("Location.New(240,40,300,175,5,10,0)\n"
                             "Location.New(250,25,290,170,-8,-15,0)\n"),
            "comment.txt": ("# 手眼标定位姿\n"
                            "// 第二行注释\n"
                            "240, 40, 300, 175, 5, 10\n"
                            "\n250; 25; 290; 170; -8; -15\n"),
            "named.txt": ("1.png, 240 40 300 175 5 10\n"
                          "2.png 250 25 290 170 -8 -15\n"),
        }
        for name, text in cases.items():
            path = self.root / name
            path.write_text(text, encoding="utf-8")
            entries = parse_pose_txt(path)
            self.assertEqual(len(entries), 2, name)
            self.assertAlmostEqual(entries[0].values[0], 240.0, msg=name)
            self.assertAlmostEqual(entries[1].values[5], -15.0, msg=name)

    def test_named_txt_pairs_by_stem_not_order(self):
        path = self.root / "shuffled.txt"
        path.write_text("10 240 40 300 175 5 10\n"
                        "1 250 25 290 170 -8 -15\n"
                        "2 235 55 295 165 12 30\n", encoding="utf-8")
        # 名称是纯数字 → 匹配 stem
        samples = [CalibrationSample(idx=i + 1, image_path=self.root / f"{n}.png",
                                     image_name=f"{n}.png") for i, n in enumerate((1, 2, 10))]
        entries = parse_pose_txt(path)
        matched, notes = apply_poses(samples, entries)
        self.assertEqual(matched, 3)
        self.assertAlmostEqual(samples[0].x, 250.0, msg="1.png 应对应第 2 行")
        self.assertAlmostEqual(samples[1].x, 235.0, msg="2.png 应对应第 3 行")
        self.assertAlmostEqual(samples[2].x, 240.0, msg="10.png 应对应第 1 行")

    def test_bare_seven_numbers_use_first_as_index(self):
        path = self.root / "idx7.txt"
        path.write_text("3 240 40 300 175 5 10\n"
                        "1 250 25 290 170 -8 -15\n"
                        "2 235 55 295 165 12 30\n", encoding="utf-8")
        samples = [CalibrationSample(idx=i + 1, image_path=self.root / f"{n}.png",
                                     image_name=f"{n}.png") for i, n in enumerate((1, 2, 3))]
        entries = parse_pose_txt(path)
        self.assertEqual([e.key for e in entries], ["3", "1", "2"])
        matched, _ = apply_poses(samples, entries)
        self.assertEqual(matched, 3)
        self.assertAlmostEqual(samples[0].x, 250.0)
        self.assertAlmostEqual(samples[2].x, 240.0)

    def test_location_new_extra_args_still_take_first_six(self):
        path = self.root / "loc7.txt"
        path.write_text("Location.New(240,40,300,175,5,10,88)\n"
                        "Location.New(250,25,290,170,-8,-15,12)\n"
                        "Location.New(235,55,295,165,12,30,0)\n", encoding="utf-8")
        samples = [CalibrationSample(idx=i + 1, image_path=self.root / f"{i}.png",
                                     image_name=f"{i}.png") for i in range(3)]
        entries = parse_pose_txt(path)
        self.assertTrue(all(e.key is None for e in entries))
        matched, notes = apply_poses(samples, entries)
        self.assertEqual(matched, 3)
        self.assertAlmostEqual(entries[0].values[5], 10.0)

    def test_ambiguous_number_count_raises(self):
        path = self.root / "eight.txt"
        path.write_text("240 40 300 175 5 10 20 30\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            parse_pose_txt(path)
        self.assertIn("无法判断", str(ctx.exception))

    def test_positional_fallback_warns(self):
        path = self.root / "pos.txt"
        path.write_text("240 40 300 175 5 10\n250 25 290 170 -8 -15\n235 55 295 165 12 30\n",
                        encoding="utf-8")
        samples, _ = load_image_folder(self.root)
        matched, notes = apply_poses(samples, parse_pose_txt(path))
        self.assertEqual(matched, 3)
        self.assertTrue(any("按顺序配对" in n for n in notes), notes)

    def test_count_mismatch_without_names_raises(self):
        path = self.root / "short.txt"
        path.write_text("240 40 300 175 5 10\n", encoding="utf-8")
        samples, _ = load_image_folder(self.root)
        with self.assertRaises(ValueError) as ctx:
            apply_poses(samples, parse_pose_txt(path))
        self.assertIn("不一致", str(ctx.exception))

    def test_all_names_unmatched_raises(self):
        path = self.root / "wrong.txt"
        path.write_text("ghost.png 240 40 300 175 5 10\n", encoding="utf-8")
        samples, _ = load_image_folder(self.root)
        with self.assertRaises(ValueError) as ctx:
            apply_poses(samples, parse_pose_txt(path))
        self.assertIn("不匹配", str(ctx.exception))

    def test_bad_line_reports_line_number(self):
        path = self.root / "bad.txt"
        path.write_text("240 40 300 175 5 10\n250 25 290 170 -8\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            parse_pose_txt(path)
        self.assertIn("第 2 行", str(ctx.exception))


class TestRowsExport(unittest.TestCase):
    def test_samples_to_rows_shape(self):
        from src.calibration.handeye_core import samples_to_rows
        s = _synth_sample(1, GRIPPER_POSES[0])
        s.affine_err_mm = 0.42
        row = samples_to_rows([s])[0]
        self.assertEqual(len(row), 13, "13 个数据列 + 1 个启用列 = 14")
        self.assertEqual(row[0], 1)
        self.assertAlmostEqual(row[-1], 0.42, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
