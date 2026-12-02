"""公共 API 收口回归：确保抓取/执行模块不再从包级导出。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import src.robot as robot
import src.system as system


class PublicApiTests(unittest.TestCase):
    def test_system_exports_only_detection_pipeline(self):
        self.assertEqual(
            set(system.__all__),
            {"DetectionWorker", "DetectionSnapshot", "LatestResultBuffer"},
        )
        for name in ("TCPServer", "TaskProtocol", "TaskManager", "TaskConfig", "TaskState"):
            with self.assertRaises(AttributeError):
                getattr(system, name)

    def test_robot_exports_keep_open_api_without_grasp_planner(self):
        self.assertIn("create_robot", robot.__all__)
        self.assertIn("RobotArmBase", robot.__all__)
        self.assertIn("PallasController", robot.__all__)
        with self.assertRaises(AttributeError):
            getattr(robot, "GraspPlanner")

    def test_config_has_no_grasp_or_placement_constants(self):
        self.assertFalse(hasattr(config, "GRASP_HEIGHT_OFFSET"))
        self.assertFalse(hasattr(config, "PLACE_ZONES"))

    def test_removed_execution_modules_are_absent(self):
        root = Path(__file__).resolve().parents[1]
        for relative in (
            "src/system/task_manager.py",
            "src/system/tcp_server.py",
            "src/robot/planner.py",
            "src/calibration/calibrate_depth.py",
            "tools/scan_ports.py",
            "tools/scan_subnet.py",
            "tools/probe_robot_ports.py",
        ):
            self.assertFalse((root / relative).exists(), relative)


if __name__ == "__main__":
    unittest.main()
