# -*- coding: utf-8 -*-
"""电脑摄像头驱动的无硬件测试。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.cameras.camera_webcam import WebcamCamera, probe_webcams


class FakeCapture:
    def __init__(self, index=0, opened=True, readable=True,
                 shape=(48, 64, 3)):
        self.index = index
        self.opened = opened
        self.readable = readable
        self.shape = shape
        self.released = 0
        self.sets = []
        self.frame = np.full(shape, 7, dtype=np.uint8)

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.readable:
            return False, None
        return True, self.frame.copy()

    def set(self, prop, value):
        self.sets.append((prop, value))
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FOURCC:
            return cv2.VideoWriter_fourcc(*"MJPG")
        return 0

    def release(self):
        self.released += 1


class WebcamCameraTests(unittest.TestCase):
    def test_constructor_does_not_open_hardware(self):
        with patch("src.cameras.camera_webcam.cv2.VideoCapture") as factory:
            cam = WebcamCamera(device_index=2)
        factory.assert_not_called()
        self.assertFalse(cam.connected)
        self.assertIsNone(cam.get_frame())

    def test_connect_reads_frame_is_idempotent_and_disconnect(self):
        capture = FakeCapture(index=0)
        with patch("src.cameras.camera_webcam.cv2.VideoCapture",
                   return_value=capture) as factory:
            cam = WebcamCamera(device_index=0, width=640, height=480)
            self.assertTrue(cam.connect())
            self.assertTrue(cam.connected)
            self.assertEqual((cam.width, cam.height), (64, 48))
            self.assertTrue(np.array_equal(cam.get_frame(), capture.frame))
            self.assertTrue(cam.connect())
            factory.assert_called_once()
            cam.disconnect()
            self.assertFalse(cam.connected)
            cam.disconnect()
        self.assertEqual(capture.released, 1)

    def test_failed_open_and_failed_read_are_safe(self):
        first = FakeCapture(opened=False)
        second = FakeCapture(opened=False)
        with patch("src.cameras.camera_webcam.cv2.VideoCapture",
                   side_effect=[first, second]):
            cam = WebcamCamera(device_index=0)
            self.assertFalse(cam.connect())
            self.assertFalse(cam.connected)
        self.assertEqual(first.released, 1)
        self.assertEqual(second.released, 1)

        unreadable = FakeCapture(readable=False)
        with patch("src.cameras.camera_webcam.cv2.VideoCapture",
                   return_value=unreadable):
            cam = WebcamCamera(device_index=0)
            self.assertFalse(cam.connect())
        self.assertFalse(cam.connected)

    def test_probe_returns_only_readable_indices_and_releases(self):
        captures = {
            0: FakeCapture(0, opened=True, readable=True),
            1: FakeCapture(1, opened=False),
            2: FakeCapture(2, opened=True, readable=True),
            3: FakeCapture(3, opened=True, readable=False),
        }
        with patch("src.cameras.camera_webcam.cv2.VideoCapture",
                   side_effect=lambda index, *_args: captures[index]):
            found = probe_webcams(max_index=3)
        self.assertEqual([item[0] for item in found], [0, 2])
        self.assertEqual(found[0][1:], (64, 48))
        self.assertTrue(all(item.released == 1 for item in captures.values()))


if __name__ == "__main__":
    unittest.main()
