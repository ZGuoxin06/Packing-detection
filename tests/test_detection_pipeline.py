# -*- coding: utf-8 -*-
import time
import unittest

from src.system.detection_worker import (
    DetectionSnapshot,
    DetectionWorker,
    LatestResultBuffer,
)


class LatestResultBufferTests(unittest.TestCase):
    def test_rejects_stale_and_waits_for_new_sequence(self):
        buffer = LatestResultBuffer()
        stale = DetectionSnapshot(1, time.monotonic() - 2.0, {}, None, 1.0, 1.0)
        buffer.write(stale)
        self.assertIsNone(buffer.read(max_age=0.1))

        fresh = DetectionSnapshot(2, time.monotonic(), {"objects": []}, None, 1.0, 1.0)
        buffer.write(fresh)
        self.assertIs(buffer.read(after_sequence=1), fresh)
        self.assertIsNone(buffer.read(after_sequence=2))

    def test_worker_publishes_results_and_stops(self):
        calls = []

        def process():
            calls.append(time.monotonic())
            return {"result": {"objects": []}, "frame": "frame"}

        buffer = LatestResultBuffer()
        worker = DetectionWorker(process, buffer, target_fps=20, log_interval=60)
        worker.start()
        result = buffer.read(timeout=1.0)
        worker.stop()

        self.assertIsNotNone(result)
        self.assertEqual(result.frame, "frame")
        self.assertFalse(worker.running)
        self.assertGreaterEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
