# -*- coding: utf-8 -*-
"""X-AnyLabeling 原生窗口嵌入的无硬件测试。"""

import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PyQt5.QtWidgets import QApplication

from src.ui import native_embed
from src.ui.xanylabel_tab import XAnyLabelTab


class MemorySettings:
    def value(self, key, default=None, **_kwargs):
        values = {"embed": True}
        return values.get(key, default)

    def setValue(self, _key, _value):
        return None


class NativeEmbedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_invalid_handles_fail_safely(self):
        ok, error = native_embed.embed(0, 0)
        self.assertFalse(ok)
        self.assertTrue(error)
        self.assertFalse(native_embed.resize(0, 100, 100))
        self.assertFalse(native_embed.detach(0))
        self.assertFalse(native_embed.close(0))
        self.assertEqual(native_embed.find_main_window(2_147_483_647), 0)

    def test_ai_tab_embeds_and_detaches_native_window(self):
        with patch("src.ui.xanylabel_tab.QSettings",
                   return_value=MemorySettings()):
            tab = XAnyLabelTab()
        try:
            tab._proc = MagicMock()
            tab._proc.pid = 12345
            tab._proc.poll.return_value = None
            tab._embed_waiting = True
            tab._embed_deadline = time.monotonic() + 10
            with patch("src.ui.native_embed.find_main_window",
                       return_value=98765), \
                    patch("src.ui.native_embed.embed",
                          return_value=(True, "")), \
                    patch("src.ui.native_embed.is_alive",
                          return_value=True), \
                    patch("src.ui.native_embed.resize",
                          return_value=True):
                tab._try_embed()
                self.assertEqual(tab._embed_hwnd, 98765)
                self.assertTrue(tab.btn_detach.isEnabled())
                self.assertIs(tab.embed_stack.currentWidget(), tab.embed_host)
                self.assertTrue(tab.launch_box.isHidden())

                with patch("src.ui.native_embed.detach") as detach:
                    tab._detach_embedded()
                    detach.assert_called_once_with(98765)
                self.assertEqual(tab._embed_hwnd, 0)
                self.assertFalse(tab.btn_detach.isEnabled())
                self.assertFalse(tab.launch_box.isHidden())
        finally:
            tab.shutdown()
            tab.close()

    def test_embed_timeout_keeps_external_window(self):
        with patch("src.ui.xanylabel_tab.QSettings",
                   return_value=MemorySettings()):
            tab = XAnyLabelTab()
        try:
            tab._proc = MagicMock()
            tab._proc.pid = 12345
            tab._proc.poll.return_value = None
            tab._embed_waiting = True
            tab._embed_deadline = time.monotonic() - 1
            with patch("src.ui.native_embed.find_main_window") as find:
                tab._try_embed()
                find.assert_not_called()
            self.assertIn("独立窗口", tab.embed_placeholder.text())
            self.assertEqual(tab._embed_hwnd, 0)
        finally:
            tab.shutdown()
            tab.close()

    def test_shutdown_detaches_embedded_window(self):
        with patch("src.ui.xanylabel_tab.QSettings",
                   return_value=MemorySettings()):
            tab = XAnyLabelTab()
        try:
            tab._embed_hwnd = 54321
            with patch("src.ui.native_embed.detach") as detach:
                tab.shutdown()
                detach.assert_called_once_with(54321)
        finally:
            tab.close()


if __name__ == "__main__":
    unittest.main()
