# -*- coding: utf-8 -*-
"""GeYolo 蓝白主题。"""

from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication

COLORS = {
    "bg": "#eef4fc",
    "panel": "#ffffff",
    "soft": "#f7faff",
    "ink": "#0f1f3a",
    "muted": "#5e718d",
    "line": "#dfe8f5",
    "line_strong": "#c9d8ee",
    "blue": "#2563eb",
    "blue_dark": "#1d4ed8",
    "sky": "#0ea5e9",
    "success": "#16a34a",
    "warn": "#d97706",
    "danger": "#dc2626",
}

_STYLESHEET = f"""
QMainWindow, QDialog {{
    background: {COLORS['bg']};
}}
QWidget {{
    color: {COLORS['ink']};
    selection-background-color: {COLORS['blue']};
    selection-color: #ffffff;
}}
QTabWidget::pane {{
    top: -1px;
    border: 1px solid {COLORS['line']};
    border-radius: 10px;
    background: {COLORS['panel']};
}}
QTabBar::tab {{
    min-height: 26px;
    margin-right: 3px;
    padding: 7px 15px;
    border: 1px solid {COLORS['line']};
    border-bottom: 0;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    color: #3d5073;
    background: #e9f1fc;
}}
QTabBar::tab:hover {{
    color: {COLORS['blue_dark']};
    background: #f3f8ff;
}}
QTabBar::tab:selected {{
    color: #ffffff;
    border-color: {COLORS['blue']};
    background: {COLORS['blue']};
    font-weight: 600;
}}
QGroupBox {{
    margin-top: 14px;
    padding: 16px 12px 12px;
    border: 1px solid {COLORS['line']};
    border-radius: 10px;
    background: {COLORS['panel']};
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: {COLORS['blue_dark']};
    background: {COLORS['panel']};
}}
QPushButton {{
    min-height: 20px;
    padding: 6px 13px;
    border: 1px solid {COLORS['line_strong']};
    border-radius: 7px;
    color: #24466f;
    background: {COLORS['soft']};
}}
QPushButton:hover {{
    color: {COLORS['blue_dark']};
    border-color: #a9c6f8;
    background: #edf5ff;
}}
QPushButton:pressed {{
    background: #dceaff;
}}
QPushButton:disabled {{
    color: #9aa9bd;
    border-color: #e4ebf5;
    background: #f4f7fb;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    min-height: 20px;
    padding: 5px 8px;
    border: 1px solid {COLORS['line']};
    border-radius: 7px;
    color: {COLORS['ink']};
    background: {COLORS['soft']};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: #9dbff7;
    background: #ffffff;
}}
QComboBox::drop-down {{
    width: 22px;
    border: 0;
}}
QComboBox QAbstractItemView {{
    border: 1px solid {COLORS['line']};
    color: {COLORS['ink']};
    background: #ffffff;
    selection-color: #ffffff;
    selection-background-color: {COLORS['blue']};
}}
QTextEdit, QPlainTextEdit, QListWidget, QTableWidget, QTreeWidget {{
    border: 1px solid {COLORS['line']};
    border-radius: 8px;
    color: #24385c;
    background: #ffffff;
}}
QCheckBox, QRadioButton {{
    spacing: 6px;
    color: #334a6d;
}}
QSlider::groove:horizontal {{
    height: 5px;
    border-radius: 3px;
    background: #dfe8f5;
}}
QSlider::sub-page:horizontal {{
    border-radius: 3px;
    background: {COLORS['blue']};
}}
QSlider::handle:horizontal {{
    width: 15px;
    margin: -5px 0;
    border-radius: 7px;
    background: #ffffff;
    border: 2px solid {COLORS['blue']};
}}
QScrollBar:vertical {{
    width: 10px;
    margin: 2px;
    border: 0;
    background: transparent;
}}
QScrollBar::handle:vertical {{
    min-height: 28px;
    border-radius: 5px;
    background: #b9cdf0;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar:horizontal {{
    height: 10px;
    margin: 2px;
    border: 0;
    background: transparent;
}}
QScrollBar::handle:horizontal {{
    min-width: 28px;
    border-radius: 5px;
    background: #b9cdf0;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}
QSplitter::handle {{
    background: transparent;
}}
QSplitter::handle:horizontal {{
    width: 10px;
}}
QStatusBar {{
    color: {COLORS['muted']};
    background: {COLORS['bg']};
}}
QToolTip {{
    padding: 5px 7px;
    border: 1px solid {COLORS['line_strong']};
    border-radius: 5px;
    color: {COLORS['ink']};
    background: #ffffff;
}}
"""


def build_stylesheet():
    return _STYLESHEET


def apply(app=None):
    app = app or QApplication.instance()
    if app is None:
        return
    app.setStyle("Fusion")
    font = QFont("Microsoft YaHei UI", 10)
    font.setPointSizeF(10.5)
    app.setFont(font)
    app.setStyleSheet(_STYLESHEET)
