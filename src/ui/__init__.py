# -*- coding: utf-8 -*-
"""UI 包：GeYolo 视觉采集、标定与训练工作台。"""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)


def run(start_ai_labeling=False):
    from PyQt5.QtCore import QTimer
    from src.ui import theme
    from src.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    win = MainWindow()
    win.show()
    if start_ai_labeling:
        index = win.tabs.indexOf(win.xanylabel_tab)
        if index >= 0:
            win.tabs.setCurrentIndex(index)
        QTimer.singleShot(0, win.xanylabel_tab.start_xanylabeling)
    return app.exec_()