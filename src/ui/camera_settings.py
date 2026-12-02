# -*- coding: utf-8 -*-
"""全局相机曝光/增益设置，供相机预览、标定、验证等页共享。"""

_exposure_us = 50000.0
_gain_db = 0.0


def get_exposure_gain():
    return _exposure_us, _gain_db


def set_exposure_gain(exposure_us, gain_db):
    global _exposure_us, _gain_db
    _exposure_us = float(exposure_us)
    _gain_db = float(gain_db)