# -*- coding: utf-8 -*-
"""
海康工业相机驱动
================
用途: 采集500万像素工业相机图像，用于YOLO检测、颜色识别、尺寸测量
设备: 海康 MV-CE050-30UC (USB3.0工业相机)
依赖: 对应平台的官方海康 MVS SDK 与运行库

比赛角色:
    - 任务一: Vision Studio使用此相机做2D识别（官方要求）
    - 任务二: 此相机做YOLO检测，识别物体类别/颜色
    - 任务三: 此相机做图案识别（贴纸检测）

使用方式:
    from src.cameras import HikVisionCamera
    cam = HikVisionCamera(device_index=0)
    cam.connect()
    frame = cam.get_frame()  # 返回 BGR numpy数组
    cam.disconnect()

SDK路径配置（本模块负责注入，其他模块 import 本包即可使用 SDK 结构体）:
    Windows: 随包 MVS 目录或本机 MVS 安装目录
    Linux: GETYOLO_MVS_PYTHON / GETYOLO_MVS_LIB 指向官方 Linux SDK

注意:
    - Windows Python 3.8+ 使用 os.add_dll_directory() 加载 DLL
    - Linux 只加载官方 .so，不调用 Windows DLL 接口
    - 色彩: BayerGR8 转 BGR（OpenCV 的 Bayer 命名与海康制造商命名【行序相反】，见 get_frame）
"""

import sys
import os
import time
import ctypes
import numpy as np
import cv2
from ctypes import *

from .camera_base import Camera2DBase

# ============ 配置路径 ============
def _app_root():
    """打包(exe)后返回 exe 所在目录，开发时返回项目根目录。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


_BUNDLED_MVS = os.path.join(_app_root(), "MVS")
_MVS_LOAD_ERROR = ""

if os.name == "nt":
    _LOCAL_SDK = os.path.join(_BUNDLED_MVS, "MvImport")
    _LOCAL_DLL = os.path.join(_BUNDLED_MVS, "Runtime", "Win64_x64")
    _sdk_candidates = (
        os.environ.get("GETYOLO_MVS_PYTHON", ""),
        _LOCAL_SDK,
        r"D:\MVS\Development\Samples\Python\MvImport",
        r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport",
        r"C:\Program Files\MVS\Development\Samples\Python\MvImport",
    )
    MVS_SDK_PATH = next(
        (path for path in _sdk_candidates if path and os.path.isdir(path)),
        r"D:\MVS\Development\Samples\Python\MvImport",
    )
    _dll_candidates = (
        os.environ.get("GETYOLO_MVS_LIB", ""),
        _LOCAL_DLL,
        r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64",
        r"C:\Program Files\Common Files\MVS\Runtime\Win64_x64",
        r"C:\Program Files (x86)\MVS\Runtime\Win64_x64",
        r"C:\Program Files\MVS\Runtime\Win64_x64",
        r"D:\MVS\Runtime\Win64_x64",
        r"D:\MVS\Development\Bin\win64",
    )
    MVS_DLL_PATH = next(
        (path for path in _dll_candidates
         if path and os.path.isfile(os.path.join(path, "MvCameraControl.dll"))),
        next((path for path in _dll_candidates if path and os.path.isdir(path)),
             r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64"),
    )
    if os.path.isdir(MVS_DLL_PATH):
        os.add_dll_directory(MVS_DLL_PATH)
        os.environ["PATH"] = MVS_DLL_PATH + os.pathsep + os.environ.get("PATH", "")
else:
    MVS_SDK_PATH = os.environ.get(
        "GETYOLO_MVS_PYTHON", "/opt/MVS/Samples/64/Python/MvImport")
    MVS_DLL_PATH = os.environ.get("GETYOLO_MVS_LIB", "/opt/MVS/lib/64")
    if os.path.isdir(MVS_DLL_PATH):
        os.environ["LD_LIBRARY_PATH"] = (
            MVS_DLL_PATH + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
        _library = os.path.join(MVS_DLL_PATH, "libMvCameraControl.so")
        if os.path.isfile(_library):
            try:
                ctypes.CDLL(_library, mode=getattr(os, "RTLD_GLOBAL", 0))
            except OSError as exc:
                _MVS_LOAD_ERROR = str(exc)

if os.path.isdir(MVS_SDK_PATH) and MVS_SDK_PATH not in sys.path:
    sys.path.insert(0, MVS_SDK_PATH)


# ============ 导入SDK ============
SDK_IMPORT_ERROR = ""
try:
    from MvCameraControl_class import *
    from CameraParams_const import *
    from CameraParams_header import *
    from MvErrorDefine_const import *
    from PixelType_header import *
    MVSDK_AVAILABLE = True
except (ImportError, OSError) as e:
    SDK_IMPORT_ERROR = str(e)
    print(f"海康SDK导入失败: {e}")
    print(f"请检查路径: {MVS_SDK_PATH}")
    MVSDK_AVAILABLE = False


def sdk_status():
    """返回海康 MVS 加载状态，不访问相机硬件。"""
    dll_exists = bool(
        os.name != "nt"
        or os.path.isfile(os.path.join(MVS_DLL_PATH, "MvCameraControl.dll")))
    return {
        "available": bool(MVSDK_AVAILABLE),
        "sdk_path": MVS_SDK_PATH,
        "dll_path": MVS_DLL_PATH,
        "dll_exists": dll_exists,
        "error": SDK_IMPORT_ERROR,
    }


class HikVisionCamera(Camera2DBase):
    """海康工业相机封装"""
    
    def __init__(self, device_index=0, width=None, height=None, color_boost=1.0):
        """
        初始化相机

        Args:
            device_index: 设备索引（多相机时选择第几个）
            width: 期望图像宽度（None则使用相机当前值）
            height: 期望图像高度（None则使用相机当前值）
            color_boost: 主机侧饱和度增强系数（1.0=关闭）。本机型输出 BayerGR8
                原始流，OpenCV 裸插值无 MVS 客户端 ISP 的色彩校正，颜色偏淡
                发白；1.3~1.5 可恢复与 MVS 预览接近的观感。训练采集与推理
                检测必须用同一值（颜色分布一致）。
        """
        self.device_index = device_index
        self.cam = MvCamera() if MVSDK_AVAILABLE else None
        self.connected = False
        self.payload_size = 0
        self.data_buf = None
        self.width = width or 0
        self.height = height or 0
        self.pixel_format = 0
        self.color_boost = float(color_boost)
        
    def connect(self):
        """连接相机"""
        if self.cam is None:
            if os.name == "nt":
                print("海康SDK不可用：缺少 MvCameraControl.dll，请重装 MVS 运行库")
            else:
                detail = f"：{_MVS_LOAD_ERROR}" if _MVS_LOAD_ERROR else ""
                print("海康 Linux SDK 不可用，请安装官方 MVS 并设置 "
                      "GETYOLO_MVS_PYTHON / GETYOLO_MVS_LIB" + detail)
            return False
        # 1. 枚举设备
        deviceList = MV_CC_DEVICE_INFO_LIST()
        tlayerType = MV_GIGE_DEVICE | MV_USB_DEVICE
        
        ret = MvCamera.MV_CC_EnumDevices(tlayerType, deviceList)
        if ret != 0:
            print(f"枚举设备失败: 0x{ret:08x}")
            return False
        
        if deviceList.nDeviceNum == 0:
            print("未找到相机设备")
            print("请检查:")
            print("  1. 海康相机USB已连接")
            print("  2. MVS客户端能正常预览")
            return False
        
        print(f"找到 {deviceList.nDeviceNum} 个设备:")
        
        for i in range(deviceList.nDeviceNum):
            mvcc_dev_info = cast(deviceList.pDeviceInfo[i], 
                                POINTER(MV_CC_DEVICE_INFO)).contents
            
            if mvcc_dev_info.nTLayerType == MV_USB_DEVICE:
                strModelName = ""
                for per in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chModelName:
                    if per == 0:
                        break
                    strModelName += chr(per)
                print(f"  [{i}] USB3.0: {strModelName}")
            elif mvcc_dev_info.nTLayerType == MV_GIGE_DEVICE:
                strModelName = ""
                for per in mvcc_dev_info.SpecialInfo.stGigEInfo.chModelName:
                    if per == 0:
                        break
                    strModelName += chr(per)
                print(f"  [{i}] GigE: {strModelName}")
        
        if self.device_index >= deviceList.nDeviceNum:
            print(f"设备索引 {self.device_index} 超出范围")
            return False
        
        # 2. 创建句柄
        stDeviceList = cast(deviceList.pDeviceInfo[self.device_index], 
                           POINTER(MV_CC_DEVICE_INFO)).contents
        
        ret = self.cam.MV_CC_CreateHandle(stDeviceList)
        if ret != 0:
            print(f"创建句柄失败: 0x{ret:08x}")
            return False
        
        # 3. 打开设备
        ret = self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            print(f"打开设备失败: 0x{ret:08x}")
            return False
        
        # 4. 设置触发模式为off（连续采集）
        ret = self.cam.MV_CC_SetEnumValue("TriggerMode", 0)  # MV_TRIGGER_MODE_OFF
        if ret != 0:
            print(f"设置触发模式失败: 0x{ret:08x}")

        # 4.5 如果指定了分辨率，设置Width/Height（必须在获取PayloadSize之前）
        if self.width > 0:
            ret = self.cam.MV_CC_SetIntValue("Width", self.width)
            if ret != 0:
                print(f"设置Width={self.width}失败: 0x{ret:08x}")
        if self.height > 0:
            ret = self.cam.MV_CC_SetIntValue("Height", self.height)
            if ret != 0:
                print(f"设置Height={self.height}失败: 0x{ret:08x}")

        # 5. 获取PayloadSize
        stParam = MVCC_INTVALUE()
        memset(byref(stParam), 0, sizeof(MVCC_INTVALUE))
        ret = self.cam.MV_CC_GetIntValue("PayloadSize", stParam)
        if ret != 0:
            print(f"获取PayloadSize失败: 0x{ret:08x}")
            return False
        
        self.payload_size = stParam.nCurValue
        self.data_buf = (c_ubyte * self.payload_size)()
        
        # 6. 获取图像尺寸
        stWidth = MVCC_INTVALUE()
        memset(byref(stWidth), 0, sizeof(MVCC_INTVALUE))
        self.cam.MV_CC_GetIntValue("Width", stWidth)
        self.width = stWidth.nCurValue
        
        stHeight = MVCC_INTVALUE()
        memset(byref(stHeight), 0, sizeof(MVCC_INTVALUE))
        self.cam.MV_CC_GetIntValue("Height", stHeight)
        self.height = stHeight.nCurValue
        
        # 7. 获取像素格式
        stPixelFormat = MVCC_ENUMVALUE()
        memset(byref(stPixelFormat), 0, sizeof(MVCC_ENUMVALUE))
        self.cam.MV_CC_GetEnumValue("PixelFormat", stPixelFormat)
        self.pixel_format = stPixelFormat.nCurValue
        
        # 7.5 连续采集模式（海康默认可能为单帧，会导致只出一帧）
        self.cam.MV_CC_SetEnumValue("AcquisitionMode", 2)  # MV_ACQ_MODE_CONTINUOUS

        # 8. 开始取流
        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            print(f"开始取流失败: 0x{ret:08x}")
            return False
        
        self.connected = True
        print(f"[OK] 海康相机已连接: {self.width}x{self.height}, PayloadSize={self.payload_size}")
        return True
    
    def ensure_color(self):
        """确保相机输出彩色(BayerGR8)，否则取到的帧是灰度。

        改像素格式会改变 PayloadSize，必须同步重建接收缓冲；
        这些动作只能在驱动内部做，故由本方法承担（原先散在 src/data/collect.py）。

        Returns:
            bool: 已处于彩色或切换成功；SDK 不可用/未连接/切换失败为 False
        """
        if self.cam is None:
            print("[相机] 海康SDK不可用，跳过色彩模式检查")
            return False

        stEnum = MVCC_ENUMVALUE()
        memset(byref(stEnum), 0, sizeof(MVCC_ENUMVALUE))
        if self.cam.MV_CC_GetEnumValue("PixelFormat", stEnum) != 0:
            print("[错误] 读取 PixelFormat 失败")
            return False
        if stEnum.nCurValue == PixelType_Gvsp_BayerGR8:
            return True

        print(f"[相机] 像素格式 0x{stEnum.nCurValue:x} 非彩色，切换为 BayerGR8...")
        self.cam.MV_CC_StopGrabbing()
        time.sleep(0.2)
        if self.cam.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_BayerGR8) != 0:
            print("[错误] 设置 BayerGR8 失败")
            return False

        stParam = MVCC_INTVALUE()
        memset(byref(stParam), 0, sizeof(MVCC_INTVALUE))
        self.cam.MV_CC_GetIntValue("PayloadSize", stParam)
        self.payload_size = stParam.nCurValue
        self.data_buf = (c_ubyte * self.payload_size)()
        if self.cam.MV_CC_StartGrabbing() != 0:
            print("[错误] 重新开始取流失败")
            return False

        self.pixel_format = PixelType_Gvsp_BayerGR8
        print("[相机] 已切换为彩色模式")
        return True

    def pixel_format_name(self):
        """当前输出像素格式的可读名，用于标定档案指纹；SDK 不可用或未识别返回 'unknown'。"""
        want = getattr(self, "pixel_format", 0)
        for attr, label in (("PixelType_Gvsp_BayerGR8", "BayerGR8"),
                            ("PixelType_Gvsp_BayerRG8", "BayerRG8"),
                            ("PixelType_Gvsp_BayerGB8", "BayerGB8"),
                            ("PixelType_Gvsp_Mono8", "Mono8"),
                            ("PixelType_Gvsp_RGB8_Packed", "RGB8"),
                            ("PixelType_Gvsp_BGR8_Packed", "BGR8")):
            if want == globals().get(attr, -1):
                return label
        return "unknown"

    def get_frame(self):
        """
        获取一帧图像
        
        Returns:
            frame: BGR图像 (H, W, 3) uint8
        """
        if not self.connected:
            return None
        
        stFrameInfo = MV_FRAME_OUT_INFO_EX()
        memset(byref(stFrameInfo), 0, sizeof(MV_FRAME_OUT_INFO_EX))

        ret = self.cam.MV_CC_GetOneFrameTimeout(self.data_buf, self.payload_size, stFrameInfo, 1000)
        if ret != 0:
            print(f"获取帧失败: 0x{ret:08x}")
            return None

        # 检查图像尺寸
        if stFrameInfo.nWidth != self.width or \
           stFrameInfo.nHeight != self.height:
            self.width = stFrameInfo.nWidth
            self.height = stFrameInfo.nHeight

        # 获取图像数据（SDK直接写入 self.data_buf）
        raw_data = np.frombuffer(self.data_buf, dtype=np.uint8, count=stFrameInfo.nFrameLen)

        # 根据像素格式转换
        pixel_type = stFrameInfo.enPixelType
        
        frame = None
        
        # Mono8 (灰度)
        if pixel_type == PixelType_Gvsp_Mono8:
            frame = raw_data.reshape((self.height, self.width))
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        
        # 注意：OpenCV 的 Bayer 命名与海康制造商命名【行序相反】！
        #   海康 BayerRG8  ->  cv2.COLOR_BayerBG2BGR
        #   海康 BayerGR8  ->  cv2.COLOR_BayerGB2BGR   (本相机实际输出，实测用错会红蓝互换)
        #   海康 BayerGB8  ->  cv2.COLOR_BayerRG2BGR
        #   海康 BayerBG8  ->  cv2.COLOR_BayerGR2BGR
        # (已用红色物体灰度阵列实测验证)

        # BayerRG8
        elif pixel_type == PixelType_Gvsp_BayerRG8:
            frame = raw_data.reshape((self.height, self.width))
            frame = cv2.cvtColor(frame, cv2.COLOR_BayerBG2BGR)

        # BayerGR8 (MV-CE050-30UC 实际输出此格式，0x01080008)
        # 之前误用 COLOR_BayerGR2BGR，红色会显示成蓝色
        elif pixel_type == PixelType_Gvsp_BayerGR8:
            frame = raw_data.reshape((self.height, self.width))
            frame = cv2.cvtColor(frame, cv2.COLOR_BayerGB2BGR)

        # BayerGB8
        elif pixel_type == PixelType_Gvsp_BayerGB8:
            frame = raw_data.reshape((self.height, self.width))
            frame = cv2.cvtColor(frame, cv2.COLOR_BayerRG2BGR)
        
        # RGB8
        elif pixel_type == PixelType_Gvsp_RGB8_Packed:
            frame = raw_data.reshape((self.height, self.width, 3))
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # BGR8
        elif pixel_type == PixelType_Gvsp_BGR8_Packed:
            frame = raw_data.reshape((self.height, self.width, 3))
        
        # YUV422
        elif pixel_type == PixelType_Gvsp_YUV422_Packed:
            frame = raw_data.reshape((self.height * 2, self.width))
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_Y422)
        
        else:
            # 尝试用通用Bayer转换（MV-CE050-30UC 实测为 GR 模式，对应 OpenCV 的 GB2BGR）
            try:
                frame = raw_data.reshape((self.height, self.width))
                frame = cv2.cvtColor(frame, cv2.COLOR_BayerGB2BGR)
            except:
                print(f"不支持的像素格式: 0x{pixel_type:08x}")

        # 主机侧饱和度增强（Bayer 裸插值无 ISP 色彩校正，默认偏淡发白的补偿）
        if frame is not None and self.color_boost != 1.0 and frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[:, :, None]
            boosted = frame.astype(np.int16) + (frame.astype(np.int16) - gray) * (self.color_boost - 1.0)
            frame = np.clip(boosted, 0, 255).astype(np.uint8)

        return frame
    
    def set_exposure(self, exposure_us):
        """设置曝光时间(微秒)"""
        if not self.connected:
            return
        ret = self.cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_us))
        if ret == 0:
            print(f"[OK] 曝光时间: {exposure_us} us")
        else:
            print(f"设置曝光失败: 0x{ret:08x}")
    
    def set_gain(self, gain_db):
        """设置增益(dB)"""
        if not self.connected:
            return
        ret = self.cam.MV_CC_SetFloatValue("Gain", float(gain_db))
        if ret == 0:
            print(f"[OK] 增益: {gain_db} dB")
        else:
            print(f"设置增益失败: 0x{ret:08x}")

    def set_saturation(self, saturation):
        """设置色彩饱和度（部分机型需先开 SaturationEnable）。"""
        if not self.connected:
            return False
        # 不少海康机型该参数默认关闭，直接设 Saturation 不生效，先尝试使能
        self.cam.MV_CC_SetEnumValue("SaturationEnable", 1)
        ret = self.cam.MV_CC_SetFloatValue("Saturation", float(saturation))
        if ret == 0:
            print(f"[OK] 饱和度: {saturation}")
            return True
        print(f"[警告] 设置饱和度失败: 0x{ret:08x}（该机型可能不支持）")
        return False

    def set_gamma(self, gamma):
        """设置 Gamma（需先开 GammaEnable，否则报 0x80000106 且残留旧值）。"""
        if not self.connected:
            return False
        self.cam.MV_CC_SetEnumValue("GammaEnable", 1)
        ret = self.cam.MV_CC_SetFloatValue("Gamma", float(gamma))
        if ret == 0:
            print(f"[OK] Gamma: {gamma}（已使能）")
            return True
        print(f"[警告] 设置 Gamma 失败: 0x{ret:08x}")
        return False

    def white_balance_once(self):
        """自动白平衡校准一次并锁定（当前光照下的标准做法）。

        相机残留的失锁白平衡是画面偏色/发白的常见原因: 关掉自动后 R/G/B
        比例停在校准坏的状态。此方法切到 Once(2) 让相机在当前光照下收敛，
        再切回 Off 锁定。每次光照大变后（换场地/换灯）重跑一次即可。
        """
        if not self.connected:
            return False
        self._set_enum("BalanceWhiteAuto", 2)    # 2 = Once（部分机型无此值则失败无副作用）
        import time as _t
        _t.sleep(2.0)                             # 留时间收敛（连续模式下持续统计）
        self._set_enum("BalanceWhiteAuto", 0)    # 锁定
        print("[OK] 自动白平衡已校准一次并锁定")
        return True

    def _set_enum(self, name, value):
        """设置枚举参数，失败时打印警告但继续。"""
        ret = self.cam.MV_CC_SetEnumValue(name, value)
        if ret != 0:
            print(f"[警告] 设置 {name} 失败: 0x{ret:08x}")
        return ret == 0

    def apply_fixed_settings(self, exposure_us=20000, gain_db=10.0,
                             balance=None, gamma=1.0,
                             saturation=None):
        """固定相机参数：关闭所有自动模式 + 固定曝光/增益/Gamma。

        必须在取流前调用。顺序很关键：
          1. 先关自动曝光/自动增益/自动白平衡 —— 否则手动设置会被自动逻辑覆盖
          2. 白平衡: balance=None 保持相机内部值（出厂校准，推荐——强制 1.0/1.0/1.0
             会破坏 R/B 通道校准导致画面发白发灰）; 传 (R,G,B) 才手动覆盖
          3. 再设曝光/增益/Gamma
          4. saturation: None=不动（保持相机当前值），数值=设置色彩饱和度
        YOLO 训练需要的是同类颜色一致，不依赖 MVS 客户端，故全部硬编码。
        """
        if not self.connected:
            print("[错误] 相机未连接，无法设置参数")
            return False

        # ① 关闭自动模式（必须先关，否则下面的手动设置无效/被覆盖）
        self._set_enum("ExposureAuto", 0)        # MV_EXPOSURE_AUTO_MODE_OFF
        self._set_enum("GainAuto", 0)            # 0 = Off
        self._set_enum("BalanceWhiteAuto", 0)    # MV_BALANCEWHITE_AUTO_OFF

        # ② 白平衡（默认不动: 保留出厂 R/G/B 校准，避免画面发白）
        if balance is not None:
            for sel, val in enumerate(balance):
                self.cam.MV_CC_SetEnumValue("BalanceRatioSelector", sel)
                self.cam.MV_CC_SetFloatValue("BalanceRatio", float(val))

        # ③ 固定曝光/增益
        self.set_exposure(exposure_us)
        self.set_gain(gain_db)

        # ④ 固定 Gamma（先使能 GammaEnable，否则设置失败且相机残留旧值）
        self.set_gamma(gamma)

        # ⑤ 饱和度（可选）
        if saturation is not None:
            self.set_saturation(saturation)

        # ⑥ 打印当前参数日志
        self.print_params()
        return True

    def print_params(self):
        """打印当前相机参数，方便确认实际运行参数。"""
        print("\n[相机参数]")
        print(f"  Pixel Format : 0x{self.pixel_format:08x}")
        print(f"  Resolution   : {self.width} x {self.height}")

        auto_map = {0: "Off", 1: "Once", 2: "Continuous"}
        for name in ("ExposureAuto", "GainAuto", "BalanceWhiteAuto"):
            st = MVCC_ENUMVALUE()
            memset(byref(st), 0, sizeof(MVCC_ENUMVALUE))
            if self.cam.MV_CC_GetEnumValue(name, st) == 0:
                print(f"  {name:<14}: {auto_map.get(st.nCurValue, st.nCurValue)}")

        for name in ("ExposureTime", "Gain", "Gamma"):
            st = MVCC_FLOATVALUE()
            memset(byref(st), 0, sizeof(MVCC_FLOATVALUE))
            if self.cam.MV_CC_GetFloatValue(name, st) == 0:
                print(f"  {name:<14}: {st.fCurValue}")

        for sel, label in ((0, "Red"), (1, "Green"), (2, "Blue")):
            self.cam.MV_CC_SetEnumValue("BalanceRatioSelector", sel)
            st = MVCC_FLOATVALUE()
            memset(byref(st), 0, sizeof(MVCC_FLOATVALUE))
            if self.cam.MV_CC_GetFloatValue("BalanceRatio", st) == 0:
                print(f"  BalanceRatio{label:<4}: {st.fCurValue}")
        print()

    def disconnect(self):
        """断开连接"""
        if self.connected:
            self.cam.MV_CC_StopGrabbing()
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self.connected = False
            print("海康相机已断开")


# ============ 测试（实时预览 + +/-调饱和度、[/]调曝光，找好参数后写进调用处） ============
if __name__ == "__main__":
    print("=" * 60)
    print("海康工业相机测试")
    print("=" * 60)
    print(f"SDK路径: {MVS_SDK_PATH}")
    print(f"DLL路径: {MVS_DLL_PATH}")
    print(f"SDK可用: {MVSDK_AVAILABLE}")
    print()

    if not MVSDK_AVAILABLE:
        print("SDK导入失败，请检查路径")
        sys.exit(1)

    cam = HikVisionCamera(device_index=0)

    if not cam.connect():
        print("连接失败")
        sys.exit(1)

    print("\n实时预览: [ / ]=曝光±10ms  +/-=饱和度±10  q=退出")
    WIN_NAME = "HikVision"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 960, 720)
    exposure_us = {"v": 20000}
    saturation = {"v": 128.0}    # 海康默认值常见为 100~128，按需增减
    while True:
        frame = cam.get_frame()
        if frame is None:
            continue
        disp = cv2.resize(frame, None, fx=960 / frame.shape[1], fy=960 / frame.shape[1])
        cv2.putText(disp, f"EXP {exposure_us['v'] / 1000:.0f}ms  SAT {saturation['v']:.0f}"
                    "  [/]=exp  (+/-)=sat  q=quit",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(WIN_NAME, disp)
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('['):
            exposure_us["v"] = max(1000, exposure_us["v"] - 10000)
            cam.set_exposure(exposure_us["v"])
        elif key == ord(']'):
            exposure_us["v"] = min(1000000, exposure_us["v"] + 10000)
            cam.set_exposure(exposure_us["v"])
        elif key in (ord('+'), ord('=')):
            saturation["v"] = min(255.0, saturation["v"] + 10)
            cam.set_saturation(saturation["v"])
        elif key == ord('-'):
            saturation["v"] = max(0.0, saturation["v"] - 10)
            cam.set_saturation(saturation["v"])

    cam.disconnect()
    cv2.destroyAllWindows()
    print(f"\n测试完成。最终参数: 曝光 {exposure_us['v']}us, 饱和度 {saturation['v']:.0f}")
