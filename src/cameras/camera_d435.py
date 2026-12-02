# -*- coding: utf-8 -*-
"""
RealSense D435 3D相机驱动 (RealSenseCamera)
===========================================
用途: 手动采集深度图和RGB图像，供相机B预览与深度数据检查
设备: Intel RealSense D435（作为可扩展相机B实例）

GeYolo 角色:
    - 相机B RGB/深度手动预览
    - 提供深度图、内参和像素到3D坐标的驱动能力，不在工作台内执行机械臂运动

使用方式:
    from src.cameras import RealSenseCamera
    cam = RealSenseCamera()
    cam.start()
    color, depth = cam.get_frames()
    # color: BGR图像 (720, 1280, 3) uint8
    # depth: 深度图 (720, 1280) float32, 单位米
    cam.stop()

关键特性:
    - RGB+Depth 自动对齐 (rs.align)
    - 深度范围: 0.15m ~ 3.0m
    - 像素→3D坐标: rs.rs2_deproject_pixel_to_point()

注意:
    - 需要安装 pyrealsense2 和 RealSense SDK
    - USB3.0 接口 (蓝色口)，USB2.0 自动降级分辨率
    - 深度精度受光照和物体材质影响
"""

import numpy as np
import cv2

try:
    import pyrealsense2 as rs
except ImportError:
    print("警告: pyrealsense2 未安装，请在当前 Python 环境安装")
    rs = None


class RealSenseCamera:
    """RealSense D435 封装"""

    def __init__(self, rgb_res=(848, 480), fps=30):
        """
        初始化RealSense相机

        Args:
            rgb_res: RGB分辨率 (宽, 高)。默认 848x480: 近距深度有效下限约 0.105m,
                     1280x720 下限约 0.28m 且深度有效比例极低（实测黑台面场景）
        """
        self.rgb_res = rgb_res
        self.fps = fps
        self.pipeline = None
        self.align = None
        self.depth_scale = None
        self.intrinsics = None
        self.hole_fill = None

    # 候选双流配置(按优先级尝试), 应对 USB2.0 连接时高分辨率不被支持
    _FALLBACKS = [
        (848, 480, 30),
        (640, 480, 30),
        (1280, 720, 30),
    ]

    def start(self):
        """启动相机"""
        if rs is None:
            raise RuntimeError("pyrealsense2 未安装")

        # 检查USB连接速度, 提前预警
        try:
            devs = rs.context().query_devices()
            if devs:
                usb = devs[0].get_info(rs.camera_info.usb_type_descriptor)
                if usb and not usb.startswith("3."):
                    print(f"警告: 相机以 {usb} 连接(需USB 3.0蓝口), 高分辨率/高帧率不可用")
        except Exception:
            pass

        # 尝试请求的配置, 失败则自动降级到设备支持的配置
        requested = (self.rgb_res[0], self.rgb_res[1], self.fps)
        candidates = [requested] + [c for c in self._FALLBACKS if c != requested]

        for w, h, fps in candidates:
            try:
                self.pipeline = rs.pipeline()
                config = rs.config()
                config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
                config.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
                # IR流: 供 tune_depth_exposure() 读画面亮度做自适应
                try:
                    config.enable_stream(rs.stream.infrared, 1, w, h,
                                         rs.format.y8, fps)
                except Exception:
                    pass
                profile = self.pipeline.start(config)
                self.rgb_res = (w, h)
                self.fps = fps
                if (w, h, fps) != requested:
                    print(f"已降级到 {w}x{h}@{fps}fps (请求的 {requested[0]}x{requested[1]}@{requested[2]}fps 不被当前连接支持)")
                break
            except RuntimeError:
                try:
                    if self.pipeline:
                        self.pipeline.stop()
                except RuntimeError:
                    pass
                self.pipeline = None
        else:
            raise RuntimeError("相机无法启动: 所有候选分辨率均不被支持, 请检查USB 3.0蓝口连接")

        # 获取深度尺度
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        # 黑台面/弱反光场景实测必需（默认参数下深度有效比<10%）:
        #   - hand 视觉预设: 保留弱匹配, 大幅提高近距离有效比
        #   - 激光满功率 360mW: 散斑回波增强
        #   - 空洞填充后处理: 填补零星深度空洞
        try:
            depth_sensor.set_option(
                rs.option.visual_preset,
                float(rs.rs400_visual_preset.hand.value))
        except Exception:
            pass
        try:
            pw = depth_sensor.get_option_range(rs.option.laser_power)
            depth_sensor.set_option(rs.option.laser_power, float(pw.max))
        except Exception:
            pass
        try:
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0)
        except Exception:
            pass
        self.hole_fill = rs.hole_filling_filter()

        # 创建对齐对象
        self.align = rs.align(rs.stream.color)

        # 等待稳定
        for _ in range(30):
            self.pipeline.wait_for_frames()

        # 获取内参
        depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        self.intrinsics = depth_stream.get_intrinsics()

        print(f"RealSense D435 已启动: {self.rgb_res[0]}x{self.rgb_res[1]} @ {self.fps}fps")
        print(f"深度尺度: {self.depth_scale:.6f}")

    def get_frames(self):
        """
        获取对齐后的RGB和深度图像

        Returns:
            color_image: BGR图像 (H, W, 3) uint8
            depth_image: 深度图 (H, W) float32, 单位米
        """
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            return None, None

        # 空洞填充后处理（黑台面/弱反光区域零星空洞）
        if self.hole_fill is not None:
            try:
                depth_frame = self.hole_fill.process(depth_frame)
            except Exception:
                pass

        # 转换为numpy数组
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data()).astype(np.float32)

        # 深度图转换为米
        depth_image = depth_image * self.depth_scale

        return color_image, depth_image

    def pixel_to_3d(self, u, v, depth_m):
        """
        像素坐标转3D坐标

        Args:
            u: 像素x坐标
            v: 像素y坐标
            depth_m: 深度值(米)

        Returns:
            (x, y, z) 3D坐标(米)
        """
        if depth_m <= 0:
            return None
        point = rs.rs2_deproject_pixel_to_point(self.intrinsics, [u, v], depth_m)
        return tuple(point)

    def set_manual_exposure(self, rgb_exposure=None, depth_exposure=None,
                            rgb_gain=0.0):
        """关闭自动曝光并固定曝光/增益（单位 us）。

        - rgb_exposure: RGB 曝光，None 表示保持默认
        - depth_exposure: 深度(立体)曝光，None 表示保持默认
          （RGB 与深度可分别设，深度通常需要更高曝光才有较高有效比例）
        - rgb_gain: RGB 增益，默认 0（最小）
        """
        if not self.pipeline:
            print("[警告] D435 未启动，无法设置曝光")
            return
        for s in self.pipeline.get_active_profile().get_device().query_sensors():
            name = s.get_info(rs.camera_info.name)
            try:
                s.set_option(rs.option.enable_auto_exposure, 0)
                if name == "RGB Camera" and rgb_exposure is not None:
                    rng = s.get_option_range(rs.option.exposure)
                    val = min(max(float(rgb_exposure), rng.min), rng.max)
                    s.set_option(rs.option.exposure, val)
                    try:
                        s.set_option(rs.option.gain, float(rgb_gain))
                    except Exception:
                        pass
                elif name == "Stereo Module" and depth_exposure is not None:
                    rng = s.get_option_range(rs.option.exposure)
                    val = min(max(float(depth_exposure), rng.min), rng.max)
                    s.set_option(rs.option.exposure, val)
                print(f"D435[{name}] 曝光={s.get_option(rs.option.exposure):.1f} us "
                      f"增益={s.get_option(rs.option.gain):.1f}")
            except Exception as e:
                print(f"D435[{name}] 设置曝光失败: {e}")

    def tune_depth_exposure(self, target_ir=22.0, start_us=200.0, max_iter=8):
        """按 IR1 画面亮度自适应设定深度曝光（散斑纹理的关键）。

        实测: 满功率激光下白纸 + 800us → IR 过饱和(>50%像素) → 散斑纹理
        消失 → 深度全黑; 黑台面则欠曝光。固定曝光不可能同时适应两种表面。
        目标: IR均值≈target_ir(不饱和、有纹理), 倍增/减半逐步逼近。
        Returns: 最终曝光值(us); 失败返回 None。
        """
        if not self.pipeline:
            print("[警告] D435 未启动，无法自适应曝光")
            return None
        try:
            sensor = (self.pipeline.get_active_profile().get_device()
                      .first_depth_sensor())
            sensor.set_option(rs.option.enable_auto_exposure, 0)
            rng = sensor.get_option_range(rs.option.exposure)
            exp = float(start_us)
            m = None
            for _ in range(max_iter):
                exp = min(max(exp, rng.min), rng.max)
                sensor.set_option(rs.option.exposure, exp)
                vals = []
                for _ in range(6):
                    try:
                        frames = self.pipeline.wait_for_frames()
                    except RuntimeError:
                        return None
                    ir = frames.get_infrared_frame(1)
                    if ir:
                        a = np.asanyarray(ir.get_data()).astype(np.float32)
                        vals.append(a.mean())
                if not vals:
                    return None
                m = float(np.mean(vals))
                if m < target_ir * 0.6:
                    exp *= 2.0
                elif m > target_ir * 1.8:
                    exp *= 0.5
                else:
                    break
            print(f"D435 深度曝光自适应: {exp:.0f}us (IR均值 {m:.0f})")
            return exp
        except Exception as e:
            print(f"D435 深度曝光自适应失败: {e}")
            return None

    def stop(self):
        """停止相机"""
        if self.pipeline:
            self.pipeline.stop()
            self.pipeline = None
            print("RealSense 已停止")


if __name__ == "__main__":
    # 测试RealSense
    print("测试 RealSense D435...")
    cam = RealSenseCamera()
    cam.start()

    for i in range(10):
        color, depth = cam.get_frames()
        if color is not None:
            h, w = depth.shape
            # 取中心 10x10 区域的中位数深度（过滤掉无效0值）
            cy, cx = h // 2, w // 2
            patch = depth[cy-5:cy+5, cx-5:cx+5]
            valid = patch[patch > 0]
            if valid.size > 0:
                center_depth = float(np.median(valid))
                print(f"帧 {i}: 中心深度={center_depth:.3f}m, 全图有效范围={depth[depth>0].min():.3f}-{depth[depth>0].max():.3f}m")
            else:
                print(f"帧 {i}: 中心区域无有效深度")

            # 显示图像
            cv2.imshow("RGB", color)
            depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            cv2.imshow("Depth", depth_vis)

            if cv2.waitKey(100) & 0xFF == ord('q'):
                break

    cam.stop()
    cv2.destroyAllWindows()