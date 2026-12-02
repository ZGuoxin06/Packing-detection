# -*- coding: utf-8 -*-
"""摄像头工作台入口：离线检测、实时检测与二维尺寸测量。

构造 CompetitionSystem 只保存参数。相机、YOLO 和可选分类头均在显式调用
``load_detector()`` / ``connect_camera()`` 后才创建；stdout 仅输出可解析的 JSON，
诊断信息写入 stderr。

示例::

    python main_system.py offline --image sample.png --model weights/best.pt
    python main_system.py offline --image sample.png --handeye handeye_calibration.npy
    python main_system.py detect --connect-camera --model weights/best.pt
    python main_system.py measure --connect-camera --handeye handeye_calibration.npy
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from config import PROJECT_ROOT
from src.cameras import create_camera


DEFAULT_MODEL = os.path.join(PROJECT_ROOT, "yolov8n.pt")
LOGGER = logging.getLogger("workbench.vision")


def _configure_stdio() -> None:
    """管道模式下保留 UTF-8 JSON，避免系统默认编码破坏输出。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _json_value(value: Any) -> Any:
    """把 numpy、元组及 ndarray 转成 JSON 原生类型。"""
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def print_json(payload: Dict[str, Any]) -> None:
    """每行输出一个完整 JSON 对象，便于 jq/Python 逐行消费。"""
    print(json.dumps(_json_value(payload), ensure_ascii=False, allow_nan=False),
          flush=True)


def _number(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是数字，收到 {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须是有限数字，收到 {value!r}")
    return result


def _bbox_crop(image: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
    """裁出边界框并限制在图像内；空框返回空 ROI。"""
    height, width = image.shape[:2]
    x1 = max(0, min(width, int(bbox[0])))
    y1 = max(0, min(height, int(bbox[1])))
    x2 = max(0, min(width, int(bbox[2])))
    y2 = max(0, min(height, int(bbox[3])))
    return image[y1:y2, x1:x2]


class CompetitionSystem:
    """纯检测/二维测量系统；类名保留，但不包含任何执行机构。"""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        calibration_file: Optional[str] = None,
        exposure_us: Optional[float] = None,
        gain: Optional[float] = None,
        color_boost: Optional[float] = None,
        pattern_classifier_path: Optional[str] = None,
        conf: float = 0.5,
        imgsz: int = 640,
        detector: Optional[Any] = None,
        calibrator: Optional[Any] = None,
    ) -> None:
        """只保存配置与注入的测试对象，不访问硬件或模型文件。"""
        self.model_path = os.fspath(model_path)
        self.calibration_file = (os.fspath(calibration_file)
                                 if calibration_file else None)
        # None 表示沿用 cameras.json/default；CLI 只有显式给值时才覆盖。
        self.exposure_us = (None if exposure_us is None
                            else _number(exposure_us, "exposure_us"))
        self.gain = None if gain is None else _number(gain, "gain")
        self.color_boost = (None if color_boost is None
                            else _number(color_boost, "color_boost"))
        self.pattern_classifier_path = (os.fspath(pattern_classifier_path)
                                        if pattern_classifier_path else None)
        self.conf = _number(conf, "conf")
        if not 0 <= self.conf <= 1:
            raise ValueError("conf 必须在 [0, 1] 范围内")
        self.imgsz = int(imgsz)
        if self.imgsz <= 0:
            raise ValueError("imgsz 必须大于 0")

        self.cam_2d = None
        self.detector = detector
        self.handeye_calibrator = calibrator
        self.pattern_classifier = None
        self._camera_closed = False
        self._closed = False

    @staticmethod
    def _calibrator_loaded(calibrator: Any) -> bool:
        matrix = getattr(calibrator, "transform_matrix", None)
        if matrix is None:
            return False
        try:
            matrix = np.asarray(matrix, dtype=float)
            scale = float(calibrator.pixel_to_mm_scale)
        except (AttributeError, TypeError, ValueError):
            return False
        return (matrix.shape == (2, 3) and bool(np.all(np.isfinite(matrix)))
                and math.isfinite(scale) and scale > 0)

    @property
    def handeye_loaded(self) -> bool:
        """标定器必须已有可用的平面仿射矩阵及正毫米比例。"""
        return self._calibrator_loaded(self.handeye_calibrator)

    def _load_calibrator(
        self, camera: Optional[Any] = None
    ) -> bool:
        """创建并校验标定器；失败时不发布未加载或无效的标定状态。"""
        from src.calibration import HandEyeCalibrator

        with contextlib.redirect_stdout(sys.stderr):
            calibrator = HandEyeCalibrator()
            calibrator.load_calibration(self.calibration_file, cam=camera)
        if not self._calibrator_loaded(calibrator):
            raise ValueError("标定档案没有有效的二维仿射矩阵及正毫米比例")
        self.handeye_calibrator = calibrator
        return True

    def load_detector(self) -> Any:
        """首次使用时加载 YOLO；重复调用复用同一实例。"""
        if self.detector is None:
            if self._closed:
                raise RuntimeError("系统已关闭，不能加载检测器")
            from src.vision import YOLODetector

            # 现有检测器会打印加载信息，重定向到 stderr 以保持 stdout 纯 JSON。
            with contextlib.redirect_stdout(sys.stderr):
                self.detector = YOLODetector(
                    model_path=self.model_path, conf=self.conf, imgsz=self.imgsz)
        return self.detector

    def load_handeye_calibration(
        self, camera: Optional[Any] = None, quiet: bool = False
    ) -> bool:
        """尝试加载指定平面仿射档案；缺失或无效时保持未标定状态。

        返回 False 是可恢复状态：仍可做像素检测，但不会输出机器人坐标或
        真实毫米。损坏的档案不会被静默忽略，错误会写入 stderr。
        """
        if self.handeye_loaded:
            return True
        if not self.calibration_file:
            return False
        try:
            self._load_calibrator(camera=camera)
        except Exception as exc:
            if not quiet:
                print(f"[警告] 手眼标定加载失败，仅输出像素结果: {exc}",
                      file=sys.stderr, flush=True)
            return False
        return True

    def load_pattern_classifier(self) -> Any:
        """仅在请求 --pattern-model 时加载图案分类头。"""
        if self.pattern_classifier is None and self.pattern_classifier_path:
            from src.vision.pattern_classifier import PatternClassifier

            with contextlib.redirect_stdout(sys.stderr):
                self.pattern_classifier = PatternClassifier(
                    self.pattern_classifier_path)
        return self.pattern_classifier

    def connect_camera(self) -> Any:
        """显式创建并连接 primary_2d；应用固定曝光/增益后返回相机实例。

        未显式指定的参数由工厂从 cameras.json/default 读取。连接失败或中断
        会清理已创建的实例，且不会留下可用的假相机。
        """
        if self._closed:
            raise RuntimeError("系统已关闭，不能连接相机")
        if self.cam_2d is not None:
            return self.cam_2d

        overrides: Dict[str, float] = {}
        if self.exposure_us is not None:
            overrides["exposure_us"] = self.exposure_us
        if self.gain is not None:
            overrides["gain_db"] = self.gain
        if self.color_boost is not None:
            overrides["color_boost"] = self.color_boost
        # 现有驱动会打印诊断信息，统一改写到 stderr，stdout 只保留 JSON。
        with contextlib.redirect_stdout(sys.stderr):
            camera = create_camera("primary_2d", **overrides)
            self.cam_2d = camera
            try:
                if not camera.connect():
                    raise RuntimeError("primary_2d 相机连接失败")
                settings: Dict[str, float] = {}
                if self.exposure_us is not None:
                    settings["exposure_us"] = self.exposure_us
                else:
                    settings["exposure_us"] = getattr(
                        camera, "default_exposure_us", 18000)
                settings["gain_db"] = (self.gain if self.gain is not None
                                       else getattr(camera, "default_gain_db", 10.0))
                camera.apply_fixed_settings(**settings)
            except BaseException:
                self.cam_2d = None
                try:
                    camera.disconnect()
                except Exception:
                    pass
                raise
        self._camera_closed = False
        self.load_handeye_calibration(camera=camera)
        return camera

    def close(self) -> None:
        """标记系统关闭并幂等断开本系统显式连接的相机。"""
        self._closed = True
        camera, self.cam_2d = self.cam_2d, None
        if camera is not None and not self._camera_closed:
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    camera.disconnect()
            except Exception as exc:
                print(f"[错误] 断开相机失败: {exc}", file=sys.stderr, flush=True)
            finally:
                self._camera_closed = True

    def _read_frame(self) -> np.ndarray:
        """读取一帧有效 BGR 图像；空帧不作为检测/测量输入。"""
        with contextlib.redirect_stdout(sys.stderr):
            image = self._require_camera().get_frame()
        if image is None or getattr(image, "size", 0) == 0:
            raise RuntimeError("相机未返回有效帧")
        return image

    def _require_camera(self) -> Any:
        if self._closed:
            raise RuntimeError("系统已关闭")
        if self.cam_2d is None:
            raise RuntimeError("相机未连接；实时模式必须显式调用 connect_camera()")
        return self.cam_2d

    def _require_measurement_calibration(self) -> Any:
        if not self.handeye_loaded:
            raise RuntimeError(
                "缺少有效的手眼平面标定，无法输出真实毫米尺寸；"
                "请提供 --handeye <标定文件>。")
        return self.handeye_calibrator

    def classify_pattern(self, bgr_crop: np.ndarray) -> Optional[Dict[str, Any]]:
        """分类一个图案 crop；未指定分类头时返回 None。"""
        classifier = self.load_pattern_classifier()
        if classifier is None:
            return None
        pattern, confidence = classifier.classify(bgr_crop)
        return {"class_name": str(pattern), "confidence": float(confidence)}

    def _detect_objects(self, image: np.ndarray) -> Dict[str, Any]:
        """单次 YOLO + 可选二维标定/图案分类，不产生执行字段。"""
        detector = self.load_detector()
        with contextlib.redirect_stdout(sys.stderr):
            detections = detector.detect(image)
        classifier = self.load_pattern_classifier()
        calibrated = self.handeye_loaded
        objects: List[Dict[str, Any]] = []
        for detection in detections:
            bbox = [float(value) for value in detection["bbox"]]
            if len(bbox) != 4 or not all(math.isfinite(value) for value in bbox):
                raise ValueError(f"检测 bbox 必须是四个有限数值: {bbox!r}")
            if "center" in detection:
                center = [float(value) for value in detection["center"]]
                if len(center) != 2 or not all(math.isfinite(value) for value in center):
                    raise ValueError(f"检测 center_2d 必须是两个有限数值: {center!r}")
            else:
                center = [(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0]

            obj: Dict[str, Any] = {
                "class_name": str(detection["class_name"]),
                "class_id": int(detection["class_id"]),
                "confidence": float(detection["confidence"]),
                "bbox": bbox,
                "center_2d": center,
                "robot_position": None,
                "pattern": None,
            }
            if calibrated:
                robot_x, robot_y = self.handeye_calibrator.pixel_to_robot(*center)
                obj["robot_position"] = [float(robot_x), float(robot_y)]

            if classifier is not None:
                crop = _bbox_crop(image, bbox)
                if crop.size:
                    obj["pattern"] = self.classify_pattern(crop)
            objects.append(obj)

        return {"objects": objects, "detections_2d": detections}

    def detect_image(self, image: np.ndarray) -> Dict[str, Any]:
        """处理一张 BGR 图像；结果只包含检测、二维坐标和图案分类。"""
        if image is None or getattr(image, "size", 0) == 0:
            raise ValueError("输入图像为空")
        return self._detect_objects(image)

    def _measure_image(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """亚像素测边优先，失败时回退 bbox；尺寸仅含 length/width。"""
        calibrator = self._require_measurement_calibration()
        detector = self.load_detector()
        with contextlib.redirect_stdout(sys.stderr):
            detections = detector.detect(image)
        sizes: List[Dict[str, Any]] = []

        # 延迟导入，保持 --help/普通检测路径轻量。
        from src.measure.length_measure import detect_square_corners

        for detection in detections:
            name = str(detection["class_name"])
            x1, y1, x2, y2 = [int(value) for value in detection["bbox"]]
            x1 = max(0, min(image.shape[1], x1))
            y1 = max(0, min(image.shape[0], y1))
            x2 = max(0, min(image.shape[1], x2))
            y2 = max(0, min(image.shape[0], y2))
            length = width = None
            method = "bbox"

            is_square_obj = name.endswith("_cube") or name == "box"
            if is_square_obj and x2 > x1 and y2 > y1:
                roi = image[y1:y2, x1:x2]
                corners = detect_square_corners(
                    roi, min_area=int(roi.shape[0] * roi.shape[1] * 0.15))
                if corners is not None:
                    robot_corners = [
                        calibrator.pixel_to_robot(x1 + float(u), y1 + float(v))
                        for u, v in corners
                    ]
                    edges = [
                        float(np.hypot(
                            robot_corners[i][0] - robot_corners[(i + 1) % 4][0],
                            robot_corners[i][1] - robot_corners[(i + 1) % 4][1],
                        ))
                        for i in range(4)
                    ]
                    if name.endswith("_cube"):
                        length = width = float(np.mean(edges))
                    else:
                        length = float(np.mean([edges[0], edges[2]]))
                        width = float(np.mean([edges[1], edges[3]]))
                    method = "subpixel_corners"

            if length is None:
                length = calibrator.pixel_size_to_mm(x2 - x1)
                width = calibrator.pixel_size_to_mm(y2 - y1)

            if (length is not None and width is not None
                    and math.isfinite(length) and math.isfinite(width)
                    and length >= 0 and width >= 0):
                sizes.append({
                    "class": name,
                    "class_name": name,
                    "size_mm": [round(float(length), 2), round(float(width), 2)],
                    "method": method,
                })
        return sizes

    def measure_2d_sizes(self) -> List[Dict[str, Any]]:
        """显式连接后取一帧，只输出二维 [length, width] 毫米尺寸。"""
        return self._measure_image(self._read_frame())

    def detect_frame(self) -> Dict[str, Any]:
        """显式连接后取一帧并检测，供实时调用方逐帧输出。"""
        return self.detect_image(self._read_frame())


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"YOLO 权重路径（默认 {DEFAULT_MODEL}）")
    parser.add_argument("--conf", type=float, default=0.5, help="检测置信度阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO 输入尺寸")


def _add_handeye_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--handeye", default=None,
                        help="二维平面标定 npy；用于输出机器人 XY/真实毫米尺寸")


def _add_camera_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--connect-camera", action="store_true",
                        help="显式允许创建并连接 config/cameras.json 的 primary_2d")
    parser.add_argument("--exposure", "--hik-exposure", dest="exposure_us",
                        type=float, default=None,
                        help="覆盖固定曝光(us)；默认读取 cameras.json/default")
    parser.add_argument("--gain", type=float, default=None,
                        help="覆盖固定增益(dB)；默认读取 cameras.json/default")
    parser.add_argument("--color-boost", type=float, default=None,
                        help="覆盖主机饱和度增强；默认读取 cameras.json/default")


def build_parser() -> argparse.ArgumentParser:
    """构建互斥 CLI；本函数不实例化系统或创建任何硬件。"""
    parser = argparse.ArgumentParser(
        description="摄像头工作台：YOLO 检测、二维手眼坐标与尺寸测量")
    subparsers = parser.add_subparsers(dest="mode", required=True,
                                       metavar="{offline,detect,measure}")

    offline = subparsers.add_parser("offline", help="处理一张离线图片，不连接相机")
    offline.add_argument("--image", required=True, help="输入图片路径")
    _add_model_arguments(offline)
    _add_handeye_argument(offline)
    offline.add_argument("--pattern-model", default=None,
                         help="可选图案分类头权重路径")

    detect = subparsers.add_parser("detect", help="实时相机检测，逐帧输出 JSON")
    _add_model_arguments(detect)
    _add_handeye_argument(detect)
    _add_camera_arguments(detect)

    measure = subparsers.add_parser("measure", help="实时检测并测量二维长宽(mm)")
    _add_model_arguments(measure)
    _add_handeye_argument(measure)
    _add_camera_arguments(measure)
    return parser


def parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _system_from_args(args: argparse.Namespace) -> CompetitionSystem:
    options: Dict[str, Any] = {
        "model_path": args.model,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "calibration_file": args.handeye,
    }
    if args.mode in ("detect", "measure"):
        options.update(
            exposure_us=args.exposure_us,
            gain=args.gain,
            color_boost=args.color_boost,
        )
    if args.mode == "offline":
        options["pattern_classifier_path"] = args.pattern_model
    return CompetitionSystem(**options)


def _offline(args: argparse.Namespace, system: CompetitionSystem) -> int:
    with contextlib.redirect_stderr(sys.stderr):
        image = cv2.imread(args.image)
    if image is None:
        raise ValueError(f"无法读取图片: {args.image}")
    # 离线档案校验失败时仍输出像素检测，robot_position 保持 None。
    system.load_handeye_calibration(quiet=True)
    result = system.detect_image(image)
    payload: Dict[str, Any] = {
        "mode": "offline",
        "image": os.path.abspath(args.image),
        "handeye_loaded": system.handeye_loaded,
        **result,
    }
    if args.pattern_model:
        payload["pattern_model"] = args.pattern_model
    print_json(payload)
    return 0


def _capture_and_print(system: CompetitionSystem, mode: str,
                       measure_mm: bool = False) -> None:
    """同步采帧循环：每处理一帧打印一条 JSON，Ctrl+C 正常退出。"""
    system.load_detector()
    if measure_mm:
        system._require_measurement_calibration()
    while True:
        image = system._read_frame()
        if measure_mm:
            payload: Dict[str, Any] = {
                "mode": mode,
                "handeye_loaded": True,
                "measurements": system._measure_image(image),
            }
        else:
            payload = {
                "mode": mode,
                "handeye_loaded": system.handeye_loaded,
                **system.detect_image(image),
            }
        print_json(payload)


def _realtime(args: argparse.Namespace, system: CompetitionSystem) -> int:
    if not args.connect_camera:
        raise ValueError(f"{args.mode} 模式必须显式指定 --connect-camera 才允许运行")
    measuring = args.mode == "measure"
    if measuring and not args.handeye:
        raise ValueError(
            "measure 输出真实毫米尺寸必须有 --handeye <二维平面标定文件>；"
            "没有标定时不能把像素或默认比例当作毫米。")
    system.connect_camera()
    if measuring and not system.handeye_loaded:
        raise ValueError(f"无法加载有效的二维平面标定: {args.handeye}")
    _capture_and_print(system, args.mode, measure_mm=measuring)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI 入口；所有运行错误返回非零退出码。"""
    _configure_stdio()
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    args = parse_cli_args(argv)
    system: Optional[CompetitionSystem] = None
    try:
        system = _system_from_args(args)
        if args.mode == "offline":
            return _offline(args, system)
        return _realtime(args, system)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if system is not None:
            system.close()


if __name__ == "__main__":
    raise SystemExit(main())
