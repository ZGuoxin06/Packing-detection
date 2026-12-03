# -*- coding: utf-8 -*-
"""
GeYolo - 全局配置文件
=====================================
（原 config.py 已迁移至 config/ 包，本文件即配置模块本体）

用途: 集中管理所有硬件参数、算法参数、路径配置
比赛角色: 修改此文件可快速调整检测灵敏度、工作区域等

使用方式:
    from config import YOLO_CONF, ROI_X_MIN

注意:
    - 修改 ROI 范围前需要确认相机安装位置
    - YOLO_BATCH 影响训练速度和显存占用 (RTX4050 建议 8-16)
    - 海康相机分辨率 2592x1944 (500万像素)
    - D435 分辨率 1280x720
    - 项目根目录自动检测（不再硬编码），移动整个项目文件夹无需改路径
"""

import json
import os
import re
import sys

# ============ 路径配置（自动定位代码根与数据根） ============
# 打包为 exe 后，代码根 = exe 所在目录
if getattr(sys, "frozen", False):
    PROJECT_ROOT = os.path.dirname(os.path.abspath(sys.executable))
else:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据根（dataset/weights 所在目录）解析优先级：
#   GETYOLO_PROJECT_ROOT 环境变量 > projects/<active> > 旧布局（PROJECT_ROOT）
# 项目切换在 import 时定死，运行中修改 config/project.json 需重启工作台。
PROJECTS_DIR = os.path.join(PROJECT_ROOT, "projects")
ACTIVE_PROJECT_FILE = os.path.join(PROJECT_ROOT, "config", "project.json")
_PROJECT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def _configured_project_name():
    try:
        with open(ACTIVE_PROJECT_FILE, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    name = str(data.get("active", "")).strip()
    return name if _PROJECT_NAME_RE.match(name) else None


def active_project_dir():
    """当前项目目录；未配置或目录不存在时返回 None。"""
    name = _configured_project_name()
    if not name:
        return None
    path = os.path.join(PROJECTS_DIR, name)
    return path if os.path.isdir(path) else None


def active_project_name():
    """项目指针指向的项目名（目录存在才算），未启用项目制返回 None。"""
    project = active_project_dir()
    return os.path.basename(project) if project else None


_ENV_DATA_ROOT = os.environ.get("GETYOLO_PROJECT_ROOT", "").strip()
DATA_ROOT_FROM_ENV = bool(_ENV_DATA_ROOT and os.path.isdir(_ENV_DATA_ROOT))


def _resolve_data_root():
    if DATA_ROOT_FROM_ENV:
        return os.path.abspath(_ENV_DATA_ROOT)
    project = active_project_dir()
    if project:
        return project
    return PROJECT_ROOT


DATA_ROOT = _resolve_data_root()
DATASET_DIR = os.path.join(DATA_ROOT, "dataset")
DATASET_YAML = os.path.join(DATASET_DIR, "dataset.yaml")
WEIGHTS_DIR = os.path.join(DATA_ROOT, "weights")
# 生成物与模型缓存是机器级资源，不随项目复制
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
# 标定结果绑定相机/安装位（calib_profile），与数据集无关，保持全局
CALIB_ROOT = PROJECT_ROOT


def data_scope():
    """数据根标识：旧布局为 legacy，项目取目录名（安全字符）。"""
    if os.path.abspath(DATA_ROOT) == os.path.abspath(PROJECT_ROOT):
        return "legacy"
    name = os.path.basename(DATA_ROOT.rstrip("\\/")) or "project"
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name) or "project"


def current_project_name():
    """UI 显示用：当前进程实际使用的数据根名称，旧布局返回 None。"""
    if os.path.abspath(DATA_ROOT) == os.path.abspath(PROJECT_ROOT):
        return None
    return os.path.basename(DATA_ROOT.rstrip("\\/")) or DATA_ROOT


def load_class_names(yaml_path=None):
    """按索引顺序返回 dataset.yaml 的类别名列表（类别唯一权威来源）。"""
    import yaml

    path = yaml_path or DATASET_YAML
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    names = cfg.get("names")
    if isinstance(names, (list, tuple)):
        ordered = [str(item).strip() for item in names]
    elif isinstance(names, dict):
        pairs = sorted((int(key), str(value).strip())
                       for key, value in names.items())
        ids = [key for key, _ in pairs]
        if ids != list(range(len(ids))):
            raise ValueError("dataset.yaml 的类别 ID 必须从 0 开始连续排列")
        ordered = [name for _, name in pairs]
    else:
        raise ValueError("dataset.yaml 缺少 names")
    if not ordered or any(not name for name in ordered):
        raise ValueError("dataset.yaml 的类别名不能为空")
    if len(set(ordered)) != len(ordered):
        raise ValueError("dataset.yaml 的类别名不能重复")
    return ordered

# ============ 相机配置 ============
# RealSense D435
REALSENSE_RGB_RES = (1280, 720)  # 宽, 高
REALSENSE_FPS = 30

# 2D工业相机：型号/索引/分辨率/曝光已迁移到 config/cameras.json
# （由 src/cameras/camera_registry.py 解析，此处不再保留常量副本）

# ============ YOLO配置 ============
YOLO_MODEL = "yolov8n.pt"  # nano版，速度优先
YOLO_CONF = 0.5  # 置信度阈值
YOLO_IMG_SZ = 640  # 输入尺寸
YOLO_BATCH = 16  # 训练batch
YOLO_EPOCHS = 100  # 训练轮数

# ============ 3D分割配置 ============
VOXEL_SIZE = 0.005  # 体素大小(米)
RANSAC_DIST_THRESHOLD = 0.01  # RANSAC平面分割距离阈值
DBSCAN_EPS = 0.02  # DBSCAN邻域半径(米)
DBSCAN_MIN_POINTS = 100  # DBSCAN最小点数

# ============ ROI配置 (工作区域，单位米) ============
ROI_X_MIN = -0.3
ROI_X_MAX = 0.3
ROI_Y_MIN = -0.2
ROI_Y_MAX = 0.2
ROI_Z_MIN = 0.05  # 桌面高度以上
ROI_Z_MAX = 0.3
