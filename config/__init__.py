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

import os
import sys

# ============ 路径配置（自动定位项目根目录） ============
# 打包为 exe 后，资源根目录 = exe 所在目录（weights/calibration_data/dataset 等外置在 exe 同级）
if getattr(sys, "frozen", False):
    PROJECT_ROOT = os.path.dirname(os.path.abspath(sys.executable))
else:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")  # 标定结果存放目录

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

# ============ 类别定义 ============
# 与 weights/<MMDD>[_N]/best.pt 内嵌 names 完全一致（顺序=索引，来源 dataset/dataset.yaml）
# 已核对 weights/0817、weights/0817_1 两个 checkpoint 的 names 与本表同序
# 2026-08-17: 删 pen/earbuds，新增 bottle/green/red/white（高度不一新物品），共 9 类
# ⚠ 旧 best.pt 类别表已失效，标注完全部新图后必须重新训练
CLASS_NAMES = {
    0: "blue_cube",
    1: "green_cube",
    2: "red_cube",
    3: "yellow_cube",
    4: "box",
    5: "bottle",
    6: "green",
    7: "red",
    8: "white",
}
