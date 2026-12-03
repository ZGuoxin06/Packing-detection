# -*- coding: utf-8 -*-
"""
睿抗机器人大赛 2026 - YOLOv8 训练脚本
=====================================
用途: 训练YOLOv8模型，识别比赛道具

比赛角色:
    - 任务三: 训练图案识别模型
    - 必须离线训练（比赛无网络）

使用方式:
    python -m src.data.train dataset/dataset.yaml
    python -m src.data.train dataset/dataset.yaml --epochs 200 --batch 8 --imgsz 640

输出:
    weights/<MMDD>/best.pt                - 最佳权重（当天月日命名）
    weights/<MMDD>_N/best.pt              - 当天重复训练依次 _1/_2/...

关键参数 (config/__init__.py):
    - YOLO_EPOCHS: 100 (训练轮数)
    - YOLO_BATCH: 16 (批次大小)
    - workers=0: Windows必须设为0

监控指标:
    - mAP@0.5 > 0.85 (合格)
"""

import os
import shutil
import sys
import time

from ultralytics import YOLO

# 将项目根目录加入模块搜索路径（本文件位于 src/data/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import (DATA_ROOT, DATASET_DIR, PROJECT_ROOT, WEIGHTS_DIR,
                    YOLO_MODEL, YOLO_EPOCHS, YOLO_BATCH, YOLO_IMG_SZ)


def _resolve_model_path(model_name):
    """权重名 → 绝对路径：数据根 → 代码根 → 原样交给 ultralytics 下载。"""
    name = str(model_name or YOLO_MODEL).strip()
    if os.path.isabs(name) or os.path.exists(name):
        return name
    for base in (DATA_ROOT, PROJECT_ROOT):
        candidate = os.path.join(base, name)
        if os.path.isfile(candidate):
            return candidate
    return name


def _today_tag():
    return time.strftime("%m%d")


def _new_run_name():
    base = _today_tag()
    if not os.path.isdir(os.path.join(WEIGHTS_DIR, base)):
        return base
    i = 1
    while os.path.isdir(os.path.join(WEIGHTS_DIR, f"{base}_{i}")):
        i += 1
    return f"{base}_{i}"


def train_yolo(data_yaml=None, model_name=None, epochs=None, batch=None,
               imgsz=None, run_name=None):
    """
    训练YOLO模型

    Args:
        data_yaml: 数据集配置文件路径
        model_name: 模型权重（覆盖 YOLO_MODEL）
        epochs: 训练轮数（覆盖 YOLO_EPOCHS）
        batch: 批量大小（覆盖 YOLO_BATCH）
        imgsz: 输入尺寸（覆盖 YOLO_IMG_SZ）
    """
    # 加载预训练模型
    model = YOLO(_resolve_model_path(model_name))

    # 如果没有指定data_yaml,使用默认路径
    if data_yaml is None:
        data_yaml = os.path.join(DATASET_DIR, "dataset.yaml")
    elif not os.path.isabs(data_yaml):
        candidate = os.path.join(DATA_ROOT, data_yaml)
        if os.path.isfile(candidate):
            data_yaml = candidate

    # 确保输出目录存在
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    # 自动选择设备: 有可用 CUDA 内核才用 GPU，否则回落 CPU
    # (RTX 50 系 Blackwell sm_100/120 需 torch>=2.7 cu126/cu128，旧 torch 会报 no kernel image)
    import torch as _torch

    def _pick_device():
        if not _torch.cuda.is_available():
            return "cpu"
        major, _ = _torch.cuda.get_device_capability(0)
        ver = tuple(int(x) for x in _torch.__version__.split("+")[0].split(".")[:2])
        if major >= 10 and ver < (2, 7):
            print(f"警告: torch {_torch.__version__} 不支持 Blackwell GPU (sm_{major}00)，回落 CPU")
            return "cpu"
        return "0"

    device = _pick_device()
    print(f"使用设备: {device}")

    use_epochs = epochs or YOLO_EPOCHS
    use_batch = batch or YOLO_BATCH
    use_imgsz = imgsz or YOLO_IMG_SZ
    run = run_name or _new_run_name()

    # 开始训练
    print(f"开始训练...")
    print(f"数据集: {data_yaml}")
    print(f"轮数: {use_epochs}")
    print(f"Batch: {use_batch}")
    print(f"imgsz: {use_imgsz}")
    print(f"输出实验名: {run}")

    results = model.train(
        data=data_yaml,
        epochs=use_epochs,
        batch=use_batch,
        imgsz=use_imgsz,
        device=device,
        project=os.path.abspath(WEIGHTS_DIR),
        name=run,
        exist_ok=False,
        patience=20,
        save=True,
        plots=True,
        workers=0,
        verbose=True,
    )

    print(f"\n训练完成!")

    run_dir = os.path.join(WEIGHTS_DIR, run)
    w_dir = os.path.join(run_dir, "weights")
    for name in ("best.pt", "last.pt"):
        src = os.path.join(w_dir, name)
        if os.path.exists(src):
            shutil.move(src, os.path.join(run_dir, name))
    try:
        os.rmdir(w_dir)
    except OSError:
        pass

    print(f"最佳权重: {run_dir}/best.pt")
    print(f"最后权重: {run_dir}/last.pt")

    return model, run


def export_model(model_path, format="onnx"):
    """
    导出模型

    Args:
        model_path: 模型路径
        format: 导出格式 (onnx, torchscript, etc.)
    """
    model = YOLO(model_path)

    export_path = model.export(format=format)
    print(f"模型已导出: {export_path}")

    return export_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLO 训练")
    parser.add_argument("data_yaml", nargs="?", default=None,
                        help="数据集 yaml 路径（默认 dataset/dataset.yaml）")
    parser.add_argument("--model", default=None, help="模型权重（覆盖 YOLO_MODEL）")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch", type=int, default=None, help="批量大小")
    parser.add_argument("--imgsz", type=int, default=None, help="输入尺寸")
    args = parser.parse_args()

    model, run_name = train_yolo(args.data_yaml, model_name=args.model,
                                 epochs=args.epochs, batch=args.batch,
                                 imgsz=args.imgsz)

    best_model = os.path.join(WEIGHTS_DIR, run_name, "best.pt")
    if os.path.exists(best_model):
        export_model(best_model, format="onnx")