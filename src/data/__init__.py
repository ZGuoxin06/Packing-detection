# -*- coding: utf-8 -*-
"""
数据采集/训练包级 API
====================
可运行脚本（用 `python -m src.data.<名>` 或直接运行文件路径）:

    python -m src.data.collect          # YOLO 训练数据采集（相机A交互拍照）
    python -m src.data.build_dataset    # VOC(XML) → YOLO 标注转换 + train/val 切分
    python -m src.data.train            # YOLO 训练 + ONNX 导出
"""