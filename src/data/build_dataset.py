# -*- coding: utf-8 -*-
"""
XML(PascalVOC) → YOLO 训练集构建脚本
======================================
把标注好的 XML 转换成 YOLO .txt 标注，并按 train/val 切分，组织成 ultralytics
标准的目录结构:

    dataset/
    ├── images/train/   labels/train/     ← 训练集
    ├── images/val/     labels/val/       ← 验证集
    └── dataset.yaml                      ← 类别定义（唯一权威来源）

用法:
    python -m src.data.build_dataset                     # 用默认标注目录
    python -m src.data.build_dataset "<其他标注目录>"

要点:
    - 类别名和索引以 dataset/dataset.yaml 的 names 为准（从小到大）
    - 转换用归一化坐标 (xc, yc, w, h)，不依赖图片绝对尺寸
    - 每轮重跑会先清空 images/{train,val} 和 labels/{train,val} 再重建
    - 未标注的图片不会进入训练集
"""

import os
import sys
import random
import shutil
import xml.etree.ElementTree as ET

import yaml  # ultralytics 依赖自带

# 代码根仅用于导入 config；数据根由 config.DATA_ROOT 统一解析
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import DATASET_DIR, DATASET_YAML  # noqa: E402

DATASET = DATASET_DIR
YAML_PATH = DATASET_YAML
IMG_SRC = os.path.join(DATASET, "images")
# 标注 XML 目录：labelImg 保存到 dataset/labels（根目录）；转换输出到 labels/train|val
ANN_DIR = os.path.join(DATASET, "labels")
VAL_RATIO = 0.2        # 验证集比例
SPLIT_SEED = 42        # 固定随机种子，切分可复现


def load_class_map(yaml_path):
    """从 dataset.yaml 读取 names: {id: name} → {name: id}"""
    with open(yaml_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, (list, tuple)):
        return {str(n).strip(): i for i, n in enumerate(names)}
    return {str(v).strip(): int(k) for k, v in names.items()}


def parse_xml(xml_path, name2id):
    """解析一个 PascalVOC XML → [(cls_id, xc, yc, w, h), ...]"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    shape = [int(root.findtext("size/width")), int(root.findtext("size/height"))]
    objs = []
    for obj in root.findall("object"):
        label = obj.findtext("name", "").strip()
        if label not in name2id:
            print(f"  [警告] 标注类别 '{label}' 不在 dataset.yaml 中，跳过: {os.path.basename(xml_path)}")
            continue
        b = obj.find("bndbox")
        x1 = float(b.findtext("xmin")); y1 = float(b.findtext("ymin"))
        x2 = float(b.findtext("xmax")); y2 = float(b.findtext("ymax"))
        w = (x2 - x1) / shape[0]
        h = (y2 - y1) / shape[1]
        xc = (x1 + x2) / 2 / shape[0]
        yc = (y1 + y2) / 2 / shape[1]
        objs.append((name2id[label], round(xc, 6), round(yc, 6), round(w, 6), round(h, 6)))
    return objs


def write_label(txt_path, objs):
    with open(txt_path, "w", encoding="utf-8") as f:
        for o in objs:
            f.write(" ".join(str(v) for v in o) + "\n")


def rebuild(split_dir):
    """清空并重建一个 split 目录"""
    if os.path.isdir(split_dir):
        shutil.rmtree(split_dir)
    os.makedirs(split_dir, exist_ok=True)


def split_train_val(entries):
    """按文件名前缀分层切分；全部为单张组时退化为全局随机切分。

    前缀分组的目的是避免某类在 val 占比失衡（曾出现 green_cube 3% /
    yellow_cube 32%）。但随机命名（如哈希文件名）会让每组只有 1 张、
    val 变成空集，此时改为全局 80/20 随机切分。
    """
    groups = {}
    for base, _objs in entries:
        prefix = base.rsplit("_", 1)[0] if "_" in base else base
        groups.setdefault(prefix, []).append(base)
    rng = random.Random(SPLIT_SEED)
    val_bases = set()
    for prefix, bases in sorted(groups.items()):
        rng.shuffle(bases)
        if len(bases) == 1:
            n_val = 0          # 单张组不进 val（该类会失去全部训练样本）
        else:
            n_val = max(1, round(len(bases) * VAL_RATIO))
        val_bases.update(bases[:n_val])
        print(f"  组 {prefix:<14} {len(bases):3d} 张 → val {n_val}")
    if not val_bases and len(entries) > 1:
        bases = [base for base, _objs in entries]
        rng.shuffle(bases)
        n_val = max(1, round(len(bases) * VAL_RATIO))
        val_bases.update(bases[:n_val])
        print(f"  文件名无共同前缀 → 全局随机切分: val {n_val}")
    return val_bases


def main():
    ann_dir = sys.argv[1] if len(sys.argv) > 1 else ANN_DIR
    name2id = load_class_map(YAML_PATH)
    print(f"类别表 ({len(name2id)} 类):")
    for name, cid in sorted(name2id.items(), key=lambda kv: kv[1]):
        print(f"  [{cid}] {name}")

    xmls = sorted(f for f in os.listdir(ann_dir) if f.lower().endswith(".xml"))
    print(f"\n找到 {len(xmls)} 个 XML: {ann_dir}")

    entries = []   # (basename, txt_content)
    for xml in xmls:
        base = os.path.splitext(xml)[0]
        objs = parse_xml(os.path.join(ann_dir, xml), name2id)
        if not objs:
            print(f"  [跳过] {xml}: 无有效标注")
            continue
        if not os.path.isfile(os.path.join(IMG_SRC, base + ".jpg")):
            print(f"  [跳过] {xml}: 缺少对应图片 {base}.jpg")
            continue
        entries.append((base, objs))
        print(f"  [OK] {base}: {len(objs)} 个目标")

    if not entries:
        print("没有可用的标注，退出")
        return

    # 切分: 按文件名前缀分层抽样；无共同前缀时由 split_train_val 兜底
    val_bases = split_train_val(entries)
    print(f"\n切分: 训练 {len(entries) - len(val_bases)} 张 / 验证 {len(val_bases)} 张")

    for part in ("train", "val"):
        rebuild(os.path.join(DATASET, "images", part))
        rebuild(os.path.join(DATASET, "labels", part))

    for base, objs in entries:
        part = "val" if base in val_bases else "train"
        shutil.copy2(os.path.join(IMG_SRC, base + ".jpg"),
                     os.path.join(DATASET, "images", part, base + ".jpg"))
        write_label(os.path.join(DATASET, "labels", part, base + ".txt"), objs)

    print("完成! 目录结构:")
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        n = len(os.listdir(os.path.join(DATASET, sub)))
        print(f"  dataset/{sub}/: {n} 个文件")
    print(f"\n下一步: python -m src.data.train dataset/dataset.yaml")


if __name__ == "__main__":
    main()