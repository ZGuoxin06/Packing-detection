# -*- coding: utf-8 -*-
"""把外部数据集复制到当前项目 dataset/ 下。

支持两种源布局：
1. <source>/images + <source>/labels (+ <source>/labels_xanylabel)
2. 扁平目录：图片、XML/JSON 同目录

只复制，不删除源文件；目标已有同名文件时跳过。
"""

import os
import shutil
from dataclasses import dataclass, field

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class ImportResult:
    images: int = 0
    xml: int = 0
    json: int = 0
    txt: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)

    def summary(self):
        text = (
            f"导入图片 {self.images} 张，VOC XML {self.xml} 个，"
            f"X JSON {self.json} 个，YOLO TXT {self.txt} 个；"
            f"跳过同名/重复 {self.skipped} 个")
        if self.txt:
            text += ("\n注意：YOLO TXT 已复制到 labels/，但当前「整理数据集」"
                     "只读 XML，需先转换后才能训练。")
        if self.errors:
            text += "\n错误：" + "；".join(self.errors[:5])
        return text


def _list_files(folder, exts, recursive):
    if not os.path.isdir(folder):
        return []
    found = []
    if recursive:
        for base, _dirs, names in os.walk(folder):
            for name in sorted(names):
                if name.lower().endswith(exts):
                    found.append(os.path.join(base, name))
    else:
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and name.lower().endswith(exts):
                found.append(path)
    return found


def plan_import(source):
    """扫描源目录，返回 (images, xmls, jsons, txts) 四个文件列表。"""
    source = os.path.abspath(source)
    images = _list_files(os.path.join(source, "images"), IMG_EXTS, True)
    if not images:
        images = _list_files(source, IMG_EXTS, False)

    labels_root = os.path.join(source, "labels")
    if os.path.isdir(labels_root):
        xmls = _list_files(labels_root, (".xml",), True)
        txts = _list_files(labels_root, (".txt",), True)
    else:
        xmls = _list_files(source, (".xml",), False)
        txts = _list_files(source, (".txt",), False)

    json_root = os.path.join(source, "labels_xanylabel")
    if os.path.isdir(json_root):
        jsons = _list_files(json_root, (".json",), True)
    else:
        jsons = _list_files(source, (".json",), False)
    return images, xmls, jsons, txts


def _copy_files(files, dest_dir, result, attr):
    os.makedirs(dest_dir, exist_ok=True)
    existing = set(os.listdir(dest_dir))
    for path in files:
        name = os.path.basename(path)
        if name in existing:
            result.skipped += 1
            continue
        try:
            shutil.copy2(path, os.path.join(dest_dir, name))
        except OSError as exc:
            result.errors.append(f"{name}: {exc}")
            continue
        existing.add(name)
        setattr(result, attr, getattr(result, attr) + 1)


def import_dataset(source, dataset_dir):
    images, xmls, jsons, txts = plan_import(source)
    result = ImportResult()
    _copy_files(images, os.path.join(dataset_dir, "images"), result, "images")
    _copy_files(xmls, os.path.join(dataset_dir, "labels"), result, "xml")
    _copy_files(txts, os.path.join(dataset_dir, "labels"), result, "txt")
    _copy_files(jsons, os.path.join(dataset_dir, "labels_xanylabel"),
                result, "json")
    return result
