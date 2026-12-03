# -*- coding: utf-8 -*-
"""把 Pascal VOC XML 标注转成 X-AnyLabeling 的 LabelMe JSON。

用于把 labelImg（普通标注）的结果反向导入 X-AnyLabeling 继续编辑。
VOC 只有矩形，转换后 shape_type 为 rectangle。
"""

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from config import DATA_ROOT

VERSION = "0.4.43"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class XmlToJsonResult:
    converted: int = 0
    skipped_existing: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self):
        return not self.errors

    def summary(self):
        return (f"转换 {self.converted} 个，跳过已有 {self.skipped_existing} 个")


def _find_image(images_dir, filename, base):
    candidates = []
    if filename:
        candidates.append(filename)
    for ext in IMG_EXTS:
        candidates.append(base + ext)
    for name in candidates:
        path = os.path.join(images_dir, name)
        if os.path.isfile(path):
            return path
    return None


def _xml_to_json(xml_path, images_dir, output_dir):
    root = ET.parse(xml_path).getroot()
    filename = (root.findtext("filename") or "").strip()
    base = os.path.splitext(os.path.basename(xml_path))[0]
    image_path = _find_image(images_dir, filename, base)
    if image_path is None:
        raise ValueError(f"缺少对应图片: {filename or base + '.jpg'}")
    width = int(root.findtext("size/width") or 0)
    height = int(root.findtext("size/height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError("XML 缺少有效的图片宽高")

    shapes = []
    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip()
        bndbox = obj.find("bndbox")
        if not label or bndbox is None:
            continue
        try:
            x1 = float(bndbox.findtext("xmin"))
            y1 = float(bndbox.findtext("ymin"))
            x2 = float(bndbox.findtext("xmax"))
            y2 = float(bndbox.findtext("ymax"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"目标坐标无效: {label}") from exc
        shapes.append({
            "label": label,
            "points": [[x1, y1], [x2, y2]],
            "group_id": None,
            "shape_type": "rectangle",
            "flags": {},
        })

    return {
        "version": VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": os.path.relpath(image_path, output_dir),
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }


def convert_directory(input_dir=None, output_dir=None, root=None,
                      overwrite=False, dry_run=False):
    root = os.path.abspath(root or DATA_ROOT)
    dataset_dir = os.path.join(root, "dataset")
    input_dir = os.path.abspath(
        input_dir or os.path.join(dataset_dir, "labels"))
    output_dir = os.path.abspath(
        output_dir or os.path.join(dataset_dir, "labels_xanylabel"))
    images_dir = os.path.join(dataset_dir, "images")
    result = XmlToJsonResult()
    if not os.path.isdir(input_dir):
        result.errors.append(f"标注目录不存在: {input_dir}")
        return result

    pending = []
    for filename in sorted(os.listdir(input_dir)):
        if not filename.lower().endswith(".xml"):
            continue
        xml_path = os.path.join(input_dir, filename)
        base = os.path.splitext(filename)[0]
        json_path = os.path.join(output_dir, base + ".json")
        if os.path.exists(json_path) and not overwrite:
            result.skipped_existing += 1
            continue
        try:
            data = _xml_to_json(xml_path, images_dir, output_dir)
            pending.append((json_path, data))
        except (OSError, ValueError, ET.ParseError) as exc:
            result.errors.append(f"{filename}: {exc}")

    if result.errors:
        return result
    if dry_run:
        result.converted = len(pending)
        return result

    if pending:
        os.makedirs(output_dir, exist_ok=True)
    for json_path, data in pending:
        tmp_path = json_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_path, json_path)
    result.converted = len(pending)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="VOC XML 目录")
    parser.add_argument("--output", help="X JSON 输出目录")
    parser.add_argument("--root", help="项目根目录")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已有同名 JSON")
    parser.add_argument("--dry-run", action="store_true",
                        help="只检查并统计，不写文件")
    args = parser.parse_args(argv)
    result = convert_directory(
        input_dir=args.input,
        output_dir=args.output,
        root=args.root,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    for error in result.errors:
        print(f"[错误] {error}", file=sys.stderr)
    print(result.summary())
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
