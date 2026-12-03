# -*- coding: utf-8 -*-
"""把 X-AnyLabeling 的 LabelMe JSON 转换为项目使用的 Pascal VOC XML。"""

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from config import DATA_ROOT
from src.data.build_dataset import load_class_map


@dataclass
class ConversionResult:
    converted: int = 0
    skipped_existing: int = 0
    empty: int = 0
    ignored_shapes: int = 0
    ignored_classes: int = 0
    clamped_shapes: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self):
        return not self.errors

    def summary(self):
        return (
            f"转换 {self.converted} 个，跳过已有 {self.skipped_existing} 个，"
            f"空标注 {self.empty} 个，忽略非检测形状 {self.ignored_shapes} 个，"
            f"忽略未知类别 {self.ignored_classes} 个，"
            f"裁剪越界框 {self.clamped_shapes} 个"
        )


def _number(value):
    if isinstance(value, bool):
        raise ValueError("布尔值不能作为坐标")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("坐标必须是有限数值")
    return number


def _shape_box(shape, width, height):
    shape_type = shape.get("shape_type")
    if shape_type not in ("rectangle", "polygon"):
        return None
    points = shape.get("points")
    minimum_points = 2 if shape_type == "rectangle" else 3
    if not isinstance(points, list) or len(points) < minimum_points:
        raise ValueError(f"{shape_type} 至少需要 {minimum_points} 个点")
    xy = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("点的格式必须为 [x, y]")
        xy.append((_number(point[0]), _number(point[1])))

    raw = (
        min(point[0] for point in xy),
        min(point[1] for point in xy),
        max(point[0] for point in xy),
        max(point[1] for point in xy),
    )
    clamped = (
        min(width, max(0, raw[0])),
        min(height, max(0, raw[1])),
        min(width, max(0, raw[2])),
        min(height, max(0, raw[3])),
    )
    box = (
        math.floor(clamped[0]),
        math.floor(clamped[1]),
        math.ceil(clamped[2]),
        math.ceil(clamped[3]),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        return (), clamped != raw
    return box, clamped != raw


def _voc_tree(base, image_path, width, height, objects):
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "images"
    ET.SubElement(root, "filename").text = base + ".jpg"
    ET.SubElement(root, "path").text = image_path
    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "GeYolo"
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"
    for label, x1, y1, x2, y2 in objects:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = label
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(x1)
        ET.SubElement(bndbox, "ymin").text = str(y1)
        ET.SubElement(bndbox, "xmax").text = str(x2)
        ET.SubElement(bndbox, "ymax").text = str(y2)
    return ET.ElementTree(root)


def convert_directory(input_dir=None, output_dir=None, root=None,
                      overwrite=False, dry_run=False, ignore_unknown=False):
    root = os.path.abspath(root or DATA_ROOT)
    dataset_dir = os.path.join(root, "dataset")
    input_dir = input_dir or os.path.join(dataset_dir, "labels_xanylabel")
    output_dir = output_dir or os.path.join(dataset_dir, "labels")
    if not os.path.isabs(input_dir):
        input_dir = os.path.join(root, input_dir)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(root, output_dir)
    input_dir = os.path.abspath(input_dir)
    output_dir = os.path.abspath(output_dir)
    images_dir = os.path.join(dataset_dir, "images")
    name2id = load_class_map(os.path.join(dataset_dir, "dataset.yaml"))
    result = ConversionResult()
    if not os.path.isdir(input_dir):
        result.errors.append(f"标注目录不存在: {input_dir}")
        return result

    pending = []
    for filename in sorted(os.listdir(input_dir)):
        if not filename.lower().endswith(".json"):
            continue
        json_path = os.path.join(input_dir, filename)
        base = os.path.splitext(filename)[0]
        xml_path = os.path.join(output_dir, base + ".xml")
        if os.path.exists(xml_path) and not overwrite:
            result.skipped_existing += 1
            continue
        try:
            with open(json_path, encoding="utf-8-sig") as handle:
                data = json.load(handle)
            if not isinstance(data, dict):
                raise ValueError("JSON 顶层必须是对象")
            image_path = os.path.join(images_dir, base + ".jpg")
            if not os.path.isfile(image_path):
                raise ValueError(f"缺少对应图片: dataset/images/{base}.jpg")
            width = int(data["imageWidth"])
            height = int(data["imageHeight"])
            if width <= 0 or height <= 0:
                raise ValueError("图片宽高必须大于 0")
            shapes = data.get("shapes", [])
            if not isinstance(shapes, list):
                raise ValueError("shapes 必须是列表")

            objects = []
            for index, shape in enumerate(shapes):
                if not isinstance(shape, dict):
                    raise ValueError(f"第 {index + 1} 个形状不是对象")
                label = str(shape.get("label", "")).strip()
                if label not in name2id:
                    if ignore_unknown:
                        result.ignored_classes += 1
                        continue
                    raise ValueError(f"未知类别: {label or '<空>'}")
                converted = _shape_box(shape, width, height)
                if converted is None:
                    result.ignored_shapes += 1
                    continue
                box, clamped = converted
                if clamped:
                    result.clamped_shapes += 1
                if box:
                    objects.append((label, *box))
            if not objects:
                result.empty += 1
                continue
            pending.append((xml_path, _voc_tree(
                base, image_path, width, height, objects)))
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            result.errors.append(f"{filename}: {exc}")

    if result.errors:
        return result
    if dry_run:
        result.converted = len(pending)
        return result

    if pending:
        os.makedirs(output_dir, exist_ok=True)
    for xml_path, tree in pending:
        temp_path = xml_path + ".tmp"
        tree.write(temp_path, encoding="utf-8", xml_declaration=True)
        os.replace(temp_path, xml_path)
    result.converted = len(pending)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="X-AnyLabeling JSON 目录")
    parser.add_argument("--output", help="Pascal VOC XML 输出目录")
    parser.add_argument("--root", help="项目根目录")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已有同名 XML")
    parser.add_argument("--dry-run", action="store_true",
                        help="只检查并统计，不写文件")
    parser.add_argument("--ignore-unknown", action="store_true",
                        help="跳过 dataset.yaml 之外的类别（COCO 预标注过滤用）")
    args = parser.parse_args(argv)
    result = convert_directory(
        input_dir=args.input,
        output_dir=args.output,
        root=args.root,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        ignore_unknown=args.ignore_unknown,
    )
    for error in result.errors:
        print(f"[错误] {error}", file=sys.stderr)
    print(result.summary())
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
