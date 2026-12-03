# -*- coding: utf-8 -*-
"""把旧布局数据复制到 projects/<name>/（默认只复制，不删除原文件）。

用法:
    python scripts/migrate_to_projects.py --name cubes --dry-run
    python scripts/migrate_to_projects.py --name cubes
    python scripts/migrate_to_projects.py --name cubes --activate

迁移内容:
    dataset/ weights/

标定结果绑定相机与 calib_profile，属于机器级资源，不迁移。
X-AnyLabeling 的 anylabeling_data 是模型缓存（可重新下载），
会从 output/xanylabeling/profile/ 移到 output/xanylabeling/home/。
"""

import argparse
import datetime
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import OUTPUT_DIR, PROJECTS_DIR, PROJECT_ROOT  # noqa: E402
from src import project_manager  # noqa: E402

DIRS = ("dataset", "weights")


def _write_meta(dest, name):
    path = os.path.join(dest, "project.json")
    if os.path.exists(path):
        return
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({
            "name": name,
            "description": "migrated from legacy layout",
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "schema": 1,
        }, handle, ensure_ascii=False, indent=2)


def _move_model_cache(dry_run):
    old_cache = os.path.join(OUTPUT_DIR, "xanylabeling", "profile",
                             "anylabeling_data")
    new_cache = os.path.join(OUTPUT_DIR, "xanylabeling", "home",
                             "anylabeling_data")
    if not os.path.isdir(old_cache):
        print("[缓存] 未发现旧模型缓存，跳过")
        return
    if os.path.exists(new_cache):
        print("[缓存] 新位置已存在，跳过")
        return
    print(f"[缓存] {old_cache} -> {new_cache}")
    if dry_run:
        return
    os.makedirs(os.path.dirname(new_cache), exist_ok=True)
    shutil.move(old_cache, new_cache)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="cubes", help="项目名")
    parser.add_argument("--source", default=PROJECT_ROOT, help="旧布局根目录")
    parser.add_argument("--projects-dir", default=PROJECTS_DIR,
                        help="projects 目录")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划")
    parser.add_argument("--activate", action="store_true",
                        help="迁移后设为当前项目")
    args = parser.parse_args(argv)

    try:
        name = project_manager.validate_name(args.name)
    except project_manager.ProjectError as exc:
        parser.error(str(exc))

    source = os.path.abspath(args.source)
    projects_dir = os.path.abspath(args.projects_dir)
    dest = os.path.join(projects_dir, name)
    if args.activate and projects_dir != os.path.abspath(PROJECTS_DIR):
        parser.error("--activate 只能用于默认 projects 目录")

    source_yaml = os.path.join(source, "dataset", "dataset.yaml")
    if not os.path.isfile(source_yaml):
        parser.error(f"旧布局缺少 dataset/dataset.yaml: {source_yaml}")
    if os.path.isdir(dest) and any(os.scandir(dest)):
        parser.error(f"目标已存在且非空: {dest}")

    print(f"源: {source}")
    print(f"目标: {dest}")
    for dirname in DIRS:
        if os.path.isdir(os.path.join(source, dirname)):
            print(f"[复制] {dirname}/")
    print("[确保] dataset/labels_xanylabel/")
    print("[说明] 标定结果（config/calibration_results、calibration_data、"
          "根目录 handeye_calibration.npy）保持全局，不迁移")
    if os.path.abspath(source) == os.path.abspath(PROJECT_ROOT):
        _move_model_cache(args.dry_run)
    else:
        print("[缓存] 非默认源，跳过模型缓存迁移")

    if args.dry_run:
        print("\n[dry-run] 未写入任何文件")
        return 0

    os.makedirs(dest, exist_ok=True)
    for dirname in DIRS:
        src = os.path.join(source, dirname)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(dest, dirname),
                            dirs_exist_ok=True)
    os.makedirs(os.path.join(dest, "dataset", "labels_xanylabel"),
                exist_ok=True)
    _write_meta(dest, name)

    if args.activate:
        project_manager.set_active(name, projects_dir=projects_dir)
        print(f"\n已设为当前项目: {name}")
    print("\n完成（原目录未删除）。验证无误后可手动删除旧 dataset/ 与 weights/。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
