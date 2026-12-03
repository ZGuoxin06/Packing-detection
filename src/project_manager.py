# -*- coding: utf-8 -*-
"""项目目录管理：新建/列举/切换/重命名/删除。

项目布局固定为：
    projects/<name>/
        project.json
        dataset/{dataset.yaml, images/, labels/, labels_xanylabel/}
        weights/

标定结果绑定相机与 calib_profile，属于机器级资源，不放进项目目录。
数据迁移见 scripts/migrate_to_projects.py，本模块不做迁移。
"""

import datetime
import json
import os
import re
import shutil

import yaml

from config import ACTIVE_PROJECT_FILE, PROJECTS_DIR

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_SUBDIRS = (
    ("dataset", "images"),
    ("dataset", "labels"),
    ("dataset", "labels_xanylabel"),
    ("weights",),
)


class ProjectError(ValueError):
    """项目操作失败（名称非法、已存在、不存在等）。"""


def validate_name(name):
    name = str(name or "").strip()
    if not NAME_RE.match(name):
        raise ProjectError("项目名只能包含字母、数字、下划线、短横线，长度 1-32")
    return name


def project_dir(name, projects_dir=None):
    return os.path.join(projects_dir or PROJECTS_DIR, validate_name(name))


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _read_classes(yaml_path):
    with open(yaml_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    names = cfg.get("names")
    if isinstance(names, dict):
        return [str(names[key]).strip()
                for key in sorted(names, key=lambda item: int(item))]
    if isinstance(names, (list, tuple)):
        return [str(item).strip() for item in names]
    return []


def clean_classes(classes):
    cleaned = []
    for item in classes:
        name = str(item).strip()
        if not name:
            raise ProjectError("类别名不能为空")
        cleaned.append(name)
    if not cleaned:
        raise ProjectError("类别表不能为空")
    if len(set(cleaned)) != len(cleaned):
        raise ProjectError("类别名不能重复")
    return cleaned


def write_dataset_yaml(path, classes):
    """写类别表；约束与项目制一致（只追加、不插队）。"""
    classes = clean_classes(classes)
    header = (
        "# 项目类别表（唯一权威来源）\n"
        "# 新增类别只能追加在末尾，不能插队，否则已有标注索引会整体错位\n"
    )
    data = {
        "path": "./dataset",
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for index, name in enumerate(classes)},
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(header)
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)


def _write_meta(path, name, description=""):
    _write_json(path, {
        "name": name,
        "description": str(description or ""),
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "schema": 1,
    })


def list_projects(projects_dir=None):
    root = projects_dir or PROJECTS_DIR
    if not os.path.isdir(root):
        return []
    projects = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not NAME_RE.match(name) or not os.path.isdir(path):
            continue
        meta = _read_json(os.path.join(path, "project.json")) or {}
        try:
            classes = _read_classes(os.path.join(path, "dataset", "dataset.yaml"))
        except (OSError, ValueError, yaml.YAMLError):
            classes = []
        projects.append({
            "name": name,
            "path": path,
            "description": str(meta.get("description", "")),
            "created_at": str(meta.get("created_at", "")),
            "classes": classes,
        })
    return projects


def create_project(name, classes, description="", projects_dir=None):
    name = validate_name(name)
    cleaned = clean_classes(classes)
    path = os.path.join(projects_dir or PROJECTS_DIR, name)
    if os.path.exists(path):
        raise ProjectError(f"项目已存在: {name}")
    for parts in _SUBDIRS:
        os.makedirs(os.path.join(path, *parts), exist_ok=True)
    write_dataset_yaml(os.path.join(path, "dataset", "dataset.yaml"), cleaned)
    _write_meta(os.path.join(path, "project.json"), name, description)
    return path


def project_info(name, projects_dir=None):
    path = project_dir(name, projects_dir)
    if not os.path.isdir(path):
        raise ProjectError(f"项目不存在: {name}")
    meta = _read_json(os.path.join(path, "project.json")) or {}
    return {
        "name": name,
        "path": path,
        "description": str(meta.get("description", "")),
        "created_at": str(meta.get("created_at", "")),
        "classes": _read_classes(os.path.join(path, "dataset", "dataset.yaml")),
    }


def update_project(name, description=None, classes=None, projects_dir=None):
    """更新项目备注与类别表；类别顺序是否安全由调用方确认。"""
    cleaned = clean_classes(classes) if classes is not None else None
    info = project_info(name, projects_dir)
    meta_path = os.path.join(info["path"], "project.json")
    meta = _read_json(meta_path) or {}
    meta["name"] = name
    if description is not None:
        meta["description"] = str(description)
    _write_json(meta_path, meta)
    if cleaned is not None:
        write_dataset_yaml(
            os.path.join(info["path"], "dataset", "dataset.yaml"), cleaned)
    return info["path"]


def active_name(projects_dir=None, active_file=None):
    data = _read_json(active_file or ACTIVE_PROJECT_FILE) or {}
    name = str(data.get("active", "")).strip()
    if name and os.path.isdir(os.path.join(projects_dir or PROJECTS_DIR, name)):
        return name
    return None


def set_active(name, projects_dir=None, active_file=None):
    name = validate_name(name)
    path = os.path.join(projects_dir or PROJECTS_DIR, name)
    if not os.path.isdir(path):
        raise ProjectError(f"项目不存在: {name}")
    _write_json(active_file or ACTIVE_PROJECT_FILE, {"active": name})
    return name


def rename_project(old_name, new_name, projects_dir=None, active_file=None):
    old_name = validate_name(old_name)
    new_name = validate_name(new_name)
    if old_name == new_name:
        return os.path.join(projects_dir or PROJECTS_DIR, new_name)
    old_path = os.path.join(projects_dir or PROJECTS_DIR, old_name)
    new_path = os.path.join(projects_dir or PROJECTS_DIR, new_name)
    if not os.path.isdir(old_path):
        raise ProjectError(f"项目不存在: {old_name}")
    if os.path.exists(new_path):
        raise ProjectError(f"项目已存在: {new_name}")
    was_active = active_name(projects_dir, active_file) == old_name
    os.rename(old_path, new_path)
    meta_path = os.path.join(new_path, "project.json")
    meta = _read_json(meta_path) or {}
    meta["name"] = new_name
    _write_json(meta_path, meta)
    if was_active:
        set_active(new_name, projects_dir, active_file)
    return new_path


def delete_project(name, projects_dir=None, active_file=None):
    name = validate_name(name)
    if active_name(projects_dir, active_file) == name:
        raise ProjectError("当前项目不能删除，请先切换到其它项目")
    path = os.path.join(projects_dir or PROJECTS_DIR, name)
    if not os.path.isdir(path):
        raise ProjectError(f"项目不存在: {name}")
    shutil.rmtree(path)
    return path
