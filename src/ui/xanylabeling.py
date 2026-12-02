# -*- coding: utf-8 -*-
"""X-AnyLabeling 外部工具的启动配置。"""

import os
import re
import shutil
from dataclasses import dataclass

import yaml

from config import PROJECT_ROOT, YOLO_IMG_SZ
from src.data.build_dataset import load_class_map


DEFAULT_EXECUTABLE = (
    r"D:\Anaconda\envs\xanylabel\Scripts\anylabeling.exe"
)


@dataclass(frozen=True)
class LaunchConfig:
    args: list[str]
    env: dict[str, str]
    profile_dir: str
    annotation_dir: str
    app_config_path: str
    model_config_path: str
    labels_path: str
    log_path: str
    display_name: str


def list_onnx_models(root=None):
    root = os.path.abspath(root or PROJECT_ROOT)
    weights_dir = os.path.join(root, "weights")
    models = []
    if os.path.isdir(weights_dir):
        for name in os.listdir(weights_dir):
            path = os.path.join(weights_dir, name, "best.onnx")
            if os.path.isfile(path):
                models.append((os.path.getmtime(path), path))
    models.sort(key=lambda item: (-item[0], item[1]))
    return [path for _, path in models]


def default_executable(env=None):
    env = os.environ if env is None else env
    configured = env.get("XANYLABELING_EXE", "").strip()
    if configured:
        return os.path.expandvars(os.path.expanduser(configured))
    on_path = shutil.which("anylabeling")
    if on_path:
        return on_path
    if os.path.isfile(DEFAULT_EXECUTABLE):
        return DEFAULT_EXECUTABLE
    return ""


def ordered_class_names(root=None):
    root = os.path.abspath(root or PROJECT_ROOT)
    yaml_path = os.path.join(root, "dataset", "dataset.yaml")
    name2id = load_class_map(yaml_path)
    ids = sorted(name2id.values())
    if ids != list(range(len(ids))):
        raise ValueError("dataset.yaml 的类别 ID 必须从 0 开始连续排列")
    names = [name for name, _ in sorted(name2id.items(), key=lambda item: item[1])]
    if not names or len(set(names)) != len(names):
        raise ValueError("dataset.yaml 的类别名不能为空或重复")
    return names


def _model_identity(model_path):
    run_name = os.path.basename(os.path.dirname(model_path))
    if not run_name:
        run_name = os.path.splitext(os.path.basename(model_path))[0]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", run_name).strip("_") or "custom"
    return slug, f"GeYolo {run_name} YOLO ONNX"


def _write_yaml(path, data):
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)


def prepare_launch(executable, model_path=None, root=None):
    root = os.path.abspath(root or PROJECT_ROOT)
    executable = os.path.abspath(os.path.expanduser(executable))
    if not os.path.isfile(executable):
        raise FileNotFoundError(f"未找到 X-AnyLabeling: {executable}")
    if model_path:
        model_path = os.path.abspath(os.path.expanduser(model_path))
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"未找到 ONNX 模型: {model_path}")

    classes = ordered_class_names(root)
    work_dir = os.path.join(root, "output", "xanylabeling")
    profile_dir = os.path.join(work_dir, "profile")
    annotation_dir = os.path.join(root, "dataset", "labels_xanylabel")
    images_dir = os.path.join(root, "dataset", "images")
    labels_path = os.path.join(profile_dir, "labels.txt")
    app_config_path = os.path.join(profile_dir, "app_config.yaml")
    log_path = os.path.join(work_dir, "xanylabeling.log")
    os.makedirs(profile_dir, exist_ok=True)
    os.makedirs(annotation_dir, exist_ok=True)

    with open(labels_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(classes) + "\n")

    model_config_path = ""
    custom_models = []
    if model_path:
        slug, display_name = _model_identity(model_path)
        model_dir = os.path.join(profile_dir, "models", slug)
        os.makedirs(model_dir, exist_ok=True)
        model_config_path = os.path.join(model_dir, "config.yaml")
        _write_yaml(model_config_path, {
            "type": "yolov8",
            "name": f"getyolo_{slug}_yolov8_onnx",
            "display_name": display_name,
            "model_path": model_path,
            "input_width": YOLO_IMG_SZ,
            "input_height": YOLO_IMG_SZ,
            "score_threshold": 0.25,
            "nms_threshold": 0.7,
            "confidence_threshold": 0.25,
            "classes": classes,
        })
        custom_models.append({
            "name": f"getyolo_{slug}_yolov8_onnx",
            "display_name": display_name,
            "config_file": model_config_path,
            "last_used": 9999999999,
        })
    else:
        display_name = "纯手工标注（无预标注模型）"

    _write_yaml(app_config_path, {"custom_models": custom_models})

    args = [
        executable,
        images_dir,
        "--labels", labels_path,
        "--validatelabel", "exact",
        "--autosave",
        "--nodata",
        "--output", annotation_dir,
        "--config", app_config_path,
        "--logger-level", "info",
    ]
    env = {
        "USERPROFILE": profile_dir,
        "HOME": profile_dir,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    return LaunchConfig(
        args=args,
        env=env,
        profile_dir=profile_dir,
        annotation_dir=annotation_dir,
        app_config_path=app_config_path,
        model_config_path=model_config_path,
        labels_path=labels_path,
        log_path=log_path,
        display_name=display_name,
    )
