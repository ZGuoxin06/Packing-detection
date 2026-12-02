#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT"

PYTHON="${GETYOLO_PYTHON:-python3.10}"
PIP_INDEX="${PIP_INDEX_URL:-https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "[错误] 未找到 $PYTHON；Ubuntu 22.04 请安装 python3.10 和 python3.10-venv。" >&2
  exit 1
fi
if ! "$PYTHON" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 10))'; then
  echo "[错误] GeYolo 当前基线要求 Python 3.10。" >&2
  exit 1
fi

if [ ! -x "$ROOT/.venv/bin/python" ]; then
  "$PYTHON" -m venv "$ROOT/.venv"
fi
PY="$ROOT/.venv/bin/python"

"$PY" -m pip install -U pip -i "$PIP_INDEX"

if [ "${GETYOLO_TORCH:-cpu}" = "cuda" ]; then
  "$PY" -m pip install -r "$ROOT/requirements.txt" -i "$PIP_INDEX"
  "$PY" -m pip install torch==2.12.1+cu126 torchvision==0.27.1+cu126 \
    --index-url https://download.pytorch.org/whl/cu126
else
  "$PY" -m pip install -r "$ROOT/requirements-linux.txt" -i "$PIP_INDEX"
fi

"$PY" - <<'PY'
import importlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

modules = ("PyQt5", "PyQt5.QtWebEngineWidgets", "cv2", "numpy", "scipy",
           "ultralytics", "pyrealsense2", "yaml", "torch")
for name in modules:
    importlib.import_module(name)
import torch
print(f"[OK] Python {platform.python_version()} | torch {torch.__version__} | CUDA {torch.cuda.is_available()}")
print("[OK] RealSense Python 模块可导入")
if platform.system() == "Linux":
    rules = []
    rules_dir = Path("/etc/udev/rules.d")
    if rules_dir.is_dir():
        for rule in rules_dir.glob("*.rules"):
            try:
                text = rule.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "realsense" in text.lower() or "8086" in text.lower():
                rules.append(str(rule))
    print(f"[{'OK' if rules else '警告'}] RealSense udev 规则：" +
          ("；".join(rules) if rules else "未检测到，请安装官方 RealSense 规则"))
    try:
        import grp
        group_names = {grp.getgrgid(gid).gr_name for gid in os.getgroups()}
    except (ImportError, KeyError, OSError):
        group_names = set()
    if os.geteuid() == 0:
        print("[信息] 当前为 root；正常工作台建议使用普通用户并配置 USB 权限。")
    elif group_names.intersection({"plugdev", "dialout"}):
        print("[OK] 当前用户已加入常见 USB 设备组")
    else:
        print("[警告] 当前用户可能缺少 USB 设备权限；请检查 plugdev/dialout 组和 udev 规则。")

root = Path.cwd()
hik = os.environ.get("GETYOLO_MVS_PYTHON", "/opt/MVS/Samples/64/Python/MvImport")
print(f"[信息] 海康 Linux SDK：{hik}（{'已配置' if Path(hik).is_dir() else '未配置，相机将不可用'}）")

if platform.machine() != "x86_64":
    print("[警告] 当前架构不是 x86-64，随包 Pallas SDK 不可用。")
else:
    libraries = list((root / "sdk" / "X86_Linux").rglob("libPallasSDK.so"))
    if not libraries:
        print("[警告] 未找到 libPallasSDK.so。")
    for library in libraries:
        if not os.access(library, os.X_OK):
            print(f"[警告] Pallas 库无执行权限：{library}；可运行 chmod +x。")
        if shutil.which("ldd"):
            result = subprocess.run(["ldd", str(library)], capture_output=True, text=True)
            missing = [line for line in result.stdout.splitlines() if "not found" in line]
            if missing:
                print("[警告] Pallas 缺少依赖：" + "；".join(missing))
PY

echo
echo "[完成] 运行 ./启动工作台.sh 启动；脚本不会自动连接相机或机械臂。"
