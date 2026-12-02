#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT"

if [ -n "${GETYOLO_PYTHON:-}" ]; then
  PY="$GETYOLO_PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  echo "[错误] 未找到 .venv/bin/python，请先运行 ./安装环境.sh。" >&2
  exit 1
fi

export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
exec "$PY" "$ROOT/main_ui.py" --ai-labeling "$@"
