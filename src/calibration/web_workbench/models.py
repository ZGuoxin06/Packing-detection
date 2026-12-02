# -*- coding: utf-8 -*-
"""本地 Web 标定工作台的数据模型与原子文件工具。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CalibrationError(RuntimeError):
    """可由 Web API 直接展示的标定错误。"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def load_json(path: Path, default: Any = None) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as exc:
                raise CalibrationError(f"采集记录第 {line_number} 行损坏：{exc}") from exc
            if not isinstance(value, dict):
                raise CalibrationError(f"采集记录第 {line_number} 行不是对象")
            records.append(value)
    return records


def safe_component(value: str, fallback: str = "item") -> str:
    text = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value or ""))
    return text.strip("._") or fallback


@dataclass
class Session:
    path: Path
    workflow: str
    cameras: list[str]
    side: str = "left"
    board_pitch_mm: float = 8.0
    metadata: dict = field(default_factory=dict)

    @property
    def records_path(self) -> Path:
        return self.path / "capture_records.jsonl"

    @property
    def meta_path(self) -> Path:
        return self.path / "session_meta.json"

    @property
    def images_dir(self) -> Path:
        return self.path / "images"

    @property
    def results_dir(self) -> Path:
        return self.path / "results"

    def ensure_dirs(self) -> None:
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def records(self) -> list[dict]:
        return load_jsonl(self.records_path)

    def next_index(self) -> int:
        records = self.records()
        return max((int(record.get("index") or 0) for record in records), default=0) + 1

    def write_metadata(self) -> None:
        now = utc_now()
        previous = load_json(self.meta_path, {}) or {}
        created = previous.get("created_utc") or now
        self.metadata = {
            **previous,
            "schema_version": 1,
            "workflow": self.workflow,
            "cameras": list(self.cameras),
            "side": self.side,
            "board_pitch_mm": float(self.board_pitch_mm),
            "created_utc": created,
            "updated_utc": now,
        }
        atomic_write_json(self.meta_path, self.metadata)

    def summary(self, current: bool = False) -> dict:
        records = self.records()
        return {
            "dir": str(self.path),
            "name": self.path.name,
            "workflow": self.workflow,
            "workflow_label": self.metadata.get("workflow_label", self.workflow),
            "cameras": list(self.cameras),
            "side": self.side,
            "records": len(records),
            "photos": sum(1 for path in self.images_dir.glob("*") if path.is_file()),
            "updated_utc": self.metadata.get("updated_utc", ""),
            "has_result": any(self.results_dir.glob("*.yaml")) or any(self.results_dir.glob("*.json")),
            "current": current,
        }


@dataclass
class Solution:
    kind: str
    result: dict
    target_path: Path
    warning: str
    dataset_hash: str
    profile: str | None = None
    npy_path: Path | None = None
    stale: bool = False
