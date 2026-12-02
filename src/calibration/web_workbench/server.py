# -*- coding: utf-8 -*-
"""GeYolo 本地标定 HTTP/MJPEG 服务，仅监听 loopback。"""

from __future__ import annotations

import cgi
import io
import json
import mimetypes
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from src.calibration.web_workbench.core import WorkbenchCore, _jsonable
from src.calibration.web_workbench.models import CalibrationError


MAX_BODY_BYTES = 96 * 1024 * 1024
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


class LocalCalibrationServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, core: WorkbenchCore, assets_dir: Path):
        self.core = core
        self.assets_dir = assets_dir.resolve()
        self.token = secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", 0), LocalCalibrationHandler)
        self.port = int(self.server_address[1])
        self._thread: threading.Thread | None = None
        self._stopped = threading.Event()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def url(self) -> str:
        return f"{self.base_url}/?token={self.token}"

    def start(self) -> str:
        if self._thread and self._thread.is_alive():
            return self.url
        self._stopped.clear()
        self._thread = threading.Thread(target=self.serve_forever,
                                        name="getyolo-calibration-http", daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._stopped.is_set():
            return
        self._stopped.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            self.shutdown()
        self.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self.core.shutdown()


class LocalCalibrationHandler(BaseHTTPRequestHandler):
    server: LocalCalibrationServer
    protocol_version = "HTTP/1.1"

    def log_message(self, _format, *_args):
        return

    # --------------------------------------------------------------- security
    def _host_origin_ok(self) -> bool:
        host = self.headers.get("Host", "")
        try:
            parsed_host = urlsplit("//" + host)
            host_port = parsed_host.port
        except ValueError:
            return False
        if (parsed_host.hostname not in {"127.0.0.1", "localhost", "::1"}
                or parsed_host.username is not None or parsed_host.password is not None
                or parsed_host.path or parsed_host.query or parsed_host.fragment):
            return False
        if host_port != self.server.port:
            return False
        origin = self.headers.get("Origin")
        if origin:
            try:
                parsed = urlsplit(origin)
                origin_port = parsed.port
            except ValueError:
                return False
            if (parsed.scheme != "http"
                    or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
                    or parsed.username is not None or parsed.password is not None
                    or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
                return False
            if origin_port != self.server.port:
                return False
        return True

    def _token_ok(self, query: dict[str, list[str]]) -> bool:
        supplied = self.headers.get("X-GetYolo-Token", "")
        if not supplied:
            supplied = (query.get("token") or [""])[0]
        return bool(supplied) and secrets.compare_digest(supplied, self.server.token)

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(_jsonable(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        self._send_json(status, {"ok": False, "error": message, "message": message})

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise CalibrationError("Content-Length 无效") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise CalibrationError("请求体超过 96 MB 限制")
        data = self.rfile.read(length)
        if len(data) != length:
            raise CalibrationError("请求体不完整")
        return data

    def _read_json(self) -> dict:
        data = self._read_body()
        if not data:
            return {}
        try:
            value = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise CalibrationError("JSON 请求无法解析") from exc
        if not isinstance(value, dict):
            raise CalibrationError("JSON 请求必须是对象")
        return value

    # ---------------------------------------------------------------- routing
    def do_GET(self):
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query)
        path = unquote(parsed.path)
        if not self._host_origin_ok():
            self._error(403, "Host/Origin 不允许")
            return
        if path in STATIC_FILES:
            self._serve_static(path)
            return
        if not self._token_ok(query):
            self._error(401, "本地服务令牌无效")
            return
        try:
            if path == "/api/state":
                self._send_json(200, self.server.core.state())
            elif path == "/api/sessions":
                self._send_json(200, self.server.core.list_sessions())
            elif path == "/api/joints":
                self._send_json(200, self.server.core.joints())
            elif path == "/api/result":
                self._send_json(200, self.server.core.result_text((query.get("path") or [""])[0]))
            elif path.startswith("/stream/"):
                self._serve_stream(path[len("/stream/"):])
            else:
                self._error(404, "接口不存在")
        except CalibrationError as exc:
            self._error(400, str(exc))
        except Exception as exc:
            self.server.core.log(f"GET {path} 失败：{exc}", "error")
            self._error(500, f"服务内部错误：{exc}")

    def do_POST(self):
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query)
        path = unquote(parsed.path)
        if not self._host_origin_ok():
            self._error(403, "Host/Origin 不允许")
            return
        if not self._token_ok(query):
            self._error(401, "本地服务令牌无效")
            return
        try:
            if path == "/api/import":
                self._handle_import()
                return
            payload = self._read_json()
            result = self._dispatch_post(path, payload)
            if result is None:
                self._error(404, "接口不存在")
            else:
                self._send_json(200, result)
        except CalibrationError as exc:
            self._error(400, str(exc))
        except Exception as exc:
            self.server.core.log(f"POST {path} 失败：{exc}", "error")
            self._error(500, f"服务内部错误：{exc}")

    def _dispatch_post(self, path: str, payload: dict) -> dict | None:
        core = self.server.core
        if path == "/api/select":
            return core.select(payload.get("workflow", ""), payload.get("camera_a", ""),
                               payload.get("camera_b", ""), payload.get("side", "left"))
        if path == "/api/sites":
            return core.set_sites(payload.get("site_count"), payload.get("camera_count"),
                                  payload.get("sites"))
        if path == "/api/open-folder":
            return core.open_data_folder()
        if path == "/api/session/new":
            return core.new_session()
        if path == "/api/session/open":
            return core.open_session(payload.get("path", ""))
        if path == "/api/capture":
            return core.capture()
        if path == "/api/solve":
            return core.solve()
        if path == "/api/write":
            return core.write_result(payload.get("confirm_warning") is True,
                                     str(payload.get("confirmation_token") or ""))
        if path == "/api/board":
            return core.set_board_pitch(payload.get("pitch_mm"))
        if path == "/api/rotate":
            return core.rotate_marker(str(payload.get("camera_id") or ""))
        if path == "/api/compose":
            return core.compose(str(payload.get("source") or ""), payload.get("confirm_write") is True)
        if path == "/api/camera/connect":
            ok = core.camera_hub.connect(str(payload.get("camera_id") or ""), owner="web")
            if not ok:
                raise CalibrationError("相机连接失败")
            return {"ok": True, "message": "相机已连接"}
        if path == "/api/cameras/connect":
            ids = payload.get("camera_ids")
            if not isinstance(ids, list):
                raise CalibrationError("camera_ids 必须是列表")
            return core.connect_cameras(ids)
        if path == "/api/camera/disconnect":
            disconnected = core.camera_hub.disconnect(str(payload.get("camera_id") or ""), owner="web")
            return {"ok": True, "disconnected": disconnected,
                    "message": "已断开" if disconnected else "当前页面不是相机所有者，保持连接"}
        if path == "/api/robot/connect":
            return core.connect_robot(str(payload.get("side") or ""), str(payload.get("ip") or ""))
        if path == "/api/robot/disconnect":
            return core.disconnect_robot(str(payload.get("side") or ""))
        if path == "/api/intrinsics":
            return core.set_intrinsics(str(payload.get("camera_id") or ""), payload.get("intrinsics") or {})
        if path == "/api/intrinsics/auto":
            return core.auto_intrinsics(str(payload.get("camera_id") or ""))
        if path == "/api/auto/preview":
            return core.auto_preview()
        if path == "/api/auto/simulation/start":
            return core.auto_simulation_start()
        if path == "/api/auto/simulation/cancel":
            return core.auto_simulation_cancel()
        return None

    # -------------------------------------------------------------- static/MJPEG
    def _serve_static(self, path: str) -> None:
        filename, content_type = STATIC_FILES[path]
        target = (self.server.assets_dir / filename).resolve()
        if self.server.assets_dir not in target.parents or not target.is_file():
            self._error(404, "静态资源不存在")
            return
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _serve_stream(self, camera_id: str) -> None:
        if not camera_id or "/" in camera_id or "\\" in camera_id:
            self._error(400, "相机 ID 无效")
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.close_connection = True
        try:
            while not self.server._stopped.is_set():
                jpeg = self.server.core.camera_hub.get_jpeg(camera_id)
                if jpeg is None:
                    time.sleep(0.1)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                time.sleep(1 / 15)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    # --------------------------------------------------------------- multipart
    def _handle_import(self) -> None:
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type.lower():
            raise CalibrationError("离线导入必须使用 multipart/form-data")
        body = self._read_body()
        environ = {
            "REQUEST_METHOD": "POST",
            "CONTENT_TYPE": content_type,
            "CONTENT_LENGTH": str(len(body)),
        }
        form = cgi.FieldStorage(fp=io.BytesIO(body), headers=self.headers,
                                environ=environ, keep_blank_values=True)
        images: list[tuple[str, bytes]] = []
        for field_name in ("files", "files_a", "files_b", "images"):
            values = form[field_name] if field_name in form else []
            if not isinstance(values, list):
                values = [values]
            for item in values:
                if getattr(item, "filename", None):
                    images.append((Path(item.filename).name, item.file.read()))
        pose_content = None
        if "pose" in form:
            item = form["pose"]
            pose_content = item.file.read() if getattr(item, "filename", None) else str(item.value).encode("utf-8")
        intrinsics_payload = None
        if "intrinsics" in form:
            item = form["intrinsics"]
            raw = item.file.read() if getattr(item, "filename", None) else str(item.value).encode("utf-8")
            if raw:
                intrinsics_payload = json.loads(raw.decode("utf-8-sig"))
        selection = {
            "workflow": str(form.getfirst("workflow", "") or ""),
            "camera_a": str(form.getfirst("camera_a", "") or ""),
            "camera_b": str(form.getfirst("camera_b", "") or ""),
            "side": str(form.getfirst("side", "") or ""),
        }
        pitch = form.getfirst("pitch_mm", "")
        try:
            pitch_value = float(pitch) if pitch else None
        except ValueError as exc:
            raise CalibrationError("标定板点距必须是数字") from exc
        result = self.server.core.import_offline(
            images, pose_content, intrinsics_payload,
            str(form.getfirst("euler_seq", "xyz") or "xyz"),
            selection=selection, pitch_mm=pitch_value)
        self._send_json(200, result)
