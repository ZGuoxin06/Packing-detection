# -*- coding: utf-8 -*-
"""TCP 页：作为客户端连接 Vision Studio(服务端)，接收数据并按自定义量定义解析保存。"""

import json
import os

from PyQt5.QtCore import QTimer
from PyQt5.QtNetwork import QTcpSocket
from PyQt5.QtWidgets import (QComboBox, QFrame, QGroupBox, QHBoxLayout, QLabel,
                             QLineEdit, QMessageBox, QPushButton, QSizePolicy,
                             QScrollArea, QTextEdit, QVBoxLayout, QWidget)

from config import PROJECT_ROOT
from src.ui.process_runner import project_root_from_env

RESULT_FILE = os.path.join(PROJECT_ROOT, "calibration_data", "tcp_fields.json")


class TCPTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.socket = QTcpSocket(self)
        self.socket.connected.connect(self._on_connected)
        self.socket.readyRead.connect(self._on_ready_read)
        self.socket.disconnected.connect(self._on_disconnected)
        self.socket.errorOccurred.connect(self._on_socket_error)
        self._buf = b""
        self._field_rows = []
        self._parse_timer = QTimer(self)
        self._parse_timer.setSingleShot(True)
        self._parse_timer.setInterval(200)
        self._parse_timer.timeout.connect(self._parse_buffer)
        self._setup_ui()
        self._add_field()
        self._load_endpoint()

    def _load_endpoint(self):
        try:
            with open(self._settings_path(), "r", encoding="utf-8") as f:
                data = json.load(f)
            address = str(data.get("address", "")).strip()
            port = int(data.get("port", 0))
        except (OSError, TypeError, ValueError, AttributeError):
            return
        if address and 1 <= port <= 65535:
            self.ip_edit.setText(address)
            self.port_edit.setText(str(port))

    def _settings_path(self):
        root = project_root_from_env() or PROJECT_ROOT
        return os.path.join(root, "config", "tcp_settings.json")

    def _save_endpoint(self):
        path = self._settings_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"address": self.ip_edit.text().strip(),
                       "port": int(self.port_edit.text().strip())},
                      f, ensure_ascii=False, indent=2)

    def _setup_ui(self):
        root = QVBoxLayout(self)

        box = QGroupBox("Vision Studio TCP")
        lay = QVBoxLayout(box)
        lay.setSpacing(4)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Vision 地址:"))
        self.ip_edit = QLineEdit("")
        r1.addWidget(self.ip_edit)
        r1.addWidget(QLabel("端口:"))
        self.port_edit = QLineEdit("")
        r1.addWidget(self.port_edit)
        self.btn_connect = QPushButton("连接 Vision")
        self.btn_connect.clicked.connect(self._connect)
        self.btn_disconnect = QPushButton("断开")
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.clicked.connect(self._disconnect)
        r1.addWidget(self.btn_connect)
        r1.addWidget(self.btn_disconnect)
        r1.addStretch(1)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("触发命令:"))
        self.trigger_edit = QLineEdit("")
        r2.addWidget(self.trigger_edit)
        self.btn_trigger = QPushButton("触发 Vision 发送")
        self.btn_trigger.setEnabled(False)
        self.btn_trigger.clicked.connect(self._trigger)
        r2.addWidget(self.btn_trigger)
        r2.addStretch(1)
        lay.addLayout(r2)

        self.status = QLabel("状态: 未连接")
        lay.addWidget(self.status)

        self.raw_box = QGroupBox("原始数据")
        self.raw_box.setCheckable(True)
        self.raw_box.setChecked(False)
        raw_lay = QVBoxLayout(self.raw_box)
        self.raw_label = QTextEdit()
        self.raw_label.setReadOnly(True)
        self.raw_label.setMaximumHeight(72)
        self.raw_label.hide()
        self.raw_box.toggled.connect(self.raw_label.setVisible)
        raw_lay.addWidget(self.raw_label)
        lay.addWidget(self.raw_box)

        root.addWidget(box)

        fbox = QGroupBox("自定义量（按顺序解析）")
        froot = QVBoxLayout(fbox)
        froot.setSpacing(4)
        btn_add = QPushButton("＋ 添加自定义量")
        btn_add.clicked.connect(lambda: self._add_field())
        froot.addWidget(btn_add)
        self.fields_lay = QVBoxLayout()
        fields_container = QWidget()
        fields_container.setLayout(self.fields_lay)
        self.fields_scroll = QScrollArea()
        self.fields_scroll.setWidgetResizable(True)
        self.fields_scroll.setFrameShape(QFrame.NoFrame)
        self.fields_scroll.setWidget(fields_container)
        froot.addWidget(self.fields_scroll, 1)
        root.addWidget(fbox, 1)

        self.btn_save = QPushButton("保存自定义量")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save)
        root.addWidget(self.btn_save)

        hint = QLabel("按分号顺序解析；结果保存到 calibration_data/tcp_fields.json。")
        hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        root.addWidget(hint)

    def _add_field(self, name="", typ="float"):
        row = QHBoxLayout()
        row.setSpacing(4)
        name_edit = QLineEdit(name)
        name_edit.setPlaceholderText("名称")
        type_combo = QComboBox()
        type_combo.addItems(["float", "int", "string"])
        if typ in ("float", "int", "string"):
            type_combo.setCurrentText(typ)
        value_label = QLabel("-")
        value_label.setMinimumWidth(90)
        btn_del = QPushButton("删除")
        row.addWidget(name_edit, 1)
        row.addWidget(type_combo)
        row.addWidget(value_label, 1)
        row.addWidget(btn_del)
        self.fields_lay.addLayout(row)
        rec = {"name": name_edit, "type": type_combo,
               "value": value_label, "row": row}
        btn_del.clicked.connect(lambda _=False, r=rec: self._remove_field(r))
        self._field_rows.append(rec)

    def _remove_field(self, rec):
        if rec not in self._field_rows:
            return
        self._field_rows.remove(rec)
        lay = rec["row"]
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.fields_lay.removeItem(lay)
        lay.deleteLater()

    def _connect(self):
        if self.socket.state() == QTcpSocket.ConnectedState:
            self.status.setText("已连接 Vision")
            return
        ip = self.ip_edit.text().strip()
        if not ip:
            QMessageBox.warning(self, "地址错误", "请填写 Vision 地址")
            return
        try:
            port = int(self.port_edit.text().strip())
        except ValueError:
            QMessageBox.warning(self, "端口错误", "端口必须是整数")
            return
        if not 1 <= port <= 65535:
            QMessageBox.warning(self, "端口错误", "端口必须在 1..65535 之间")
            return
        self.status.setText(f"连接中 {ip}:{port}...")
        self.socket.connectToHost(ip, port)

    def _disconnect(self):
        if self.socket.state() != QTcpSocket.UnconnectedState:
            self.socket.disconnectFromHost()

    def _stop(self):
        self._disconnect()

    def _on_connected(self):
        self.status.setText("已连接 Vision 服务端，可点「触发 Vision 发送」")
        self.btn_connect.setEnabled(False)
        self.btn_disconnect.setEnabled(True)
        self.btn_trigger.setEnabled(True)
        try:
            self._save_endpoint()
        except OSError as exc:
            self.status.setText(f"状态: 已连接，但 endpoint 保存失败: {exc}")

    def _on_disconnected(self):
        self.status.setText("已断开")
        self.btn_connect.setEnabled(True)
        self.btn_disconnect.setEnabled(False)
        self.btn_trigger.setEnabled(False)

    def _on_socket_error(self, err):
        self.status.setText(f"状态: 连接错误 {err}")

    def _trigger(self):
        if self.socket.state() != QTcpSocket.ConnectedState:
            self.status.setText("未连接 Vision")
            return
        self._buf = b""
        cmd = self.trigger_edit.text().strip()
        payload = (cmd + "\r").encode("utf-8")
        written = self.socket.write(payload)
        self.socket.flush()
        if written < 0:
            self.status.setText("状态: 发送失败（连接异常）")
            return
        self.status.setText(f"状态: 已发送「{cmd}」{written} 字节，等待数据...")

    def _on_ready_read(self):
        self._buf += bytes(self.socket.readAll())
        self._parse_timer.start()

    def _parse_buffer(self):
        text = self._buf.decode("utf-8", errors="ignore")
        self._buf = b""
        self.raw_label.setPlainText(text)
        tokens = [p.strip() for p in text.split(";")]
        tokens = [t for t in tokens if t != ""]
        for i, rec in enumerate(self._field_rows):
            val = ""
            if i < len(tokens):
                tok = tokens[i]
                typ = rec["type"].currentText()
                if typ == "float":
                    try:
                        val = float(tok)
                    except ValueError:
                        val = tok
                elif typ == "int":
                    try:
                        val = int(float(tok))
                    except ValueError:
                        val = tok
                else:
                    val = tok
            rec["value"].setText("-" if val == "" else str(val))
        self.status.setText(f"状态: 已按 {len(self._field_rows)} 个自定义量解析，确认后点「保存自定义量」")
        self.btn_save.setEnabled(True)

    def _save(self):
        fields = []
        for rec in self._field_rows:
            name = rec["name"].text().strip()
            if not name:
                continue
            typ = rec["type"].currentText()
            txt = rec["value"].text().strip()
            value = txt
            if typ == "float":
                try:
                    value = float(txt)
                except ValueError:
                    value = txt
            elif typ == "int":
                try:
                    value = int(float(txt))
                except ValueError:
                    value = txt
            fields.append({"name": name, "type": typ, "value": value})
        if not fields:
            QMessageBox.warning(self, "未定义", "请先添加并命名自定义量")
            return
        root = project_root_from_env() or PROJECT_ROOT
        result_file = os.path.join(root, "calibration_data", "tcp_fields.json")
        os.makedirs(os.path.dirname(result_file), exist_ok=True)
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump({"fields": fields}, f, ensure_ascii=False, indent=2)
        self.status.setText(f"状态: 已保存 {len(fields)} 个自定义量 → {result_file}")
        QMessageBox.information(self, "已保存",
                                "已保存:\n" + "\n".join(
                                    f"{x['name']} = {x['value']}" for x in fields))