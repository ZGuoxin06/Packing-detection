# -*- coding: utf-8 -*-
"""把独立进程的顶层窗口嵌入 Qt 容器（仅 Windows）。"""

import ctypes
import os

if os.name == "nt":
    from ctypes import wintypes
else:
    wintypes = None

GWL_STYLE = -16
GWL_EXSTYLE = -20
GW_OWNER = 4
WS_CHILD = 0x40000000
WS_VISIBLE = 0x10000000
WS_POPUP = 0x80000000
WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_SYSMENU = 0x00080000
WS_MINIMIZEBOX = 0x00020000
WS_MAXIMIZEBOX = 0x00010000
WS_EX_TOOLWINDOW = 0x00000080
SW_HIDE = 0
SW_SHOW = 5
SW_RESTORE = 9
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040
WM_CLOSE = 0x0010

_original_styles = {}
_original_rects = {}
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
TH32CS_SNAPPROCESS = 0x00000002


if os.name == "nt":
    class _ProcessEntry32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    _WNDENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32
    _kernel32.CreateToolhelp32Snapshot.argtypes = [
        wintypes.DWORD, wintypes.DWORD]
    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _kernel32.Process32FirstW.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W)]
    _kernel32.Process32FirstW.restype = wintypes.BOOL
    _kernel32.Process32NextW.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W)]
    _kernel32.Process32NextW.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _get_long = getattr(_user32, "GetWindowLongPtrW", _user32.GetWindowLongW)
    _set_long = getattr(_user32, "SetWindowLongPtrW", _user32.SetWindowLongW)
    _user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    _user32.EnumWindows.restype = wintypes.BOOL
    _user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetWindow.restype = wintypes.HWND
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetWindowTextLengthW.restype = ctypes.c_int
    _user32.GetWindowRect.argtypes = [
        wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL
    _get_long.argtypes = [wintypes.HWND, ctypes.c_int]
    _get_long.restype = ctypes.c_ssize_t
    _set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    _set_long.restype = ctypes.c_ssize_t
    _user32.SetParent.argtypes = [wintypes.HWND, wintypes.HWND]
    _user32.SetParent.restype = wintypes.HWND
    _user32.GetParent.argtypes = [wintypes.HWND]
    _user32.GetParent.restype = wintypes.HWND
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, wintypes.UINT]
    _user32.SetWindowPos.restype = wintypes.BOOL
    _user32.MoveWindow.argtypes = [
        wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, wintypes.BOOL]
    _user32.MoveWindow.restype = wintypes.BOOL
    _user32.PostMessageW.argtypes = [
        wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.PostMessageW.restype = wintypes.BOOL
    _user32.IsWindow.argtypes = [wintypes.HWND]
    _user32.IsWindow.restype = wintypes.BOOL
else:
    _WNDENUMPROC = None
    _user32 = None
    _get_long = None
    _set_long = None


def is_supported():
    return os.name == "nt" and _user32 is not None


def _window_rect(hwnd):
    if not is_supported():
        return None
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return rect


def _descendant_pids(root_pid):
    if not is_supported():
        return {int(root_pid)}
    snapshot = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snapshot or int(snapshot) == INVALID_HANDLE_VALUE:
        return {int(root_pid)}
    entries = []
    entry = _ProcessEntry32W()
    entry.dwSize = ctypes.sizeof(entry)
    try:
        ok = _kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            entries.append((int(entry.th32ProcessID),
                            int(entry.th32ParentProcessID)))
            ok = _kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        _kernel32.CloseHandle(snapshot)
    allowed = {int(root_pid)}
    changed = True
    while changed:
        changed = False
        for process_id, parent_id in entries:
            if parent_id in allowed and process_id not in allowed:
                allowed.add(process_id)
                changed = True
    return allowed


def find_main_window(pid):
    """按进程树 ID 找面积最大的可见顶层窗口；找不到返回 0。"""
    if not is_supported() or not pid:
        return 0
    allowed = _descendant_pids(pid)
    candidates = []

    def callback(hwnd, _lparam):
        owner_pid = ctypes.c_ulong()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner_pid))
        if owner_pid.value not in allowed:
            return True
        if not _user32.IsWindowVisible(hwnd):
            return True
        if _user32.GetWindow(hwnd, GW_OWNER):
            return True
        if _user32.GetWindowTextLengthW(hwnd) <= 0:
            return True
        exstyle = _get_long(hwnd, GWL_EXSTYLE)
        if exstyle & WS_EX_TOOLWINDOW:
            return True
        rect = _window_rect(hwnd)
        if rect is None:
            return True
        width = max(0, rect.right - rect.left)
        height = max(0, rect.bottom - rect.top)
        if width < 300 or height < 200:
            return True
        candidates.append((width * height, int(hwnd)))
        return True

    _user32.EnumWindows(_WNDENUMPROC(callback), 0)
    return max(candidates)[1] if candidates else 0


def embed(hwnd, container_hwnd):
    """把顶层窗口 hwnd 重父化到 container_hwnd。返回 (ok, error)。"""
    if not is_supported():
        return False, "仅支持 Windows"
    hwnd = int(hwnd or 0)
    container_hwnd = int(container_hwnd or 0)
    if not hwnd or not container_hwnd or not _user32.IsWindow(hwnd):
        return False, "窗口句柄无效"
    style = _get_long(hwnd, GWL_STYLE)
    _original_styles[hwnd] = style
    rect = _window_rect(hwnd)
    if rect is not None:
        _original_rects[hwnd] = (
            rect.left,
            rect.top,
            max(1, rect.right - rect.left),
            max(1, rect.bottom - rect.top),
        )
    _user32.ShowWindow(hwnd, SW_RESTORE)
    new_style = style & ~(
        WS_POPUP | WS_CAPTION | WS_THICKFRAME | WS_SYSMENU
        | WS_MINIMIZEBOX | WS_MAXIMIZEBOX
    )
    new_style |= WS_CHILD | WS_VISIBLE
    _set_long(hwnd, GWL_STYLE, new_style)
    _user32.SetParent(hwnd, container_hwnd)
    if int(_user32.GetParent(hwnd) or 0) != container_hwnd:
        if hwnd in _original_styles:
            _set_long(hwnd, GWL_STYLE, _original_styles.pop(hwnd))
        return False, "SetParent 失败"
    _user32.SetWindowPos(
        hwnd, 0, 0, 0, 0, 0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE
        | SWP_FRAMECHANGED | SWP_SHOWWINDOW,
    )
    _user32.ShowWindow(hwnd, SW_SHOW)
    return True, ""


def resize(hwnd, width, height, dpr=1.0):
    if not is_supported() or not hwnd or not _user32.IsWindow(hwnd):
        return False
    width = max(1, int(round(float(width) * float(dpr))))
    height = max(1, int(round(float(height) * float(dpr))))
    return bool(_user32.MoveWindow(hwnd, 0, 0, width, height, True))


def detach(hwnd):
    if not is_supported() or not hwnd or not _user32.IsWindow(hwnd):
        return False
    hwnd = int(hwnd)
    _user32.SetParent(hwnd, 0)
    style = _original_styles.pop(hwnd, None)
    if style is not None:
        _set_long(hwnd, GWL_STYLE, style)
    x, y, width, height = _original_rects.pop(hwnd, (80, 80, 1200, 800))
    _user32.MoveWindow(hwnd, x, y, width, height, True)
    _user32.ShowWindow(hwnd, SW_SHOW)
    return True


def close(hwnd):
    if not is_supported() or not hwnd or not _user32.IsWindow(hwnd):
        return False
    _user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
    return True


def is_alive(hwnd):
    return bool(is_supported() and hwnd and _user32.IsWindow(hwnd))
