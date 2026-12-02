# -*- coding: utf-8 -*-
"""
src 包初始化。

统一修复 Windows 控制台编码：项目中大量日志使用 ✓/✗/→ 等非 GBK 字符，
直接运行交互式控制台没问题（Python 3.6+ 自动用 UTF-8），但一旦输出被
重定向（日志文件、管道）就退回 GBK 编码，遇到这些字符会抛
UnicodeEncodeError 而崩溃。这里统一把 stdout/stderr 切到 UTF-8 + replace，
保证 `python -m src.*` 所有入口在重定向下也不崩。
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")