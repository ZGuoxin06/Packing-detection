@echo off
setlocal EnableDelayedExpansion
title GeYolo 海康 MVS 检查
cd /d "%~dp0"

set "PY="
for %%R in ("D:\Anaconda" "D:\Miniconda3" "C:\ProgramData\Anaconda3" "C:\Program Files\Anaconda3" "%USERPROFILE%naconda3" "%USERPROFILE%\miniconda3") do (
    if not defined PY if exist "%%~R\envs\yolo\python.exe" set "PY=%%~R\envs\yolo\python.exe"
)
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"

if not defined PY (
    echo [错误] 未找到 yolo 环境，请先运行 安装环境.bat。
    pause
    exit /b 1
)

set PYTHONUTF8=1
"%PY%" scripts\check_mvs.py
echo.
pause
endlocal
