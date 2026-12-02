@echo off
setlocal EnableDelayedExpansion
title GeYolo 视觉采集与训练工作台
cd /d "%~dp0"

set "PY="
for %%R in ("D:\Anaconda" "D:\Miniconda3" "C:\ProgramData\Anaconda3" "C:\Program Files\Anaconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3") do (
    if not defined PY if exist "%%~R\envs\yolo\python.exe" set "PY=%%~R\envs\yolo\python.exe"
)
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"

if not defined PY (
    echo [错误] 未找到 yolo 环境，请先双击 安装环境.bat。
    echo        若 conda 装在自定义位置，可修改本脚本 for 循环中的环境路径。
    pause
    exit /b 1
)

set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo [启动] %PY% main_ui.py --ai-labeling
"%PY%" main_ui.py --ai-labeling
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo [退出 %RC%] 请查看控制台错误，修复后重新启动。
    pause
)
endlocal
