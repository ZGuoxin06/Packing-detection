@echo off
setlocal EnableDelayedExpansion
title GeYolo 可视化环境安装
cd /d "%~dp0"

set "ENVNAME=yolo"
set "PYVER=3.10"
set "MIRROR=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
set "TORCHIDX=https://download.pytorch.org/whl/cu126"

where conda >nul 2>nul
if errorlevel 1 goto venv

echo [信息] 使用 conda 环境 "%ENVNAME%"
call conda activate %ENVNAME% 2>nul
if errorlevel 1 (
    echo       正在创建 Python %PYVER% 环境...
    call conda create -y -n %ENVNAME% python=%PYVER%
    if errorlevel 1 (echo [错误] conda 创建环境失败 & pause & exit /b 1)
    call conda activate %ENVNAME%
    if errorlevel 1 (echo [错误] conda 激活环境失败 & pause & exit /b 1)
)
goto install

:venv
echo [信息] 未找到 conda，使用项目内 .venv
where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 没有 conda 也没有可用 Python，请安装 Miniconda。
    echo        可在 Anaconda Prompt 中双击本脚本。
    pause
    exit /b 1
)
if not exist "%~dp0.venv\Scripts\python.exe" python -m venv "%~dp0.venv"
if errorlevel 1 (echo [错误] venv 创建失败 & pause & exit /b 1)
set "PY=%~dp0.venv\Scripts\python.exe"
goto install_py

:install
python -m pip install -U pip -i %MIRROR%
python -m pip install -r requirements-windows.txt -i %MIRROR% --extra-index-url %TORCHIDX%
set "RC=%ERRORLEVEL%"
goto verify

:install_py
"%PY%" -m pip install -U pip -i %MIRROR%
"%PY%" -m pip install -r requirements-windows.txt -i %MIRROR% --extra-index-url %TORCHIDX%
set "RC=%ERRORLEVEL%"

:verify
if not "%RC%"=="0" (
    echo.
    echo [错误] 依赖安装未完成，退出码 %RC%，请检查上方 pip 输出。
    pause
    exit /b %RC%
)

echo.
echo [检查] 导入依赖与 CUDA
if defined PY ("%PY%" -c "import PyQt5,PyQt5.QtWebEngineWidgets,cv2,numpy,ultralytics,pyrealsense2,open3d,lxml,yaml,torch;print('OK  torch',torch.__version__,'| CUDA 可用:',torch.cuda.is_available())")
if not defined PY (python -c "import PyQt5,PyQt5.QtWebEngineWidgets,cv2,numpy,ultralytics,pyrealsense2,open3d,lxml,yaml,torch;print('OK  torch',torch.__version__,'| CUDA 可用:',torch.cuda.is_available())")

echo.
echo [可选] 海康 MVS 检查（缺失不影响电脑摄像头和其他功能）
if defined PY ("%PY%" scripts\check_mvs.py) else (python scripts\check_mvs.py)

echo.
echo 完成后双击 启动工作台.bat。
echo 注意：脚本只安装 pip 依赖，不安装相机 SDK 或 USB 驱动。
echo   1. 2D 相机安装官方 MVS；也可把 MVS\MvImport 和 MVS\Runtime\Win64_x64 放到项目根目录。
echo   2. 相机B 使用 RealSense；需安装对应运行库，否则预览/采集/标注/训练不受影响。
echo   3. Pallas(MS6MT) 的只读反馈在 Linux 或 WSL 使用；Windows 不加载该 .so。
pause
endlocal
