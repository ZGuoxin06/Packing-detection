# GeYolo 视觉采集与训练工作台

GeYolo 是面向桌面视觉采集、手眼标定、数据标注和 YOLO 训练的本地工作台。支持海康 2D 相机、RealSense D435、Pallas 机械臂只读位姿，以及相机与训练流程的可插拔扩展。

## 主要功能

- **相机与采集**：按 `config/cameras.json` 动态列出 2D 相机，支持 1/2/4 路画面；默认海康相机，点击任意画面即可把它设为拍照采集源。可扫描并记住电脑 USB/内置摄像头，采集控件集中在底部横条。
- **标定**：内嵌本地 Web 标定工作台，支持眼在手上、眼在手外、双目标定和双臂组合；页面顶部可直接选择并连接相机。
- **标注**：内置 labelImg，支持 PascalVOC XML；X-AnyLabeling 页面支持 ONNX 预标注或纯手工标注，并可实验性地把 X 窗口原生嵌入工作台，失败时自动回退独立窗口。
- **YOLO 训练**：支持 YOLOv8 n/s/m、YOLO11 n/s/m/l/x、YOLO26 n/s/m/l/x，包含数据集整理、训练、停止与验证；验证画面可切换 2D 相机。

## 环境

- Windows 10/11 或 Ubuntu 22.04 x86-64
- Python 3.10
- CUDA 训练建议使用支持 CUDA 的 PyTorch
- 相机、机械臂 SDK 按现场设备单独安装；仓库只包含 Pallas 机械臂 SDK，不包含海康 MVS 或 RealSense 运行库
- 海康相机需安装完整 MVS，确保 `MvCameraControl.dll` 可加载；本机当前安装缺少该运行库。步骤见 `docs/海康MVS安装.md`，装完可双击 `检查海康MVS.bat` 自检

Windows 环境安装：

```text
双击 安装环境.bat
```

启动：

```text
双击 启动工作台.bat
```

启动脚本会直接进入「AI 标注」并尝试打开 X-AnyLabeling。X-AnyLabeling 是可选外部工具，使用独立的 Python 3.11/PyQt6 环境，不随本项目安装；Windows 下默认尝试原生窗口嵌入，失败自动回退独立窗口。

Linux 环境：

```bash
./安装环境.sh
./启动工作台.sh
```

## 测试

```bash
python tests/test_web_workbench.py
python tests/test_ui_features.py
python tests/test_manual_connections.py
```

当前无硬件测试覆盖相机权属、标定 Web API、主题、入口参数、AI 标注配置和 JSON→VOC 转换。

## 数据目录

```text
dataset/
├── dataset.yaml          # 类别定义（唯一权威来源）
├── images/               # 原始采集或导入图片
├── labels/               # PascalVOC XML
├── labels_xanylabel/     # X-AnyLabeling JSON
└── images/train|val      # 整理数据集后生成
```

训练权重、数据集、日志和本地标定结果默认不进入 Git。
