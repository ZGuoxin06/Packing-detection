# 海康 MVS 补全与检查

GeYolo 不随仓库分发海康 MVS。MVS 是海康机器人的官方 Windows 安装包，包含相机客户端、Python `MvImport` 封装和 `MvCameraControl.dll` 运行库；它不能通过 pip 安装。

当前开发机的 `D:\MVS` 不完整，缺少 `MvCameraControl.dll`，因此工作台会显示“海康 MVS：缺少 MvCameraControl.dll”，海康相机无法连接。

## 安装

1. 从海康机器人官网的下载中心或设备供应商处获取 Windows x64 MVS 安装包。
2. 运行安装程序，选择完整安装，至少确保安装：
   - MVS 客户端 / 开发组件；
   - MVS Runtime（相机运行库）；
   - Python MVS 示例中的 `MvImport`。
3. 默认安装路径通常为 `D:\MVS` 或 `C:\Program Files (x86)\MVS`。安装时使用 64 位组件，且 Python 必须是 64 位。
4. 安装完成后确认以下文件存在：
   - `...\Development\Samples\Python\MvImport\MvCameraControl_class.py`
   - `...\Runtime\Win64_x64\MvCameraControl.dll`（或 MVS 安装包对应的 Runtime 目录）

## 自定义路径

如果 MVS 不在默认位置，在启动工作台前设置：

```bat
set GETYOLO_MVS_PYTHON=D:\MVS\Development\Samples\Python\MvImport
set GETYOLO_MVS_LIB=D:\MVS\Runtime\Win64_x64
```

也可以在系统环境变量中永久添加。工作台会优先使用这两个目录。

## 检查

双击项目根目录的 `检查海康MVS.bat`，或运行：

```bat
D:\Anaconda\envs\yolo\python.exe scripts\check_mvs.py
```

看到 `Python 导入: 成功` 后重启工作台；相机页顶部应显示“海康 MVS：已加载”。随后在相机页连接海康相机。

## 说明

- MVS 属于海康官方软件，许可和安装包由海康提供，项目不复制其运行库到 Git。
- 安装 MVS 不会影响电脑摄像头；电脑摄像头使用 OpenCV，无需该 SDK。
- 若插着相机仍无法打开，请检查相机是否被 MVS 客户端或其他程序占用，并确认 USB 3.0 连接。
