# GeYolo UI 使用指南

## 0. 启动与界面总览

支持 Windows 与 Ubuntu 22.04 x86-64，Python 基线为 3.10；不承诺 ARM。

**Windows**：双击 `安装环境.bat`，再双击 `启动工作台.bat`。启动脚本会直接进入「AI 标注」并尝试打开 X-AnyLabeling。安装使用 `requirements-windows.txt`（CUDA 126）；启动优先使用 `yolo` conda 环境，其次使用项目 `.venv`，无需手动 activate。

**Ubuntu**：

```bash
sudo apt install python3.10 python3.10-venv libnss3 libxcomposite1 libxdamage1 \
  libxrandr2 libxtst6 libasound2 libgbm1 libxkbcommon0 libxcb-xinerama0
chmod +x 安装环境.sh 启动工作台.sh
./安装环境.sh
./启动工作台.sh
```

Linux 默认通过 `requirements-linux.txt` 安装 CPU 版 PyTorch；需要 CUDA 126 时运行 `GETYOLO_TORCH=cuda ./安装环境.sh`。`requirements.txt` 只放跨平台直接依赖；`requirements.lock.txt` 是当前 Windows/Conda 开发快照，包含 Windows 包和本机绝对路径，**不要用于 Linux 安装**。

2D 相机需安装对应 SDK。仓库只包含 Pallas 机械臂 SDK，不包含海康 MVS；Windows 海康需要完整 MVS 和 `MvCameraControl.dll`，Ubuntu 通过 `GETYOLO_MVS_PYTHON`、`GETYOLO_MVS_LIB` 指定官方 Linux SDK 和库目录。RealSense 需 runtime、udev 规则和 USB 权限；Pallas 使用随包 x86-64 Linux `.so`。缺少 SDK 时仍可启动并完成离线导入、标注和训练。

已在 Ubuntu 22.04 x86-64 / WSL、Python 3.10.12 的隔离环境中完成全新依赖安装、无硬件测试和 20 秒离屏启动；真实 Ubuntu 桌面与硬件仍需按第 7 节现场验证。

主窗口标题为 **GeYolo 视觉采集与训练工作台**（启用项目制时后缀显示当前项目名），正常显示 **5 个标签页**；标签栏上方左侧有「新建项目 / 打开项目 / 保存项目」三个按钮：

| 标签 | 作用 | 主要产出 |
|---|---|---|
| 相机与采集 | 动态 2D 相机 1/2/4 画面、电脑摄像头扫描、底部采集条 | 实时画面、`dataset/images/` |
| 标定 | 内嵌 Web 标定工作台：手眼、双目、双臂、离线导入、求解与写入 | 样本集、YAML、SE(3) `.npy` 档案 |
| 标注 | 内置 labelImg 画框 | `dataset/labels/*.xml` |
| AI 标注 | X-AnyLabeling 预标注或纯手工标注，JSON 转 VOC | `dataset/labels_xanylabel/*.json`、`dataset/labels/*.xml` |
| YOLO 训练 | 整理数据集、YOLOv8/YOLO11/YOLO26 训练、验证；验证画面可切换 2D 相机 | `weights/<日期>[_N]/best.pt` |

项目数据在 `projects/<name>/`，没有独立的项目页；新建/打开/保存都在顶部按钮行完成，详见第 8 节。

窗口按可用屏幕面积初始化；预览保持原图比例，训练日志可滚动。如果内置 labelImg 初始化失败，`标注` 页会被省略，其余页仍可使用。相机只在手动点击连接后访问硬件；状态轮询不会自动连接设备。

---

## 1. 内嵌 Web 标定工作台

### 1.1 页面结构与安全边界

标定页是 `QWebEngineView` 中的本地 Web 页面，不再是旧版 PyQt 表格页。页面由本机 `127.0.0.1` 随机端口服务提供，使用随机令牌、Host/Origin 校验和静态资源白名单；不访问外部网站。

布局为两栏：左侧从上到下为样本集、样本与质量、标定结果、标定流程、相机与 Site、双臂组合和诊断工具，左栏独立滚动；右侧为实时画面与操作区，占据剩余宽度。原右侧结果栏和抽屉已移除；宽度不超过 760 px 时画面置顶，左栏在下方滚动。机械臂反馈、日志、历史姿态和数学模拟默认折叠，需要时再展开。

页面保留四个流程：

| 流程 | 输出关系 | 需要的数据 |
|---|---|---|
| 眼在手上 `eye_in_hand` | Site 相机 → TCP | 标定板图片 + 对应 TCP 位姿 + 内参 |
| 眼在手外 `eye_to_hand` | Site 相机 → 所选臂基座 | 标定板图片 + 对应 TCP 位姿 + 内参 |
| 双目标定 `stereo` | Site A 相机 ↔ Site B 相机 | 两个 Site 各绑定一台相机，成对图片 + 两套内参 |
| 双臂标定 `dual_arm` | 左基座 ↔ 右基座，或基座 ↔ 外部相机 | 已写入的手眼/双目 YAML 结果 |

标定板固定为 **7×7 对称圆点板**。默认点距为 8 mm，必须按实物修改，允许范围为 0.5–500 mm；点距、内参和分辨率会随样本保存。

机械臂区域只有 IP、只读反馈连接、当前 TCP 位姿和断开按钮。没有点动、上电、按住移动或急停接口，也不会调用机械臂控制连接。机械臂由操作者在现场移动。

### 1.2 相机、Site 与内参

相机实例来自 `config/cameras.json`，页面按显示顺序标为相机A、相机B、相机C、相机D。相机数量可选 1/2/4，Site 数量也可选 1/2/4。

- Site 表示相机的安装位置，不再使用左腕、右腕、外部相机等角色标签；目标臂由流程区独立选择，与 Site 无关。
- 默认 Site1 绑定海康相机；没有海康时按相机显示顺序回退。其余启用 Site 按顺序填充，默认显示 2 台相机、2 个 Site（相机不足时回退为 1）。
- 每个 Site 只能选择一台当前显示范围内的相机；同一台相机不能绑定多个 Site，冲突会自动交换。缩小相机或 Site 数量时，被隐藏的绑定会清空。
- 顶部「打开标定数据」直接打开 `calibration_data/`（样本、内参、手眼档案）；标定结果 YAML 位于 `config/calibration_results/`。
- 标定流程按 Site 选用相机：单手眼使用「采集 Site」所选 Site 的相机，双目标定使用两个不同 Site。顶部画面条与流程区显示同一组 Site A/B。
- 相机连接由顶部「连接相机」显式触发，状态轮询不会反复连接；连接使用 Site 映射后的真实相机 ID。双目标定需要两个已绑定不同相机的 Site，不满足时顶部会常驻显示原因。
- 已由其他页面连接的共享设备会被复用，标定页不会夺取所有权，也不会断开它。
- 只有标定页主动连接并取得所有权的设备，才会在标定页断开或退出时由标定页断开。
- 相机卡片中的「自动读取内参」按真实来源读取：
  - RealSense 已连接时读取实时驱动内参（来源：驱动实时）；
  - 2D 相机读取 `calib_profile` 对应的已保存标定档案（来源：标定档案）；
  - 两者都没有时明确报错，不生成猜测值。海康 MVS 当前驱动无法直读 K，需先完成内参标定、导入 JSON 或手动填写；
  - 当前会话已手动保存的内参优先，自动读取不会覆盖。
- 手动填写 `fx / fy / cx / cy` 和畸变后，点击「保存内参」。内参分辨率必须与图片尺寸一致；更换分辨率、像素格式或相机后应重新标定，不能沿用旧像素映射。

### 1.3 新建、打开和采集样本

1. 选择标定流程、采集 Site 和目标臂；选择会自动应用，无需再点「应用配置」。
2. 点击「新建」创建样本集，或用「打开」继续已有样本集。
3. 实时采集前通过顶部或左侧「相机与 Site」连接所需相机。机械臂位姿可按需手动连接只读反馈。
4. 每次采集保存图片、49 个圆心像素坐标、内参、位姿、帧号、哈希和时间来源。
5. 双目实时模式按顺序采集两个 Site 的相机，不保证曝光同步；需要同步采集时应使用外部触发或离线导入已同步图片。窄窗口下双画面纵向排列，可上下滚动。

样本集目录：

```text
calibration_data/web_sessions/<样本集>/
├── session_meta.json
├── capture_records.jsonl
├── images/
└── results/
```

新采集或配置变化会使旧求解结果过期，必须重新求解。

### 1.4 离线导入

无需连接相机或机械臂，点击「离线导入」后可选择：

- 一个或多个标定板图片；
- 单手眼必填一个 TXT / CSV / JSON 位姿文件；
- 可选内参 JSON；
- 流程、相机、目标臂、7×7 板点距和欧拉角顺序。

单手眼图片按自然顺序排列，位姿优先按图片文件名 stem 配对。TXT/CSV 每行需要图片名或序号加 6 个数值：

```text
board_001.png 240 40 300 175 5 10
1 240 40 300 175 5 10
```

也支持逗号、空格、分号分隔和 `#` 注释。XYZ 默认为毫米，角度默认为度；欧拉序必须与位姿文件真实约定一致。

JSON 位姿支持：

```json
{
  "poses": [
    {
      "image": "board_001.png",
      "xyz_m": [0.24, 0.04, 0.30],
      "quat_xyzw": [0.0, 0.0, 0.0, 1.0]
    }
  ]
}
```

也支持 `matrix`（4×4 齐次矩阵）或 `x/y/z/rx/ry/rz`。内参 JSON 可使用 `camera_matrix` / `K` 加 `distortion` / `D`，或 `fx/fy/cx/cy`；双目使用 `cameras` 映射分别提供两台相机内参。

双目图片必须使用相同数字结尾，并通过相机 ID 或 `a_` / `b_` 前缀区分，例如：

```text
cam_a_001.png / cam_b_001.png
a_001.png / b_001.png
```

双目导入不需要位姿文件。离线图片没有可信采集时间时，档案明确记录 `image_timestamp_ns=null`、`image_clock_domain=unknown`，不会伪造图像时刻。

### 1.5 求解与质量报告

点击「仅求解」不会写配置。求解包含：

- 7×7 圆点检测和 D4 八方向候选；
- ITERATIVE / IPPE 候选与全板点正深度过滤；
- Park 初始化、soft-L1 SE(3) 精修和几何不一致样本剔除；
- 五种手眼方法交叉检查、旋转轴覆盖检查和独立留出集验证；
- 双目方向候选联合消歧；
- 每个保留样本的重投影误差，以及求解质量、警告和阻断原因。

至少需要 3 组有效样本，推荐补采到 30 组。位姿过于相似、方向仍有歧义、内参缺失、尺寸不符或变换非有限时，求解或写入会被拒绝。

### 1.6 写入、确认与备份

「仅求解」和「写入结果」严格分离。确认状态只显示「未签发 / 需要确认 / 已过期 / 无需确认」，不常驻显示原始 token。存在可确认警告时，点击「写入结果」并确认后才落盘；样本、配置、结果或目标路径变化后旧 token 失效。

手眼结果的硬性数值门槛：

- 平均重投影误差 ≤ 1.0 px；
- 最大重投影误差 ≤ 2.0 px；
- 平均平移一致性 ≤ 5.0 mm；
- 平均旋转一致性 ≤ 2.0°；
- 至少 3 组有效样本，内参有效。

没有 ROS/TF 独立时钟验证时，严格报告仍显示未验证。本地策略允许在数值指标通过后显式确认时间警告，但档案始终记录：

```yaml
timing_verified: false
tf_check: not_available
```

质量警告确认不能替代真机精度验证。

写入位置：

```text
config/calibration_results/handeye_<相机>_<流程>_<臂>.yaml
config/calibration_results/stereo_<相机A>_<相机B>.yaml
config/calibration_results/dual_arm_<来源>.yaml
```

写前自动备份，使用临时文件原子替换。手眼结果同时写入对应 `calib_profile` 的 `.npy` 的 `se3` 键，保留已有 `transform_matrix`、`pixel_to_mm_scale`、自定义键和原有 `meta`。默认 profile 为 `handeye_calibration.npy`，其他 profile 位于 `calibration_data/handeye/<profile>.npy`。

### 1.7 双臂组合

双臂流程不采集新图片，只读取 `config/calibration_results/` 中已写入且符合条件的 YAML：

- **手外双目组合**：左右臂手外结果必须引用同一台外部相机。
- **腕部双目组合**：左右腕手眼相机必须不同，并与双目结果相机对匹配；双目结果还要包含左右臂参考位姿。
- **手外 ← 腕部桥接**：选择一台腕部相机和包含对应臂参考位姿的双目结果。

点击组合按钮先预览组合结果，不写文件；检查质量和确认状态后，再点击「写入结果」统一写入，不能跳过预览直接落盘。输入 YAML 的路径和 SHA256 会绑定到确认 token，文件变化后必须重新组合。双目相机顺序与腕部相机顺序相反时会自动取逆，不会静默套用错误方向。

### 1.8 历史姿态与数学模拟

「历史姿态预览」和「数学模拟」位于折叠的「诊断与工具」中。历史姿态只列出去重后的历史 TCP 或旧关节位姿，明确标记为不可执行。显示角度统一为外生 `xyz` 欧拉角；原始欧拉约定和原生角度另行保留。

「运行数学模拟」只生成合成位姿并验证求解链路，不连接机械臂、不生成真实图像、不检查碰撞或真实精度。退出工作台会停止模拟线程。

---

## 2. 相机与采集（合并页）

原「相机预览」和「数据集采集」已合并为同一页：上方是动态 2D 相机网格，下方是紧凑采集条。采集条包含当前采集源、类别、计数、拍照和图片导入，不再重复显示一份相机预览。

### 2.1 动态 2D 相机与布局

- 相机页只显示 `config/cameras.json` 中 `kind=2d` 的相机，不再要求 RealSense 深度相机。
- 默认选中第一台海康相机；没有海康时回退到第一台已配置的 2D 相机。
- 顶部「布局」可选择 **1 / 2 / 4 画面**，对应 1×1、1×2、2×2 预览网格。
- 每张画面卡有独立相机下拉、连接/断开按钮和可折叠的曝光/增益参数。
- **点击任意画面卡**即可把它设为当前采集源，蓝色边框和“采集中”标识会同步到底部采集条。
- 同一台相机不能重复占用两个画面；选择已占用相机会与对应画面交换。
- 顶部「扫描电脑摄像头」会在后台探测本机 USB/内置摄像头，找到后加入相机下拉；若当前画面没有可用相机（例如海康 MVS 未加载），会自动把第一个扫描到的摄像头选入第一画面，再点击「连接」启动。
- 扫描到的电脑摄像头索引保存在 `QSettings("GeYolo", "CameraPage")`，重启后仍会列出但保持未连接。
- 构造页面、切换布局和状态轮询都不会自动连接硬件；必须点击画面里的「连接」。
- 布局和采集源同样保存在 QSettings，重启后恢复。

### 2.2 海康 MVS 状态

- 仓库**不包含**海康 MVS SDK；项目只随包提供 Pallas 机械臂 SDK。
- 当前开发机安装了 `D:\MVS`，但缺少 `MvCameraControl.dll`，因此页面会显示“海康 MVS：缺少 MvCameraControl.dll”，海康连接按钮不可用。
- 需要安装完整海康 MVS 运行库，确保 Python `MvImport` 能加载 `MvCameraControl.dll`。Linux 使用 `GETYOLO_MVS_PYTHON` / `GETYOLO_MVS_LIB` 指定路径。
- 相机页顶部状态标签显示实际 SDK/DLL 路径；SDK 未加载时不会尝试打开硬件。
- 完整安装步骤见 `docs/海康MVS安装.md`；支持 `GETYOLO_MVS_PYTHON`（MvImport 路径）和 `GETYOLO_MVS_LIB`（DLL 目录）。装完可双击 `检查海康MVS.bat`。

### 2.3 数据集采集

- 底部采集条的“采集源”跟随当前蓝色边框画面；点击「拍照」保存的就是该画面的最新缓存帧。
- 图片保存到 `dataset/images/`，类别名作为文件名前缀。
- 已有图片可点击「导入图片…」或「导入文件夹…」自由拷入，不要求连接相机。
- 命令行采集脚本默认不连接硬件；需要实时拍照时显式执行 `python -m src.data.collect --connect-camera <类别>`。
- 每类建议覆盖不同位置、角度和光照；多物同屏图片需逐物体标注真实类别。

### 2.4 相机开放 API

相机实例集中在 `config/cameras.json`。每个实例可配置：

```json
{
  "id": "camera_a",
  "driver": "your_driver",
  "role": "primary_2d",
  "device_index": 0,
  "resolution": [2592, 1944],
  "exposure_us": 18000,
  "gain_db": 10.0,
  "calib_profile": "default"
}
```

接入新品牌时：

1. 在 `src/cameras/` 实现 `Camera2DBase` 契约。
2. 在 `camera_base.py` 的 `DRIVERS` 注册驱动。
3. 在 `config/cameras.json` 增加实例或替换现有实例。

`calib_profile` 决定使用哪一份标定档案。更换相机或分辨率时，应使用新 profile 并重新标定。

---

## 3. 标注

### 3.1 内置 labelImg

工作台内置项目目录下的 labelImg：

- 默认图片目录：`dataset/images/`
- 默认保存目录：`dataset/labels/`
- 默认格式：PascalVOC XML
- 嵌入模式使用紧凑顶部工具栏，隐藏菜单栏、状态栏和文件 dock；保存、上一张/下一张、创建/编辑标注和快捷键均保留。
- 文件列表显示相对路径，悬停可查看完整路径。
- 常用快捷键：`W` 画框、`D` 下一张、`A` 上一张、`Ctrl+S` 保存。

类别顺序的权威来源是 `dataset/dataset.yaml` 的 `names`。labelImg 的类别表必须与它同序；新增类别只能追加到末尾，不能插队，否则已有标注索引会整体错位。

### 3.2 AI 标注（X-AnyLabeling）

1. `启动工作台.bat` 会自动进入本页并尝试启动 X-AnyLabeling；也可以手动点击「启动 X-AnyLabeling」。Windows 下默认尝试把 X 主窗口嵌入工作台，成功后自动最大化窗口、收起启动配置和日志，只保留顶部工具条，X 占满页面。失败或超时会自动保留为独立窗口，可点「嵌入窗口」重试。
2. 工作台只打开 `dataset/images` 根目录，自动写入九类标签和隔离配置，不会把 `train/val` 副本当作待标注图片。
3. 当前项目的 `weights/*/best.onnx` 会自动出现在模型下拉；也可以选择任意 ONNX。没有 ONNX 时选「不使用模型（纯手工标注）」仍可正常启动，并在 X 的 Auto Labeling 里改用内置 YOLOv8（COCO 80 类，含 car/bus/truck），首次使用会联网下载模型。
4. 有本地模型时，在 X 的 **Auto Labeling** 中选择 **(User) GeYolo … YOLO ONNX** 运行推理；无模型时手工画框或用内置 COCO 模型预标注。
5. `Ctrl+S` 后 JSON 保存到当前项目的 `dataset/labels_xanylabel/`。回到工作台顶部工具条点击「转换 VOC」，XML 写入 `dataset/labels/`，再到「YOLO 训练」页整理数据集。
6. 默认跳过已有同名 XML；只有确认要用 X 的结果替换 labelImg 结果时才勾选「覆盖同名」。用内置 COCO 模型预标注时，勾选「忽略未知类别」可跳过不在 `dataset.yaml` 里的类（例如只留 car，丢弃 person/bus 等），否则一个未知类就会让整批转换失败。
7. 顶部工具条「导入数据集」：选外部文件夹（支持 `<目录>/images + <目录>/labels` 或图片/标注同目录），把图片复制到 `dataset/images`、VOC XML 复制到 `dataset/labels`、X JSON 复制到 `dataset/labels_xanylabel`。只复制不删除源文件，同名跳过；YOLO TXT 会一并复制，但「整理数据集」只读 XML，需要先转换。导入后若 X 已打开，重启或刷新文件列表。
8. 「XML→X JSON」把 labelImg 的 VOC XML 反向转成 X-AnyLabeling JSON，便于在 X 里继续编辑；VOC 只有矩形，所以导入后也都是矩形。默认跳过已有同名 JSON，勾「覆盖同名」才覆盖。转换后若 X 已打开，需重启或刷新。

X-AnyLabeling 使用独立的 Python 3.11/PyQt6 进程，GetYolo 通过 Windows 原生窗口重父化嵌入，不能在同进程复用它的 PyQt6 组件。嵌入工具条保留「转换 VOC」「标注目录」「覆盖同名」「配置」「分离窗口」；「配置」用于临时展开启动参数。嵌入模式为实验功能：X 的文件/标签模态框可能显示为独立窗口，DPI 或窗口缩放异常时点「分离窗口」即可回到外部模式。缺少 X 时其他页面仍可正常使用。

---

## 4. YOLO 训练

1. 完成标注后，在「YOLO 训练」页点击「整理数据集」。
2. 脚本按组生成 80/20 训练/验证划分：

```text
dataset/images/train、dataset/images/val
dataset/labels/train、dataset/labels/val
```

3. 选择模型、轮数、batch 和 `imgsz`，点击「启动训练」。模型下拉包含 YOLOv8 n/s/m、YOLO11 n/s/m/l/x 和 YOLO26 n/s/m/l/x，默认 `yolo26n.pt`；l/x 在 6GB 显存上可能需降低 batch 或 `imgsz`。YOLO11 五个规格与 `yolov8n.pt`、`yolo26n.pt` 已随仓库根目录提供，离线机器不会再触发联网下载（`.pt` 被 `.gitignore` 忽略，换机需重新拷贝）。若已有车辆专用或 COCO 权重的 `.pt`，可点「导入预训练权重」选择本地文件，训练脚本会用它作为起点。Ultralytics 官方权重为 COCO 80 类（含 car/truck/bus 等），没有官方车专用权重；车专用模型可导入社区权重或用自己的车辆数据微调。
4. 训练结果按日期保存：

```text
weights/<MMDD>/          # 当天第一次
weights/<MMDD>_N/        # 当天后续运行
```

常见产物：

```text
best.pt
last.pt
best.onnx
```

点击「打开权重目录」可直接打开 `weights/` 文件夹查看这些产物。

5. 在验证区选择权重和 2D 相机，点击「启动验证」查看类别和置信度。权重下拉先列当前项目 `weights/*/best.pt`，再列仓库根已下载的基础权重（`yolo26n.pt`、`yolo11n/s/m/l/x.pt`、`yolov8n.pt`）；训练结束后下拉会自动刷新。验证只复用所选已连接的相机，不会自动连接或断开相机。
6. 点击「导入图片验证」选择单张图片；点「导入文件夹」可一次载入整个目录，左侧出现缩略图列表，点哪张验哪张。工作台用当前权重离线检测，在预览区显示标注框，并在日志中输出类别统计、置信度和中心点；该操作不访问相机。两侧留白不喜欢可勾「铺满画面」：等比放大后居中裁切，填满预览区（会裁掉部分边缘）。

训练参数与按钮占一行，验证与图片导入占一行；文件夹验证左侧缩略图固定 240px 宽（160×120）。验证预览占用剩余空间；日志可滚动，不会挤掉启动按钮。训练要求当前解释器包含 `ultralytics`、PyTorch 和 OpenCV。

---

## 5. 关键文件与产出

| 文件 | 来源 | 用途 |
|---|---|---|
| `calibration_data/web_sessions/` | Web 标定页 | 样本元数据、采集记录、图片和求解结果 |
| `config/calibration_results/*.yaml` | Web 标定页写入 | 手眼、双目、双臂外参与质量档案 |
| `handeye_calibration.npy` | 默认 profile 手眼结果 | 保留仿射映射并新增 `se3` |
| `calibration_data/handeye/<profile>.npy` | 非默认 profile 手眼结果 | 多相机/多档案隔离 |
| `src/calibration/web_assets/` | 内嵌 Web 页面 | 标定工作台前端资源 |
| `src/calibration/web_workbench/` | 本地服务 | 无 ROS 的工作流、算法、HTTP/MJPEG 与质量管理 |
| `requirements-windows.txt`、`requirements-linux.txt` | 安装脚本 | Windows CUDA 126 与 Linux CPU/CUDA 依赖入口 |
| `安装环境.bat`、`安装环境.sh` | 环境安装 | 创建环境、安装依赖并检查 SDK 状态 |
| `启动工作台.bat`、`启动工作台.sh` | 工作台启动 | 直接调用项目解释器，不要求手动 activate |
| `dataset/images/`、`dataset/labels/` | 采集/导入、标注 | 训练图像与标注 |
| `weights/<MMDD>[_N]/best.pt` | YOLO 训练 | 最佳权重 |

---

## 6. 常见问题

| 现象 | 排查 |
|---|---|
| 标定页空白或提示 WebEngine 缺失 | 检查 `PyQtWebEngine==5.15.7` 和 Qt 系统运行库；Ubuntu 可按第 0 节安装依赖，其余标签仍可离线使用 |
| Ubuntu 海康相机不可用 | 安装官方 Linux MVS，设置 `GETYOLO_MVS_PYTHON` / `GETYOLO_MVS_LIB`；不要使用 Windows DLL |
| RealSense 无权限 | 安装官方 runtime 与 udev 规则，把用户加入 `plugdev` 或相应 USB 设备组后重新登录 |
| Pallas 库加载失败 | 确认 x86-64 `libPallasSDK.so`、执行权限和 `ldd` 输出中没有 `not found` |
| 相机连接失败 | 检查驱动、SDK、IP/设备索引和 `config/cameras.json`；缺 SDK 不影响离线流程 |
| 相机断开返回“不是所有者” | 该设备由其他页面或外部程序拥有，标定页不会强行断开 |
| PnP 提示内参未填写 | 填写真实 `fx/fy/cx/cy`，不要使用全 0 默认值 |
| 内参分辨率不匹配 | 使用与图片实际尺寸一致的内参；改分辨率后重新标定 |
| 圆点板检测失败 | 确认 7×7 对称圆点、点距、整板入镜、清晰度和反光；只支持该板型 |
| 位姿匹配不上 | 检查图片 stem、TXT/CSV 字段数和数量，以及 JSON 的 `image` 字段 |
| 双目图片无法配对 | 两台图片使用相同数字结尾，并包含相机 ID 或 `a_` / `b_` 前缀 |
| SE(3) 平移偏几百毫米 | 检查眼在手上/眼在手外是否选反、单位及欧拉序是否与驱动一致 |
| 留出集或方向候选不通过 | 扩大姿态范围、剔除坏样本、改善图片后重新求解，不能靠确认警告绕过 |
| 质量门阻止写入 | 查看具体指标；时间警告可显式确认，数值硬错误必须重新求解 |
| 提示输入结果已变化 | 双臂组合的某个 YAML 已修改，重新组合并获取新 token |
| 纯 SE(3) 档案无法加载 | 该文件没有仿射映射；让消费者直接读取 `se3` |
| 标注页消失 | 检查 `tools/labelImg` 和 `yolo` 环境依赖；其余标签仍可使用 |
| 训练无法启动 | 确认当前解释器包含 `ultralytics`、PyTorch、OpenCV，并检查数据集 YAML |

---

## 7. 使用红线

1. 图像、标注、标定和训练均在本机离线处理，不调用云 API。
2. 标定页只读机械臂位姿，不发送运动指令；机械臂移动由操作者在现场完成。
3. 安装方式、欧拉序、单位、标定板规格、相机与 Site 绑定必须显式核对，不能靠猜。
4. 相机、分辨率、像素格式或机械臂末端安装变化后，重新完成对应标定。
5. 本地没有 ROS/TF 时间验证；`timing_verified=false` 和 `tf_check=not_available` 不会被确认操作改写。
6. 质量门和警告确认不能替代真机验证；首次使用新档案应先做小范围安全验证。
7. 新会话使用项目内相对目录；旧 Windows 绝对路径档案迁移到 Linux 后必须重新定位或重新导入，不能假定原路径有效。
8. Ubuntu 无硬件启动不代表硬件迁移完成；真实相机、双目同步、Pallas 只读反馈和 Linux MVS 采集精度仍需现场联调。

---

## 8. 项目管理（projects/）

每个项目拥有独立的 `dataset/` 与 `weights/`，互不串数据；类别表唯一权威是**当前项目**的 `dataset/dataset.yaml`。没有独立的项目页，所有项目操作在标签栏上方的按钮行完成。

**数据根解析优先级**（`config/__init__.py`）：

```text
GETYOLO_PROJECT_ROOT 环境变量 > projects/<active>（读 config/project.json） > 旧布局（仓库根）
```

派生目录：`DATASET_DIR`、`WEIGHTS_DIR`、`DATASET_YAML`。`OUTPUT_DIR` 与标定结果是机器级资源，始终留在仓库根。

1. 「新建项目」：项目名仅允许字母/数字/下划线/短横线；类别模板可选「复制当前项目」「COCO-car（car）」「自定义（逗号分隔）」。勾选“创建后切换”会直接写指针并提示重启。
2. 「打开项目」：从 `projects/` 下已有项目中选择并切换。写 `config/project.json`，**必须重启工作台**才生效；弹窗可「立即重启」（会保留当前启动参数，如 `--ai-labeling`）。
3. 「保存项目」：编辑当前项目的备注与类别表并显式落盘。类别表只允许在末尾追加；如果改动/删除了已有类别，会弹窗警告“已有标注索引会错位”，确认后才写入。类别变化需重启后才会应用到 labelImg / AI 标注 / 训练页。旧布局（无当前项目）下保存的是仓库根 `dataset/dataset.yaml`。
4. 新建/打开/重启前会检测 YOLO 训练、整理数据集、实时验证、X-AnyLabeling 是否在运行，确认后先停止再切换。
5. 标定结果绑定相机与 `calib_profile`，**不随项目切换**；换项目沿用同一套标定，换相机/安装位需重新标定。
6. 旧布局迁移（只复制、不删除原文件）：

   ```bash
   python scripts/migrate_to_projects.py --name cubes --dry-run
   python scripts/migrate_to_projects.py --name cubes --activate
   ```

7. X-AnyLabeling 的类别表、模型配置与日志按项目放在 `output/xanylabeling/projects/<项目名>/`；内置模型缓存统一在 `output/xanylabeling/home/`，所有项目共用，不会重复下载。labelImg 的类别表在启动时按项目生成到 `output/labelimg/<项目名>/`。
8. `projects/` 与 `config/project.json` 是本机状态，已在 `.gitignore` 中忽略。
