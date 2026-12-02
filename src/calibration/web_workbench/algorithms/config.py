"""Web 标定工作台的常量配置；纯数据，不读取文件、ROS 或硬件。"""

EYE_IN_HAND = 'eye_in_hand'
EYE_TO_HAND = 'eye_to_hand'
STEREO = 'stereo'
DUAL_ARM = 'dual_arm'

MODE_LABELS = {
    EYE_IN_HAND: '眼在手上（Site 相机）',
    EYE_TO_HAND: '眼在手外（Site 固定相机）',
}
MODE_BY_LABEL = {label: mode for mode, label in MODE_LABELS.items()}

# capture：相机采集并求解；compose：组合已求出的外参，不采集图像。
WORKFLOWS = {
    EYE_IN_HAND: {
        'label': '眼在手上',
        'kind': 'capture',
        'subtitle': 'Site 相机 → TCP',
        'description': '所选 Site 的相机随机械臂末端运动，标定相机到 TCP 的固定外参。',
    },
    EYE_TO_HAND: {
        'label': '眼在手外',
        'kind': 'capture',
        'subtitle': 'Site 相机 → 臂基座',
        'description': '所选 Site 的相机固定在基座外，标定相机到所选机械臂基座的固定外参。',
    },
    STEREO: {
        'label': '双目标定',
        'kind': 'capture',
        'subtitle': 'Site A ↔ Site B',
        'description': '两个 Site 的相机同时看同一块标定板，求相机之间的相对外参。',
    },
    DUAL_ARM: {
        'label': '双臂标定',
        'kind': 'compose',
        'subtitle': '左基座 ↔ 右基座',
        'description': '由手眼或双目结果组合两个机械臂基座的外参。',
    },
}

ARM_LABELS = {'left': '左臂', 'right': '右臂'}
ARM_BY_LABEL = {label: arm for arm, label in ARM_LABELS.items()}

ROWS = COLS = 7
MIN_SOLVE_SAMPLES = 3
TARGET_SAMPLES = 30
BOARD_GRID = (COLS, ROWS)
BOARD_PITCH_MM = 8.0
