
# -*- coding: utf-8 -*-
"""
睿抗机器人大赛 2026 - YOLOv8 目标检测器
=====================================
用途: 在相机A(2D)图像上检测物体类别、边界框
模型: YOLOv8n (nano版，速度优先，端侧部署)

比赛角色:
    - 任务二: 检测立方体/圆柱体的类别和颜色
    - 任务三: 检测带图案的道具（贴纸识别）
    - 必须离线运行（比赛无网络）

使用方式:
    from detector import YOLODetector
    det = YOLODetector(model_path="weights/best.pt", conf=0.5)
    detections = det.detect(frame)
    # 返回: [{'bbox': [x1,y1,x2,y2], 'center': (cx,cy),
    #         'class_id': 0, 'class_name': 'blue_cube', 'confidence': 0.95}]

关键参数:
    - conf: 置信度阈值 (0.3-0.7)
    - imgsz: 输入尺寸 (640)
    - 推理速度: ~30ms/帧 (RTX 4050)
    
注意:
    - 比赛前必须用现场道具重新训练模型
    - 训练数据要和推理场景一致（相机角度、光照）
"""

import numpy as np
import cv2
from ultralytics import YOLO


class YOLODetector:
    """YOLOv8目标检测器"""
    
    def __init__(self, model_path="yolov8n.pt", conf=0.5, imgsz=640):
        """
        初始化检测器
        
        Args:
            model_path: 模型路径(.pt)
            conf: 置信度阈值
            imgsz: 输入尺寸
        """
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.class_names = self.model.names
        print(f"YOLO检测器已加载: {model_path}")
        print(f"类别: {self.class_names}")
        
    def detect(self, image):
        """
        检测图像中的目标
        
        Args:
            image: BGR图像 (H, W, 3)
            
        Returns:
            detections: list of dict
                {
                    'bbox': [x1, y1, x2, y2],
                    'center': (cx, cy),
                    'class_id': int,
                    'class_name': str,
                    'confidence': float
                }
        """
        results = self.model(image, conf=self.conf, imgsz=self.imgsz, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
                
            for box in boxes:
                # 获取边界框
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = xyxy.astype(int)
                
                # 获取中心点
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                
                # 获取类别和置信度
                class_id = int(box.cls[0].item())
                class_name = self.class_names[class_id]
                confidence = float(box.conf[0].item())
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'center': (cx, cy),
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence
                })
        
        return detections
    
    def draw_detections(self, image, detections, font_scale=0.6, thickness=2):
        """
        在图像上绘制检测结果

        Args:
            image: BGR图像
            detections: detect()的返回结果
            font_scale: 文字缩放（高分辨率图需调大，如 2592 宽用 2.0）
            thickness: 线宽
        """
        drawn = image.copy()
        
        # 颜色映射
        colors = [
            (0, 255, 0),    # 绿
            (255, 0, 0),    # 蓝
            (0, 0, 255),    # 红
            (255, 255, 0),  # 青
            (0, 255, 255),  # 黄
            (255, 0, 255),  # 紫
        ]
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class_name']
            conf = det['confidence']
            cx, cy = det['center']
            
            # 选择颜色
            color = colors[det['class_id'] % len(colors)]
            
            # 绘制边界框
            cv2.rectangle(drawn, (x1, y1), (x2, y2), color, 2)
            
            # 绘制中心点
            cv2.circle(drawn, (int(cx), int(cy)), 5, color, -1)
            
            # 绘制标签
            label = f"{class_name} {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                        font_scale, thickness)[0]
            cv2.rectangle(drawn, (x1, y1 - label_size[1] - 10),
                          (x1 + label_size[0], y1), color, -1)
            cv2.putText(drawn, label, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (255, 255, 255), thickness)
        
        return drawn


if __name__ == "__main__":
    # 测试
    detector = YOLODetector()
    
    # 创建测试图像
    test_img = np.zeros((480, 640, 3), dtype=np.uint8)
    test_img[:] = (128, 128, 128)
    
    detections = detector.detect(test_img)
    print(f"检测到 {len(detections)} 个目标")
    
    drawn = detector.draw_detections(test_img, detections)
    cv2.imshow("Detection", drawn)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
