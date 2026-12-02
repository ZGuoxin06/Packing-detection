# -*- coding: utf-8 -*-
"""
图案识别分类头（轻量 CNN，离线训练/微调 + 推理）
=================================================
用途: 任务三对带图案道具做迁移识别——赛前图案未知，现场快速采图微调后立即分拣。

结构: 4 层卷积 + 批量归一化 + 自适应池化 + 全连接，输入 64×64×3。
全程离线，不下载任何预训练权重（用随机初始化 + 现场微调）。

训练数据目录（按类别分子文件夹）:
    pattern_data/
        star/   *.jpg
        cross/  *.jpg
        .../    *.jpg

训练:
    python -m src.vision.pattern_classifier --data pattern_data \
        --out weights/pattern_best.pth --epochs 30

推理:
    from src.vision.pattern_classifier import PatternClassifier
    clf = PatternClassifier("weights/pattern_best.pth")
    class_name, confidence = clf.classify(crop_bgr)
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn as nn

INPUT_SIZE = 64


class PatternNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _preprocess(bgr, augment=False):
    img = cv2.resize(bgr, (INPUT_SIZE, INPUT_SIZE))
    if augment:
        if np.random.rand() < 0.5:
            img = cv2.flip(img, 1)
        angle = np.random.uniform(-15, 15)
        m = cv2.getRotationMatrix2D((INPUT_SIZE / 2, INPUT_SIZE / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (INPUT_SIZE, INPUT_SIZE))
        bump = np.random.uniform(0.7, 1.3)
        img = np.clip(img.astype(np.float32) * bump, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def _load_dataset(data_dir):
    classes = sorted(d for d in os.listdir(data_dir)
                     if os.path.isdir(os.path.join(data_dir, d)))
    samples = []
    for ci, cls in enumerate(classes):
        cls_dir = os.path.join(data_dir, cls)
        for name in os.listdir(cls_dir):
            if not name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            img = cv2.imread(os.path.join(cls_dir, name))
            if img is None:
                continue
            samples.append((img, ci))
    return classes, samples


def _to_tensor(batch, device):
    imgs = np.stack([t[0] for t in batch]).transpose(0, 3, 1, 2)
    labels = np.array([t[1] for t in batch], dtype=np.int64)
    return (torch.from_numpy(imgs).to(device),
            torch.from_numpy(labels).to(device))


def train(data_dir, out_path, epochs=30, batch_size=32, lr=1e-3):
    if not os.path.isdir(data_dir):
        print(f"[错误] 数据目录不存在: {data_dir}")
        print("       请先建目录: pattern_data/<图案类别>/<图片>.jpg")
        print("       例如 pattern_data/star/0.jpg, pattern_data/cross/0.jpg ...")
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"训练设备: {device}")
    classes, samples = _load_dataset(data_dir)
    if len(classes) == 0 or len(samples) == 0:
        print(f"[错误] 数据目录为空或格式不对: {data_dir}")
        return None
    print(f"检测到 {len(classes)} 个图案类: {classes}，共 {len(samples)} 张图")

    model = PatternNet(len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    n = len(samples)
    for epoch in range(1, epochs + 1):
        idx = np.random.permutation(n)
        model.train()
        total = correct = 0
        running_loss = 0.0
        for start in range(0, n, batch_size):
            batch_idx = idx[start:start + batch_size]
            batch_imgs = []
            batch_labels = []
            for i in batch_idx:
                img, ci = samples[i]
                batch_imgs.append(_preprocess(img, augment=True))
                batch_labels.append(ci)
            x = torch.from_numpy(np.stack(batch_imgs).transpose(0, 3, 1, 2)).to(device)
            y = torch.tensor(np.array(batch_labels), dtype=torch.long, device=device)
            logits = model(x)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(batch_idx)
            total += len(batch_idx)
            correct += int((logits.argmax(1) == y).sum())
        acc = correct / max(total, 1)
        print(f"epoch {epoch}/{epochs}  loss={running_loss / max(total, 1):.4f}  acc={acc:.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(model.state_dict(), out_path)
    meta_path = os.path.splitext(out_path)[0] + "_classes.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"classes": classes}, f, ensure_ascii=False)
    print(f"已保存: {out_path}")
    print(f"已保存: {meta_path}")
    return model


class PatternClassifier:
    def __init__(self, weights_path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        meta_path = os.path.splitext(weights_path)[0] + "_classes.json"
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"缺少类别映射文件: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.classes = json.load(f)["classes"]
        self.num_classes = len(self.classes)
        self.model = PatternNet(self.num_classes).to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()
        print(f"图案分类头已加载: {len(self.classes)} 类 {self.classes}")

    def classify(self, bgr_crop):
        """输入 BGR crop，返回 (class_name, confidence)。"""
        img = _preprocess(bgr_crop)
        x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = probs.max(dim=0)
        return self.classes[int(idx)], float(conf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="图案分类头训练")
    parser.add_argument("--data", required=True, help="按类别分子文件夹的数据目录")
    parser.add_argument("--out", default="weights/pattern_best.pth", help="输出权重路径")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(args.data, args.out, epochs=args.epochs,
          batch_size=args.batch_size, lr=args.lr)