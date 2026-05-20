#!/usr/bin/env python3
"""
工具函数：显卡检查、类别名加载、简易演示
"""

import os
import sys
import json
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MODEL_DIR, DATA_DIR, FOOD101_RAW_DIR


def check_device():
    """打印可用设备信息"""
    if torch.cuda.is_available():
        print(f" CUDA 可用: {torch.cuda.get_device_name(0)}")
        print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("️  CUDA 不可用，使用 CPU（训练会很慢，建议用 GPU）")
    print(f"   PyTorch 版本: {torch.__version__}")


def load_class_names():
    """从训练好的 metrics.json 或 meta/classes.txt 加载类别名"""
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        return metrics["classes"]

    # fallback: 从原始数据集读取
    classes_path = os.path.join(FOOD101_RAW_DIR, "meta", "classes.txt")
    if os.path.exists(classes_path):
        with open(classes_path) as f:
            return [line.strip() for line in f]

    raise FileNotFoundError(f"类别文件未找到: {metrics_path} / {classes_path}")


def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    check_device()
