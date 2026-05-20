"""
模型配置：超参数、路径、Food-101 类别列表
"""

import os
import torch

# ── 路径 ──────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "model", "checkpoints")

# ── 数据集 ────────────────────────────────────────────
NUM_CLASSES = 101
IMAGE_SIZE = 224

# Food-101 下载后自动解压到此
FOOD101_RAW_DIR = os.path.join(DATA_DIR, "food-101")
FOOD101_META_DIR = os.path.join(FOOD101_RAW_DIR, "meta")

# ── 训练超参数 ────────────────────────────────────────
BATCH_SIZE = 32  # 降低 batch size 减少 GPU 内存压力
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9
NUM_WORKERS = 0  # Windows 下多进程不稳定，用 0 确保可靠性

# ── 学习率调度 ────────────────────────────────────────
LR_STEP_SIZE = 10
LR_GAMMA = 0.1

# ── 设备 ──────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── 模型保存 ──────────────────────────────────────────
os.makedirs(MODEL_DIR, exist_ok=True)
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "foodlens_best.pth")
LAST_MODEL_PATH = os.path.join(MODEL_DIR, "foodlens_last.pth")
