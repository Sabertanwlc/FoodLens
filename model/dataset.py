"""
Food-101 数据加载：自动下载 + 训练/验证集划分 + 数据增强
"""

import os
import shutil
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from config import (
    FOOD101_RAW_DIR, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS,
    NUM_CLASSES, DATA_DIR
)


def prepare_food101(root: str = DATA_DIR):
    """
    如果 Food-101 不存在则自动下载并解压。
    返回 train/val 各 101 类的图片路径列表。
    """
    if not os.path.exists(FOOD101_RAW_DIR):
        print(" 下载 Food-101 数据集 …")
        # torchvision 自带 Food-101，会自动下载到 root
        torchvision.datasets.Food101(root=root, download=True)

    # 读取官方的 train/test 划分
    meta_dir = os.path.join(FOOD101_RAW_DIR, "meta")
    with open(os.path.join(meta_dir, "train.txt")) as f:
        train_ids = [line.strip() for line in f]
    with open(os.path.join(meta_dir, "test.txt")) as f:
        test_ids = [line.strip() for line in f]

    images_dir = os.path.join(FOOD101_RAW_DIR, "images")
    train_paths = [os.path.join(images_dir, f"{i}.jpg") for i in train_ids]
    test_paths  = [os.path.join(images_dir, f"{i}.jpg") for i in test_ids]

    # 从 train 中分出 10% 作为验证集（按类别分层抽样）
    from collections import defaultdict
    class_to_paths = defaultdict(list)
    for p in train_paths:
        norm_p = os.path.normpath(p)
        cls_name = os.path.basename(os.path.dirname(norm_p))
        class_to_paths[cls_name].append(p)

    train_paths, val_paths = [], []
    for cls_name, paths in class_to_paths.items():
        split = int(0.9 * len(paths))
        train_paths.extend(paths[:split])
        val_paths.extend(paths[split:])

    # 类别名：从 meta/classes.txt 读取
    with open(os.path.join(meta_dir, "classes.txt")) as f:
        classes = [line.strip() for line in f]

    return train_paths, val_paths, test_paths, classes


# ── 数据增强 ──────────────────────────────────────────
TRAIN_TRANSFORMS = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE),
    T.RandomHorizontalFlip(p=0.5),
    T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = T.Compose([
    T.Resize(256),
    T.CenterCrop(IMAGE_SIZE),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


class Food101Dataset(Dataset):
    """从文件路径列表加载 Food-101 图片"""

    def __init__(self, image_paths, classes, transform=None):
        self.image_paths = image_paths
        self.classes = classes
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}
        self.transform = transform or VAL_TRANSFORMS

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        # 直接用 PIL 加载（比 torchvision.io.decode_image 更稳定）
        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # 从路径中提取类别名: "images/apple_pie/xxxx.jpg" → "apple_pie"
        norm_path = os.path.normpath(path)
        cls_name = os.path.basename(os.path.dirname(norm_path))
        label = self.class_to_idx[cls_name]

        return image, label


def get_dataloaders(batch_size: int = BATCH_SIZE):
    """
    返回 train_loader, val_loader, test_loader + class_names
    """
    train_paths, val_paths, test_paths, classes = prepare_food101()

    train_dataset = Food101Dataset(train_paths, classes, TRAIN_TRANSFORMS)
    val_dataset   = Food101Dataset(val_paths,   classes, VAL_TRANSFORMS)
    test_dataset  = Food101Dataset(test_paths,  classes, VAL_TRANSFORMS)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False
    )

    return train_loader, val_loader, test_loader, classes
