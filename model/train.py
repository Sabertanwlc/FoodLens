#!/usr/bin/env python3
"""
FoodLens 模型训练脚本
在 Food-101 上微调 ResNet50，支持断点续训 + TensorBoard。
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from functools import partial
print = partial(print, flush=True)
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter

from config import (
    EPOCHS, LEARNING_RATE, WEIGHT_DECAY, MOMENTUM,
    LR_STEP_SIZE, LR_GAMMA, DEVICE, NUM_CLASSES,
    BEST_MODEL_PATH, LAST_MODEL_PATH, MODEL_DIR,
)
from dataset import get_dataloaders


def build_model(num_classes: int = NUM_CLASSES):
    """加载预训练 ResNet50，替换 FC 层"""
    from torchvision.models import resnet50, ResNet50_Weights
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def main():
    print(f"[INFO] 使用设备: {DEVICE}")
    print("[INFO] 加载数据 …")
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    print(f"  训练集: {len(train_loader.dataset)} 张")
    print(f"  验证集: {len(val_loader.dataset)} 张")
    print(f"  测试集: {len(test_loader.dataset)} 张")
    print(f"  类别数: {len(classes)}")

    print("[INFO] 构建模型 …")
    model = build_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = lr_scheduler.StepLR(
        optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA
    )

    writer = SummaryWriter(log_dir=os.path.join(MODEL_DIR, "logs"))
    best_acc = 0.0
    start_epoch = 0

    # 断点续训检查
    if os.path.exists(LAST_MODEL_PATH):
        print("[INFO] 检测到检查点，加载断点 …")
        checkpoint = torch.load(LAST_MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_acc = checkpoint.get("best_acc", 0.0)
        print(f"  [INFO] 从 epoch {start_epoch} 继续训练")

    print(f"\n{'='*50}")
    print(f"开始训练 ({EPOCHS} epochs)")
    print(f"{'='*50}")

    for epoch in range(start_epoch, EPOCHS):
        since = time.time()

        # 清理内存，防止累积
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        # 每 epoch 重建 DataLoader，防止 Windows 多 epoch 迭代卡死
        train_loader, val_loader, _, _ = get_dataloaders()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        elapsed = time.time() - since

        # ── TensorBoard ──
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/train", train_acc, epoch)
        writer.add_scalar("Acc/val", val_acc, epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        # ── 日志 ──
        log_line = (
            f"[{epoch+1:2d}/{EPOCHS}]  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.2f}%  "
            f"lr={optimizer.param_groups[0]['lr']:.1e}  "
            f"{elapsed:.0f}s"
        )
        print(log_line)
        # 同时写入日志文件
        with open(os.path.join(MODEL_DIR, "train_log.txt"), "a") as lf:
            lf.write(log_line + "\n")

        # ── 保存最优模型 ──
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"   最优模型保存 (val_acc={best_acc:.2f}%)")

        # ── 保存断点 ──
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_acc": best_acc,
            "val_acc": val_acc,
        }, LAST_MODEL_PATH)

    writer.close()

    # ── 最终测试集评估 ──
    print(f"\n{'='*50}")
    print("测试集评估 …")
    test_loss, test_acc = validate(model, test_loader, criterion, DEVICE)
    print(f"测试集: loss={test_loss:.4f}  acc={test_acc:.2f}%")

    # 保存最终指标到日志
    with open(os.path.join(MODEL_DIR, "train_log.txt"), "a") as lf:
        lf.write(f"\n[DONE] 训练完成！最优验证准确率: {best_acc:.2f}%\n")
        lf.write(f"测试集: loss={test_loss:.4f}  acc={test_acc:.2f}%\n")

    metrics = {
        "best_val_acc": best_acc,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "num_classes": NUM_CLASSES,
        "classes": classes,
    }
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[DONE] 训练完成！最优验证准确率: {best_acc:.2f}%")
    print(f"   测试准确率: {test_acc:.2f}%")
    print(f"   模型保存至: {MODEL_DIR}")


if __name__ == "__main__":
    main()
