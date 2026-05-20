"""
FoodLens 简化训练脚本 — 专注训练，无 TensorBoard/管道等复杂环节
所有日志直接写入文件
"""
import os, sys, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "model"))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision.models import resnet50, ResNet50_Weights

from config import DEVICE, NUM_CLASSES, MODEL_DIR
from dataset import get_dataloaders
import gc

LOG = os.path.join(MODEL_DIR, "train_log.txt")
BEST_PATH = os.path.join(MODEL_DIR, "foodlens_best.pth")
LAST_PATH = os.path.join(MODEL_DIR, "foodlens_last.pth")

def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

# 清空旧日志
open(LOG, "w").close()

log(f"设备: {DEVICE}")
log(f"加载数据 ...")
train_loader, val_loader, test_loader, classes = get_dataloaders(batch_size=32)
log(f"训练: {len(train_loader.dataset)}, 验证: {len(val_loader.dataset)}, 测试: {len(test_loader.dataset)}, 类别: {len(classes)}")

log(f"构建 ResNet50 ...")
os.makedirs(MODEL_DIR, exist_ok=True)
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-4)
scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

best_acc = 0.0
EPOCHS = 30

log(f"开始训练 {EPOCHS} 个 epoch")

for epoch in range(EPOCHS):
    t0 = time.time()

    # 清理内存
    gc.collect()
    torch.cuda.empty_cache()

    # 每 epoch 重建 DataLoader
    train_loader, val_loader, _, _ = get_dataloaders(batch_size=32)

    # 训练
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0
    batch_count = 0
    for images, labels in train_loader:
        batch_count += 1
        if batch_count == 1:
            log(f"  epoch {epoch+1} 开始训练 ...")
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * images.size(0)
        _, pred = outputs.max(1)
        train_total += labels.size(0)
        train_correct += pred.eq(labels).sum().item()

    train_loss /= train_total
    train_acc = 100.0 * train_correct / train_total

    # 验证
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, pred = outputs.max(1)
            val_total += labels.size(0)
            val_correct += pred.eq(labels).sum().item()

    val_loss /= val_total
    val_acc = 100.0 * val_correct / val_total
    scheduler.step()

    elapsed = time.time() - t0
    lr = optimizer.param_groups[0]["lr"]

    log(f"[{epoch+1:2d}/{EPOCHS}] train_loss={train_loss:.4f} train_acc={train_acc:.2f}%  val_loss={val_loss:.4f} val_acc={val_acc:.2f}%  lr={lr:.1e}  {elapsed:.0f}s")

    # 保存最优
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), BEST_PATH)
        log(f"  最优模型保存 (val_acc={best_acc:.2f}%)")

    # 保存断点
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_acc": best_acc,
        "val_acc": val_acc,
    }, LAST_PATH)

# 测试 — 使用保存的最优模型
if os.path.exists(BEST_PATH):
    model.load_state_dict(torch.load(BEST_PATH, map_location=DEVICE, weights_only=True))
    log(f"加载最优模型进行评估 (val_acc={best_acc:.2f}%)")
model.eval()
test_loss, test_correct, test_total = 0.0, 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss += loss.item() * images.size(0)
        _, pred = outputs.max(1)
        test_total += labels.size(0)
        test_correct += pred.eq(labels).sum().item()

test_acc = 100.0 * test_correct / test_total
log(f"\n[DONE] 最优 val_acc={best_acc:.2f}%, test_acc={test_acc:.2f}%")
log(f"模型保存至: {MODEL_DIR}")
