#!/usr/bin/env python3
"""
模型推理：对单张图片进行分类，返回 Top-K 预测结果
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torchvision.transforms as T
from PIL import Image

from config import BEST_MODEL_PATH, DEVICE, NUM_CLASSES, IMAGE_SIZE


# ── 预处理（与验证集一致） ────────────────────────────
INFER_TRANSFORMS = T.Compose([
    T.Resize(256),
    T.CenterCrop(IMAGE_SIZE),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


def load_model(num_classes: int = NUM_CLASSES,
               model_path: str = BEST_MODEL_PATH,
               device: str = DEVICE):
    """加载训练好的模型"""
    from torchvision.models import resnet50
    model = resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, num_classes)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict(image_path: str, model, class_names: list[str],
            top_k: int = 5, device: str = DEVICE):
    """
    对单张图片进行预测，返回 Top-K [(类名, 置信度), ...]
    """
    image = Image.open(image_path).convert("RGB")
    tensor = INFER_TRANSFORMS(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        top_probs, top_indices = probs.topk(top_k, dim=1)

    results = [
        (class_names[idx], prob.item())
        for idx, prob in zip(top_indices[0], top_probs[0])
    ]
    return results


def predict_from_tensor(tensor: torch.Tensor, model,
                        class_names: list[str],
                        top_k: int = 5, device: str = DEVICE):
    """
    对预处理后的图像张量进行预测（供 API 使用）
    tensor shape: [1, 3, H, W]，已归一化
    """
    tensor = tensor.to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        top_probs, top_indices = probs.topk(top_k, dim=1)

    results = [
        (class_names[idx], prob.item())
        for idx, prob in zip(top_indices[0], top_probs[0])
    ]
    return results


if __name__ == "__main__":
    import sys
    import json
    from dataset import prepare_food101

    if len(sys.argv) < 2:
        print("用法: python predict.py <图片路径>")
        sys.exit(1)

    img_path = sys.argv[1]
    _, _, _, class_names = prepare_food101()

    print(f" 加载模型 …")
    model = load_model()

    print(f" 预测: {img_path}")
    results = predict(img_path, model, class_names)

    print(f"\nTop-5 预测结果:")
    for rank, (name, prob) in enumerate(results, 1):
        print(f"  {rank}. {name} ({prob:.1%})")
