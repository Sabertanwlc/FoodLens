#!/usr/bin/env python3
"""
FoodLens API — FastAPI 后端
"""

import os
import sys
import uuid
import shutil
from datetime import datetime, date
from typing import Optional

# 确保路径正确
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import FoodItem, User, MealRecord, Base
from database.init_db import init_db as sync_init_db, import_nutrition_data
from api.deps import get_db, engine
from api.schemas import (
    PredictionResponse, PredictionItem,
    UserCreate, UserOut,
    MealCreate, MealOut,
    DailyStats, StatsResponse, FoodItemOut,
)

# ── FastAPI 应用 ─────────────────────────────────────
app = FastAPI(
    title="FoodLens API",
    description="食物识别与营养分析系统",
    version="1.0.0",
)

# ── 上传目录 ─────────────────────────────────────────
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── 模型（惰性加载） ─────────────────────────────────
_model = None
_class_names = None


def get_model():
    global _model, _class_names
    if _model is None:
        from model.predict import load_model
        from model.utils import load_class_names
        print(" 加载模型 …")
        _model = load_model()
        _class_names = load_class_names()
        print(f" 模型加载完成 ({len(_class_names)} 类)")
    return _model, _class_names


@app.on_event("startup")
async def startup():
    """启动时初始化数据库 + 导入营养数据"""
    # 同步初始化（SQLite 的异步支持需要先同步建表）
    sync_init_db(force=False)
    dbfile = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "data", "foodlens.db")
    if not os.path.exists(dbfile):
        # 首次启动需要导入营养数据
        import csv
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "database", "nutrition_data.csv")
        import_nutrition_data(csv_path=csv_path)
    # 预热模型（首次请求时冷启动也行）
    # get_model()


# ── 健康检查 ─────────────────────────────────────────

@app.get("/")
async def root():
    return {"service": "FoodLens API", "status": "ok"}


# ── 1. 图片上传 + 识别 ──────────────────────────────

@app.post("/predict", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """上传食物图片，返回识别结果 + 营养信息"""
    # 保存上传文件
    ext = os.path.splitext(file.filename or "image.jpg")[1] or ".jpg"
    filename = f"{uuid.uuid4().hex}{ext}"
    filepath = os.path.join(UPLOAD_DIR, filename)
    with open(filepath, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # 模型推理
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from model.config import IMAGE_SIZE

    model, class_names = get_model()

    INFER_TRANSFORMS = T.Compose([
        T.Resize(256),
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    image = Image.open(filepath).convert("RGB")
    tensor = INFER_TRANSFORMS(image).unsqueeze(0)

    import torch.nn.functional as F
    # 确保输入与模型在同一设备（GPU/CPU）
    from model.config import DEVICE
    tensor = tensor.to(DEVICE)
    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1)
        top_probs, top_indices = probs.topk(3)

    # 查询营养数据
    predictions = []
    for idx, prob in zip(top_indices[0], top_probs[0]):
        cls_name = class_names[idx]
        result = await db.execute(
            select(FoodItem).where(FoodItem.name == cls_name)
        )
        food_item = result.scalar_one_or_none()

        pred = PredictionItem(
            class_name=cls_name,
            display_name=food_item.display_name if food_item else cls_name,
            confidence=prob.item(),
            nutrition=FoodItemOut.model_validate(food_item) if food_item else None,
        )
        predictions.append(pred)

    return PredictionResponse(
        top_prediction=predictions[0],
        alternatives=predictions[1:],
    )


# ── 2. 用户管理 ──────────────────────────────────────

@app.post("/users", response_model=UserOut, status_code=201)
async def create_user(data: UserCreate, db: AsyncSession = Depends(get_db)):
    """创建新用户"""
    result = await db.execute(select(User).where(User.username == data.username))
    if result.scalar_one_or_none():
        raise HTTPException(400, f"用户名 '{data.username}' 已存在")

    user = User(username=data.username)
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


@app.get("/users/find", response_model=UserOut)
async def find_user(username: str, db: AsyncSession = Depends(get_db)):
    """按用户名查找用户（放在 /users/{id} 前面防止路由冲突）"""
    result = await db.execute(select(User).where(User.username == username))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(404, f"用户 '{username}' 不存在")
    return user


@app.get("/users/{user_id}", response_model=UserOut)
async def get_user(user_id: int, db: AsyncSession = Depends(get_db)):
    """获取用户信息"""
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(404, "用户不存在")
    return user


# ── 3. 饮食记录 ──────────────────────────────────────

@app.post("/meals", response_model=MealOut, status_code=201)
async def create_meal(data: MealCreate, db: AsyncSession = Depends(get_db)):
    """记录一餐"""
    # 验证用户存在
    user_result = await db.execute(select(User).where(User.id == data.user_id))
    if not user_result.scalar_one_or_none():
        raise HTTPException(404, "用户不存在")

    # 验证食物存在
    food_result = await db.execute(
        select(FoodItem).where(FoodItem.id == data.food_item_id)
    )
    food_item = food_result.scalar_one_or_none()
    if not food_item:
        raise HTTPException(404, "食物不存在")

    meal = MealRecord(
        user_id=data.user_id,
        food_item_id=data.food_item_id,
        serving_grams=data.serving_grams,
        confidence=data.confidence,
        image_path=data.image_path,
    )
    db.add(meal)
    await db.commit()
    await db.refresh(meal)

    # 返回时带上 food_item
    meal.food_item = food_item
    return meal


@app.get("/meals/{meal_id}", response_model=MealOut)
async def get_meal(meal_id: int, db: AsyncSession = Depends(get_db)):
    """获取一餐详情"""
    result = await db.execute(
        select(MealRecord).where(MealRecord.id == meal_id)
    )
    meal = result.scalar_one_or_none()
    if not meal:
        raise HTTPException(404, "记录不存在")

    # 加载关联的 food_item
    food_result = await db.execute(
        select(FoodItem).where(FoodItem.id == meal.food_item_id)
    )
    meal.food_item = food_result.scalar_one_or_none()
    return meal


@app.get("/users/{user_id}/meals", response_model=list[MealOut])
async def list_meals(
    user_id: int,
    limit: int = Query(default=20, le=100),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    """查询用户的饮食历史"""
    result = await db.execute(
        select(MealRecord)
        .where(MealRecord.user_id == user_id)
        .order_by(MealRecord.eaten_at.desc())
        .offset(offset)
        .limit(limit)
    )
    meals = result.scalars().all()

    # 批量加载 food_item
    food_ids = [m.food_item_id for m in meals]
    if food_ids:
        food_result = await db.execute(
            select(FoodItem).where(FoodItem.id.in_(food_ids))
        )
        food_map = {f.id: f for f in food_result.scalars().all()}
        for m in meals:
            m.food_item = food_map.get(m.food_item_id)

    return list(meals)


# ── 4. 营养统计 ──────────────────────────────────────

@app.get("/stats/{user_id}", response_model=StatsResponse)
async def get_stats(
    user_id: int,
    days: int = Query(default=7, le=30),
    db: AsyncSession = Depends(get_db),
):
    """获取用户指定天数的营养摄入统计"""
    from datetime import timedelta

    cutoff = datetime.utcnow() - timedelta(days=days)

    result = await db.execute(
        select(MealRecord, FoodItem)
        .join(FoodItem, MealRecord.food_item_id == FoodItem.id)
        .where(
            MealRecord.user_id == user_id,
            MealRecord.eaten_at >= cutoff,
        )
        .order_by(MealRecord.eaten_at)
    )
    rows = result.all()

    # 按日期汇总
    daily_map = {}
    for meal, food in rows:
        day_key = meal.eaten_at.strftime("%Y-%m-%d")
        if day_key not in daily_map:
            daily_map[day_key] = {
                "total_calories": 0.0,
                "total_protein": 0.0,
                "total_carbs": 0.0,
                "total_fat": 0.0,
                "total_fiber": 0.0,
                "meal_count": 0,
            }
        ratio = meal.serving_grams / 100.0
        daily_map[day_key]["total_calories"] += food.calories_per_100g * ratio
        daily_map[day_key]["total_protein"] += food.protein_per_100g * ratio
        daily_map[day_key]["total_carbs"]   += food.carbs_per_100g * ratio
        daily_map[day_key]["total_fat"]     += food.fat_per_100g * ratio
        daily_map[day_key]["total_fiber"]   += food.fiber_per_100g * ratio
        daily_map[day_key]["meal_count"]   += 1

    daily_stats = [
        DailyStats(date=d, **v) for d, v in sorted(daily_map.items())
    ]

    # 平均值
    if daily_stats:
        n = len(daily_stats)
        averages = DailyStats(
            date="avg",
            total_calories=sum(d.total_calories for d in daily_stats) / n,
            total_protein=sum(d.total_protein for d in daily_stats) / n,
            total_carbs=sum(d.total_carbs for d in daily_stats) / n,
            total_fat=sum(d.total_fat for d in daily_stats) / n,
            total_fiber=sum(d.total_fiber for d in daily_stats) / n,
            meal_count=sum(d.meal_count for d in daily_stats) // n,
        )
    else:
        averages = None

    return StatsResponse(daily=daily_stats, averages=averages)


# ── 5. 食物字典查询 ──────────────────────────────────

@app.get("/foods", response_model=list[FoodItemOut])
async def list_foods(
    category: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """查询可识别的食物列表（可按类别筛选）"""
    query = select(FoodItem).order_by(FoodItem.name)
    if category:
        query = query.where(FoodItem.category == category)
    result = await db.execute(query)
    return result.scalars().all()


@app.get("/foods/{food_id}", response_model=FoodItemOut)
async def get_food(food_id: int, db: AsyncSession = Depends(get_db)):
    """获取单个食物的营养信息"""
    result = await db.execute(select(FoodItem).where(FoodItem.id == food_id))
    food = result.scalar_one_or_none()
    if not food:
        raise HTTPException(404, "食物不存在")
    return food
