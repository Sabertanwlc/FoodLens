"""
Pydantic 请求/响应模型
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ── FoodItem ──────────────────────────────────────────

class FoodItemOut(BaseModel):
    id: int
    name: str
    display_name: str
    category: str
    calories_per_100g: float
    protein_per_100g: float
    carbs_per_100g: float
    fat_per_100g: float
    fiber_per_100g: float

    model_config = {"from_attributes": True}


# ── Prediction ────────────────────────────────────────

class PredictionItem(BaseModel):
    class_name: str
    display_name: str
    confidence: float
    nutrition: FoodItemOut


class PredictionResponse(BaseModel):
    top_prediction: PredictionItem
    alternatives: list[PredictionItem] = []


# ── User ──────────────────────────────────────────────

class UserCreate(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)


class UserOut(BaseModel):
    id: int
    username: str
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Meal Record ───────────────────────────────────────

class MealCreate(BaseModel):
    user_id: int
    food_item_id: int
    serving_grams: float = Field(default=100.0, ge=10, le=2000)
    confidence: Optional[float] = None
    image_path: Optional[str] = None


class MealOut(BaseModel):
    id: int
    user_id: int
    food_item_id: int
    serving_grams: float
    confidence: Optional[float]
    image_path: Optional[str]
    eaten_at: datetime
    food_item: Optional[FoodItemOut] = None

    model_config = {"from_attributes": True}


# ── Stats ─────────────────────────────────────────────

class DailyStats(BaseModel):
    date: str
    total_calories: float
    total_protein: float
    total_carbs: float
    total_fat: float
    total_fiber: float
    meal_count: int


class StatsResponse(BaseModel):
    daily: list[DailyStats] = []
    averages: DailyStats | None = None
