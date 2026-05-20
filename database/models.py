"""
SQLAlchemy ORM 模型
"""

import os
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Float,
    DateTime, ForeignKey, Text
)
from sqlalchemy.orm import DeclarativeBase, relationship


# ── 数据库路径 ────────────────────────────────────────
DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(DB_DIR, exist_ok=True)
DATABASE_URL = f"sqlite+aiosqlite:///{os.path.join(DB_DIR, 'foodlens.db')}"
# 同步引擎（用于初始化）
SYNC_DATABASE_URL = f"sqlite:///{os.path.join(DB_DIR, 'foodlens.db')}"


class Base(DeclarativeBase):
    pass


class FoodItem(Base):
    """菜品营养信息"""
    __tablename__ = "food_items"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    display_name = Column(String(200), nullable=False)
    category = Column(String(50), nullable=False)
    calories_per_100g = Column(Float, nullable=False)
    protein_per_100g = Column(Float, nullable=False, default=0)
    carbs_per_100g = Column(Float, nullable=False, default=0)
    fat_per_100g = Column(Float, nullable=False, default=0)
    fiber_per_100g = Column(Float, nullable=False, default=0)

    meal_records = relationship("MealRecord", back_populates="food_item")

    def __repr__(self):
        return f"<FoodItem {self.name} ({self.calories_per_100g} kcal/100g)>"


class User(Base):
    """用户"""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    meal_records = relationship("MealRecord", back_populates="user")

    def __repr__(self):
        return f"<User {self.username}>"


class MealRecord(Base):
    """每餐记录"""
    __tablename__ = "meal_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    food_item_id = Column(Integer, ForeignKey("food_items.id"), nullable=False)
    serving_grams = Column(Float, nullable=False, default=100.0)
    confidence = Column(Float, nullable=True)
    image_path = Column(String(500), nullable=True)
    eaten_at = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="meal_records")
    food_item = relationship("FoodItem", back_populates="meal_records")

    def __repr__(self):
        return f"<MealRecord user={self.user_id} food={self.food_item_id} {self.serving_grams}g>"
