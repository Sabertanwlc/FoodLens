#!/usr/bin/env python3
"""
初始化数据库：建表 + 导入营养数据 CSV
"""

import os
import csv
import sys
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

# 确保能找到同目录下的 models.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import Base, FoodItem, SYNC_DATABASE_URL


def init_db(force: bool = False):
    """创建所有表（如 force=True 则先删后建）"""
    engine = create_engine(SYNC_DATABASE_URL, echo=False)
    if force:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    print(f" 数据库表已创建: {SYNC_DATABASE_URL}")
    return engine


def import_nutrition_data(csv_path: str = None, engine=None):
    """从 CSV 导入营养数据到 food_items 表"""
    if csv_path is None:
        csv_path = os.path.join(os.path.dirname(__file__), "nutrition_data.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"营养数据 CSV 未找到: {csv_path}")

    if engine is None:
        engine = create_engine(SYNC_DATABASE_URL)

    with Session(engine) as session:
        # 检查是否已有数据
        existing = session.query(FoodItem).count()
        if existing > 0:
            print(f"️  food_items 表已有 {existing} 条记录，跳过导入")
            return existing

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            count = 0
            for row in reader:
                item = FoodItem(
                    name=row["name"],
                    display_name=row["display_name"],
                    category=row["category"],
                    calories_per_100g=float(row["calories_per_100g"]),
                    protein_per_100g=float(row["protein_per_100g"]),
                    carbs_per_100g=float(row["carbs_per_100g"]),
                    fat_per_100g=float(row["fat_per_100g"]),
                    fiber_per_100g=float(row["fiber_per_100g"]),
                )
                session.add(item)
                count += 1
            session.commit()

        print(f" 导入 {count} 条营养数据")
        return count


def main():
    engine = init_db(force=False)
    import_nutrition_data(engine=engine)

    # 验证
    with Session(engine) as session:
        total = session.query(FoodItem).count()
        print(f" food_items 表总计: {total} 条记录")
        sample = session.query(FoodItem).limit(3).all()
        for item in sample:
            print(f"   - {item}")


if __name__ == "__main__":
    main()
