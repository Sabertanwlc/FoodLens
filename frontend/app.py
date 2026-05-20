#!/usr/bin/env python3
"""
FoodLens — 食物识别与营养分析系统 (Streamlit 前端)
"""

import os
import time
from datetime import datetime

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from PIL import Image
import io

API_BASE = os.getenv("FOODLENS_API", "http://localhost:8000")

st.set_page_config(page_title="FoodLens", page_icon="🍽️", layout="wide")

# ── CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    .card {
        background: white;
        border-radius: 16px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 1px 8px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
        border: 1px solid #f0f0f0;
    }
    .conf-high { color: #27ae60; font-weight:600; }
    .conf-mid  { color: #f39c12; font-weight:600; }
    .conf-low  { color: #e74c3c; font-weight:600; }
    .nutri-item { text-align:center; background:#f8f9fa; border-radius:10px; padding:0.4rem 0.6rem; }
    .nutri-item .val { font-size:1.05rem; font-weight:700; }
    .nutri-item .lbl { font-size:0.7rem; color:#888; }
    .pbar { background:#eee; border-radius:6px; height:6px; margin:3px 0; }
    .pbar-fill { height:6px; border-radius:6px; }
    .total-row {
        display:flex; justify-content:space-around; padding:0.8rem 0;
        background:#fff5f5; border-radius:12px; margin-top:0.5rem;
    }
    .total-item { text-align:center; }
    .total-item .val { font-size:1.3rem; font-weight:700; }
    .total-item .lbl { font-size:0.75rem; color:#888; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# 辅助函数
# ══════════════════════════════════════════════════════

def api_get(path):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status(); return r.json()
    except: return None

def api_post(path, data=None, files=None):
    try:
        r = requests.post(f"{API_BASE}{path}", json=data, files=files, timeout=30)
        r.raise_for_status(); return r.json()
    except:
        return None

def get_user_id(username):
    r = api_get(f"/users/find?username={username}")
    if r: return r["id"]
    r = api_post("/users", data={"username": username})
    return r["id"] if r else None


# ══════════════════════════════════════════════════════
# 侧边栏
# ══════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🍽️ FoodLens")
    st.markdown("---")
    username = st.text_input("👤 用户名", value="demo_user")
    if st.button("登录 / 注册", use_container_width=True):
        uid = get_user_id(username)
        if uid:
            st.session_state.user_id = uid
            st.session_state.username = username
            st.rerun()
    if st.session_state.get("user_id"):
        st.success(f"✅ {st.session_state.username}")
    st.markdown("---")
    page = st.radio("导航", ["📷 拍照识别", "📊 饮食记录", "📚 食物字典", "ℹ️ 关于"],
                    label_visibility="collapsed")


# ══════════════════════════════════════════════════════════════════════
# 📷 拍照识别
# ══════════════════════════════════════════════════════════════════════

if page == "📷 拍照识别":
    st.markdown("## 📷 拍照识别")
    st.markdown("上传照片，AI 自动识别食物并计算营养，每项可单独调整份量")

    if not st.session_state.get("user_id"):
        st.warning("← 请先在左侧登录"); st.stop()

    # ── 上传 ──
    uploaded_files = st.file_uploader(
        "选择照片（支持多选）", type=["jpg","jpeg","png"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.markdown(f"已选 **{len(uploaded_files)}** 张")
        if st.button("🔍 开始识别", type="primary"):
            progress = st.progress(0, text="识别中...")
            results = []
            for i, uf in enumerate(uploaded_files):
                progress.progress((i+1)/len(uploaded_files), text=f"识别: {uf.name}")
                uf.seek(0)
                img_bytes = uf.read()
                r = api_post("/predict", files={"file": (uf.name, img_bytes, uf.type)})
                if r:
                    results.append({
                        "name": uf.name,
                        "bytes": img_bytes,
                        "data": r,
                    })
            progress.empty()
            st.session_state.recog = results
            st.session_state.weights = [150] * len(results)
            st.rerun()

    # ── 识别结果显示 ──
    if st.session_state.get("recog"):
        st.markdown("---")
        st.markdown("### ✅ 识别结果")

        total_kcal = total_protein = total_carbs = total_fat = 0.0

        for idx, item in enumerate(st.session_state.recog):
            pred = item["data"]["top_prediction"]
            name = pred.get("display_name", pred["class_name"])
            conf = pred["confidence"]
            nutrition = pred.get("nutrition")

            # 恢复图片 bytes → PIL
            img = Image.open(io.BytesIO(item["bytes"]))

            # 左右并排：左图 + 右详情
            col_img, col_detail = st.columns([1, 2.2])

            with col_img:
                st.image(img, caption=item["name"], width=200)

            with col_detail:
                st.markdown(f"**{name}** <span class='conf-high'>({conf:.1%})</span>", unsafe_allow_html=True)

                # 独立克重输入
                weight = st.number_input(
                    f"⚖️ 份量 (g)", min_value=10, max_value=2000,
                    value=st.session_state.weights[idx], step=10,
                    key=f"w_{idx}",
                )
                st.session_state.weights[idx] = weight

                # 营养计算
                ratio = weight / 100.0
                kcal = nutrition["calories_per_100g"] * ratio if nutrition else 0
                protein = nutrition["protein_per_100g"] * ratio if nutrition else 0
                carbs   = nutrition["carbs_per_100g"] * ratio if nutrition else 0
                fat     = nutrition["fat_per_100g"] * ratio if nutrition else 0
                fiber   = nutrition["fiber_per_100g"] * ratio if nutrition else 0

                total_kcal += kcal
                total_protein += protein
                total_carbs += carbs
                total_fat += fat

                # 营养网格
                cols = st.columns(5)
                items = [
                    ("🔥 热量", f"{kcal:.0f}", "kcal"),
                    ("💪 蛋白", f"{protein:.1f}", "g"),
                    ("🌾 碳水", f"{carbs:.1f}", "g"),
                    ("🧈 脂肪", f"{fat:.1f}", "g"),
                    ("🥬 纤维", f"{fiber:.1f}", "g"),
                ]
                for col, (lbl, val, unit) in zip(cols, items):
                    col.markdown(f"<div class='nutri-item'><div class='val'>{val}</div><div class='lbl'>{lbl}</div>{unit}</div>",
                                unsafe_allow_html=True)

                # 备选
                if item["data"].get("alternatives"):
                    with st.expander("其他可能结果"):
                        for a in item["data"]["alternatives"]:
                            an = a.get("display_name", a["class_name"])
                            st.markdown(f"- {an} ({a['confidence']:.1%})")

            st.markdown("---" if idx < len(st.session_state.recog)-1 else "")

        # ── 汇总 ──
        st.markdown(f"""
        <div class='total-row'>
            <div class='total-item'><div class='val' style='color:#e74c3c;'>{total_kcal:.0f}</div><div class='lbl'>🔥 总热量 kcal</div></div>
            <div class='total-item'><div class='val'>{total_protein:.1f}</div><div class='lbl'>💪 蛋白 g</div></div>
            <div class='total-item'><div class='val'>{total_carbs:.1f}</div><div class='lbl'>🌾 碳水 g</div></div>
            <div class='total-item'><div class='val'>{total_fat:.1f}</div><div class='lbl'>🧈 脂肪 g</div></div>
        </div>
        """, unsafe_allow_html=True)

        # ── 保存与清空 ──
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("💾 保存全部", type="primary", use_container_width=True):
                saved = 0
                for idx, item in enumerate(st.session_state.recog):
                    pred = item["data"]["top_prediction"]
                    n = pred.get("nutrition")
                    if not n: continue
                    if api_post("/meals", data={
                        "user_id": st.session_state.user_id,
                        "food_item_id": n["id"],
                        "serving_grams": st.session_state.weights[idx],
                        "confidence": pred["confidence"],
                    }):
                        saved += 1
                if saved:
                    st.success(f"✅ 已保存 {saved} 条记录！")
                    st.session_state.recog = []
                    time.sleep(1)
                    st.rerun()
        with c2:
            if st.button("🗑️ 清空", use_container_width=True):
                st.session_state.recog = []
                st.rerun()


# ══════════════════════════════════════════════════════════════════════
# 📊 饮食记录
# ══════════════════════════════════════════════════════════════════════

elif page == "📊 饮食记录":
    st.markdown("## 📊 饮食记录")
    if not st.session_state.get("user_id"):
        st.warning("← 请先登录"); st.stop()

    uid = st.session_state.user_id
    tab1, tab2 = st.tabs(["📋 历史记录", "📈 营养统计"])

    with tab1:
        meals = api_get(f"/users/{uid}/meals?limit=100")
        if not meals:
            st.info("暂无记录")
        else:
            rows = []
            for m in meals:
                f = m.get("food_item", {})
                r = m["serving_grams"] / 100.0
                rows.append({
                    "时间": m["eaten_at"][:16] if m["eaten_at"] else "",
                    "食物": f.get("display_name", "?"),
                    "份量": f"{m['serving_grams']:.0f}g",
                    "热量": f"{f.get('calories_per_100g',0)*r:.0f}",
                    "蛋白": f"{f.get('protein_per_100g',0)*r:.1f}",
                    "碳水": f"{f.get('carbs_per_100g',0)*r:.1f}",
                    "脂肪": f"{f.get('fat_per_100g',0)*r:.1f}",
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with tab2:
        stats = api_get(f"/stats/{uid}?days=7")
        if stats and stats.get("daily"):
            df = pd.DataFrame(stats["daily"])
            df["date"] = pd.to_datetime(df["date"]).sort_values()
            fig = px.bar(df, x="date", y="total_calories",
                         title="每日热量摄入",
                         labels={"total_calories":"kcal","date":""},
                         color="total_calories",
                         color_continuous_scale=["#27ae60","#f39c12","#e74c3c"],
                         text="total_calories")
            fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
            fig.update_layout(showlegend=False, height=280)
            st.plotly_chart(fig, width="stretch")

            avg = stats.get("averages")
            if avg:
                st.markdown("#### 日均营养 vs 目标")
                for label, val, target, unit in [
                    ("🔥 热量", avg["total_calories"], 2000, "kcal"),
                    ("💪 蛋白", avg["total_protein"], 60, "g"),
                    ("🌾 碳水", avg["total_carbs"], 250, "g"),
                    ("🧈 脂肪", avg["total_fat"], 65, "g"),
                ]:
                    pct = min(val/target*100, 100)
                    c = "#27ae60" if pct <= 100 else "#e74c3c"
                    st.markdown(f"**{label}** {val:.0f}/{target} {unit}")
                    st.markdown(f"<div class='pbar'><div class='pbar-fill' style='width:{pct:.0f}%;background:{c}'></div></div>",
                                unsafe_allow_html=True)
        else:
            st.info("暂无统计数据")


# ══════════════════════════════════════════════════════════════════════
# 📚 食物字典
# ══════════════════════════════════════════════════════════════════════

elif page == "📚 食物字典":
    st.markdown("## 📚 食物字典")
    cat_map = {"全部":"","主菜":"main_course","甜点":"dessert","前菜":"appetizer",
               "沙拉":"salad","汤":"soup","肉类":"meat","早餐":"breakfast","配菜":"side"}
    cat = st.selectbox("筛选", list(cat_map.keys()))
    params = f"?category={cat_map[cat]}" if cat_map[cat] else ""
    foods = api_get(f"/foods{params}")
    if foods:
        st.markdown(f"共 {len(foods)} 种")
        for food in foods:
            with st.expander(f"{food['display_name']} ({food['name']})"):
                cols = st.columns(5)
                for col, (lbl, val, unit) in zip(cols, [
                    ("🔥 热量",f"{food['calories_per_100g']:.0f}","kcal/100g"),
                    ("💪 蛋白",f"{food['protein_per_100g']:.1f}","g"),
                    ("🌾 碳水",f"{food['carbs_per_100g']:.1f}","g"),
                    ("🧈 脂肪",f"{food['fat_per_100g']:.1f}","g"),
                    ("🥬 纤维",f"{food['fiber_per_100g']:.1f}","g"),
                ]):
                    col.markdown(f"<div style='text-align:center'><div style='font-size:1.2rem;font-weight:700'>{val}</div><div style='font-size:0.75rem;color:#888'>{lbl}</div></div>",
                                unsafe_allow_html=True)
    else:
        st.error("加载失败")


# ══════════════════════════════════════════════════════════════════════
# ℹ️ 关于
# ══════════════════════════════════════════════════════════════════════

elif page == "ℹ️ 关于":
    st.markdown("## ℹ️ 关于 FoodLens")
    st.markdown("""
    **FoodLens** — 拍照识别食物，实时分析营养，记录饮食日志。

    | 组件 | 技术 |
    |---|---|
    | 模型 | PyTorch + ResNet50 (Food-101, Test Acc 87%) |
    | API | FastAPI + SQLAlchemy |
    | 数据库 | SQLite (101 种食物) |
    | 前端 | Streamlit + Plotly |

    运行：`uvicorn api.main:app` + `streamlit run frontend/app.py`
    """)
