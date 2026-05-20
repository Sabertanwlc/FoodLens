# 🍽️ FoodLens — 食物识别与营养分析系统

> 拍照即知营养 | 基于深度学习 + FastAPI + Streamlit 的全栈机器学习应用

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-orange)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-green)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.57-red)](https://streamlit.io)

---

## 目录

- [1. 项目背景](#1-项目背景)
- [2. 项目目标](#2-项目目标)
- [3. 技术架构](#3-技术架构)
- [4. 整体路线](#4-整体路线)
- [5. 数据集](#5-数据集)
- [6. 模型方案](#6-模型方案)
- [7. 最终成果](#7-最终成果)
- [8. 快速开始](#8-快速开始)
- [9. API 接口](#9-api-接口)
- [10. 项目结构](#10-项目结构)
- [11. 核心文件说明](#11-核心文件说明)
- [12. 遇到的问题与解决方案](#12-遇到的问题与解决方案)
- [13. 后续优化方向](#13-后续优化方向)
- [14. License](#14-license)

---

## 1. 项目背景

FoodLens 是一个**端到端的食物图像识别与营养追踪系统**。用户在 Web 界面上传食物照片，系统自动识别菜品并返回热量、蛋白质、碳水、脂肪等营养信息，同时支持饮食记录与统计追踪。

本项目覆盖完整的机器学习工程链路：**数据采集 → 模型训练 → 数据库设计 → RESTful API → 前端展示 → Docker 部署**，适合作为简历中的全栈 ML 项目展示。

**核心功能：**

- 📷 **拍照识别**：上传一张或多张食物照片，AI 自动识别菜品
- 🔬 **营养分析**：实时计算每份食物的热量与三大宏量营养素
- 📊 **饮食记录**：自定义每项份量（克重），一键保存到日志
- 📈 **统计追踪**：日/周热量柱状图，营养目标进度对比
- 📚 **食物字典**：101 种可识别食物的完整营养数据库

---

## 2. 项目目标

| 目标 | 达成标准 | 状态 |
|------|---------|------|
| 训练图像分类模型 | ResNet50 在 Food-101 上 Top-1 准确率 ≥ 80% | ✅ **87.16%** |
| 构建营养数据库 | 覆盖 101 类食物的热量、蛋白、碳水、脂肪、纤维 | ✅ 101 条记录 |
| 提供 RESTful API | 图片识别、用户管理、饮食记录、统计查询 | ✅ 9 个端点 |
| 开发 Web 前端 | 完整交互流程：上传→识别→营养→保存→统计 | ✅ 4 页面 |
| 容器化部署 | Docker Compose 一键启动 | ✅ |
| 项目可写入简历 | 从模型到前端的完整全栈项目 | ✅ |

---

## 3. 技术架构

```
┌───────────┐     ┌───────────┐     ┌───────────┐     ┌───────────┐
│ Streamlit │────▶│  FastAPI  │────▶│  PyTorch  │────▶│  SQLite   │
│  前端     │     │  后端     │     │  ResNet50 │     │  数据库   │
│  :8501    │◀────│  :8000    │◀────│  模型     │◀────│           │
└───────────┘     └───────────┘     └───────────┘     └───────────┘
```

| 层级 | 技术 | 版本 | 用途 |
|------|------|------|------|
| 深度学习 | PyTorch + torchvision | 2.11 / 0.20 | ResNet50 模型训练与推理 |
| 后端框架 | FastAPI | 0.136 | RESTful API |
| ORM | SQLAlchemy | 2.0 | 异步数据库访问 |
| 数据库 | SQLite | — | 开发存储（可切换 PostgreSQL） |
| 前端 | Streamlit + Plotly | 1.57 | Web 交互与可视化 |
| 部署 | Docker Compose | — | 多容器编排 |
| 硬件 | NVIDIA RTX 4070 Laptop | 8 GB | GPU 训练 |

---

## 4. 整体路线

```mermaid
flowchart TD
    A[Food-101 数据集] --> B[分层抽样 90/10]
    B --> C[Train: 68,175 ｜ Val: 7,575 ｜ Test: 25,250]
    C --> D[ResNet50 迁移学习]
    D --> E[30 Epochs 训练]
    E --> F[模型 Test Acc 87.16%]
    F --> G[营养数据库 101 类]
    G --> H[FastAPI + SQLAlchemy]
    H --> I[Streamlit Web 界面]
    I --> J[Docker Compose 部署]
```

设计原则：

- 使用 **迁移学习**，在 ImageNet 预训练基础上微调，而非从头训练
- 验证集采用 **按类别分层抽样**，避免数据泄漏
- 训练过程支持 **断点续训**，应对长时间训练的不确定性
- 前端采用 **每项独立克重输入**，满足不同食物的实际份量差异

---

## 5. 数据集

使用 [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)（ETH Zurich 发布），这是图像识别领域的标准 benchmark。

| 属性 | 值 |
|------|-----|
| 类别数 | 101 种中西餐 |
| 总图片数 | 101,000 张 |
| 每类图片 | 1,000 张（750 训练 / 250 测试） |
| 图片格式 | JPEG |
| 下载体积 | ~5 GB |

**数据划分：**

| 集合 | 每类张数 | 总张数 | 来源 |
|------|---------|--------|------|
| 训练集 | 675 | **68,175** | 官方训练集 90%（分层抽样） |
| 验证集 | 75 | **7,575** | 官方训练集 10%（分层抽样） |
| 测试集 | 250 | **25,250** | 官方测试集 |

**数据增强（训练集）：** RandomResizedCrop、RandomHorizontalFlip、ColorJitter

---

## 6. 模型方案

| 组件 | 方案 |
|------|------|
| 基础架构 | ResNet50 |
| 预训练权重 | ImageNet (IMAGENET1K_V2) |
| 分类头 | Linear(2048, 101) |
| 参数量 | 23.7M |
| 优化器 | SGD (momentum=0.9, weight_decay=1e-4) |
| 学习率 | StepLR: 1e-3 → (epoch 10) → 1e-4 → (epoch 20) → 1e-5 |
| Batch Size | 32 |
| 损失函数 | CrossEntropyLoss |

---

## 7. 最终成果

### 训练曲线

```
验证准确率
  85% ┤
  80% ┤                    ┌──81.54%🏆
     │              ┌──80% │
  75% ┤     ┌──73%  │      │
     │  ┌69% │      │      │
  70% ┤  │   │      │      │
     │  │   │      │      │
  65% ┤  │   │      │      │
     │  │   │      │      │
  60% ┤59%  │      │      │
     └──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬─
        2  4  6  8 10 12 14 16 18 20 22 24 26 28 30
                 ↑LR↓       ↑LR↓
```

### 最终指标

| 指标 | 值 |
|------|-----|
| **最优验证准确率** | **81.54%** |
| **测试集准确率（最优模型）** | **87.16%** |
| 测试损失 | 0.463 |
| 训练总耗时 | ~8.5 小时 (RTX 4070) |
| 模型文件 | 95.2 MB |

### 识别示例

| 上传图片 | 识别结果 | 置信度 |
|---------|---------|--------|
| 🍔 汉堡 | Hamburger | 89.0% |
| 🍕 披萨 | Pizza | 100.0% |
| 🍣 寿司 | Sushi | 98.8% |
| 🥩 牛排 | Filet Mignon | 67.2%（同为牛肉类，合理混淆） |

---

## 8. 快速开始

### 环境要求

- Python 3.10+
- CUDA 兼容 GPU（推荐，CPU 也可但训练慢 10 倍以上）
- 至少 10 GB 磁盘空间（含数据集）

### 方式一：本地运行

```bash
# 1. 克隆仓库
git clone https://github.com/YOUR_USERNAME/FoodLens.git
cd FoodLens

# 2. 安装依赖
pip install -r requirements.txt

# 3. 初始化数据库
python -m database.init_db

# 4. 启动 API（终端 1）
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 5. 启动前端（终端 2）
streamlit run frontend/app.py --server.port 8501
```

访问 Web 界面：http://localhost:8501

### 方式二：Docker 一键启动

```bash
docker compose up --build
```

### 训练模型（可选，已有预训练权重）

```bash
python model/train.py
# 或简化版
python train_simple.py
```

> **注意**：模型训练需要下载 Food-101 数据集（~5 GB），训练时长约 8 小时（RTX 4070）或更长（CPU）。

---

## 9. API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | 健康检查 |
| `POST` | `/predict` | 上传图片 → 识别 + 营养查询 |
| `POST` | `/users` | 创建用户 |
| `GET` | `/users/find?username=` | 按用户名查找 |
| `GET` | `/users/{id}` | 获取用户信息 |
| `POST` | `/meals` | 记录一餐 |
| `GET` | `/users/{id}/meals` | 饮食历史 |
| `GET` | `/stats/{id}?days=7` | 营养统计 |
| `GET` | `/foods` | 食物字典 |
| `GET` | `/foods/{id}` | 单个食物营养 |

### 调用示例

```python
import requests

# 识别图片
with open('pizza.jpg', 'rb') as f:
    r = requests.post('http://localhost:8000/predict', files={'file': f})
    print(r.json()['top_prediction']['display_name'])
    # → Pizza

# 创建用户
r = requests.post('http://localhost:8000/users', json={'username': 'demo'})

# 获取食物字典
r = requests.get('http://localhost:8000/foods')
```

API 交互文档（FastAPI Swagger）：http://localhost:8000/docs

---

## 10. 项目结构

```
foodlens/
├── model/                    # 模型训练与推理
│   ├── train.py              # 训练脚本（TensorBoard + 断点续训）
│   ├── train_simple.py       # 简化训练脚本（推荐）
│   ├── predict.py            # 模型推理
│   ├── dataset.py            # Food-101 数据加载与预处理
│   ├── config.py             # 超参数与路径配置
│   └── utils.py              # 工具函数
├── api/                      # FastAPI 后端
│   ├── main.py               # 应用入口与 9 个路由
│   ├── schemas.py            # Pydantic 请求/响应模型
│   └── deps.py               # 异步数据库依赖注入
├── database/                 # 数据库层
│   ├── models.py             # SQLAlchemy ORM（3 张表）
│   ├── init_db.py            # 建表 + 营养数据导入
│   └── nutrition_data.csv    # 101 种食物营养数据
├── frontend/                 # Streamlit 前端
│   └── app.py                # 4 页面 Web 应用
├── data/                     # 数据集与数据库文件（gitignored）
├── Dockerfile                # API 容器化
├── docker-compose.yml        # API + 前端双容器编排
├── .gitignore                # 排除数据、模型、缓存
├── requirements.txt          # Python 依赖
└── PROJECT_REPORT.md         # 完整项目报告
```

---

## 11. 核心文件说明

### 模型训练

| 文件 | 用途 |
|------|------|
| `model/train.py` | 完整训练脚本，支持 TensorBoard 可视化、断点续训、StepLR 调度。30 个 epoch 自动保存最优模型和最后断点 |
| `model/train_simple.py` | 简化训练脚本（推荐），无 TensorBoard，每 epoch 重建 DataLoader 解决 Windows 兼容性问题，直接写日志文件 |
| `model/dataset.py` | Food-101 数据加载、分层抽样、训练/验证/测试三集合划分、数据增强（RandomResizedCrop + HorizontalFlip + ColorJitter） |
| `model/config.py` | 统一超参数管理：batch size、学习率、epochs、设备检测、路径配置 |
| `model/predict.py` | 单图推理，Top-K 预测，支持从 checkpoint 加载模型 |
| `model/utils.py` | 设备检测、类别名加载、参数量统计 |

### API 后端

| 文件 | 用途 |
|------|------|
| `api/main.py` | FastAPI 应用，9 个端点：图片上传预测、用户 CRUD、饮食记录 CRUD、营养统计、食物字典查询 |
| `api/schemas.py` | Pydantic 模型：请求体校验、响应序列化 |
| `api/deps.py` | 异步 SQLAlchemy 会话注入 |

### 数据库

| 文件 | 用途 |
|------|------|
| `database/models.py` | SQLAlchemy ORM 模型：`FoodItem`（101 种食物营养）、`User`（用户）、`MealRecord`（饮食记录） |
| `database/init_db.py` | 初始化数据库表，从 `nutrition_data.csv` 导入营养数据 |
| `database/nutrition_data.csv` | 手动整理的 101 种食物每百克营养数据（热量、蛋白、碳水、脂肪、纤维） |

### 前端

| 文件 | 用途 |
|------|------|
| `frontend/app.py` | Streamlit 4 页面：拍照识别（支持批量上传 + 每项独立克重调整）、饮食记录（历史 + 统计图表）、食物字典（分类筛选）、关于 |

---

## 12. 遇到的问题与解决方案

### 问题 1：验证集切分导致准确率异常
**现象**：验证准确率始终约 0.95%，等于随机猜测（1/101）。
**原因**：`train_paths[split:]` 取列表尾部 10%。由于文件按类别排列（先全部 apple_pie、再全部 baby_back_ribs…），尾部只有最后 11 个类别，其余 90 类从未出现在验证集中。
**解决**：改为按类别分层抽样，每类取 10% → 101/101 类全覆盖，验证准确率首轮即达 59.80%。

### 问题 2：Windows 环境兼容性
**现象**：emoji 字符导致 GBK 编码崩溃；DataLoader 多进程卡死；torchvision 图片解码不稳定。
**解决**：删除所有 .py 文件中的 emoji；`num_workers=0` + `pin_memory=False`；改用 PIL `Image.open`。

### 问题 3：训练中途 GPU 利用率骤降
**现象**：训练正常跑 1-2 个 epoch 后 GPU 降至个位数利用率，不再产出日志。
**原因**：多次中断训练（Ctrl+C / kill）后，遗留的 Python 僵尸进程持续占用 GPU 显存（7.5/8 GB），导致 CUDA 驱动挂起。
**解决**：`taskkill` 清理僵尸进程；每 epoch 重建 DataLoader；定期 `gc.collect()` + `torch.cuda.empty_cache()`。

### 问题 4：输出日志不可见
**现象**：Windows 管道缓冲导致 `print()` 输出不实时显示。
**解决**：`print = partial(print, flush=True)` + 同步写入日志文件。

### 问题 5：API 推理 500 错误
**现象**：上传图片后 `/predict` 返回 500。
**原因**：模块导入路径错误 + 输入张量未移至 GPU。
**解决**：`sys.path.insert` 修正路径；推理前 `tensor.to(DEVICE)`。

### 问题 6：前端用户系统不完善
**现象**：用户无法注册，meal 硬编码 user_id=1。
**解决**：后端增加 `GET /users/find?username=` 端点；前端实现登录/自动注册。

### 问题 7：测试评估使用错误模型
**现象**：测试评估用了最后一个 epoch 的模型，而非最优模型。
**解决**：测试前从 `foodlens_best.pth` 加载最优权重。

---

## 13. 后续优化方向

| 方向 | 预期提升 | 难度 |
|------|---------|------|
| Test-Time Augmentation（预测多增强取平均） | +2~3% acc | 低 |
| Cosine Annealing 替换 StepLR | +1~2% | 低 |
| 数据增强升级（RandAugment / CutMix） | +1~3% | 中 |
| FC 层前加 Dropout(0.5) | +0.5~1% | 低 |
| 50-100 epoch 延长训练 | +1~2% | 低 |
| 标签平滑 Label Smoothing | +0.5~1% | 低 |
| 更大模型（ResNet101 / EfficientNet-B3） | +2~5% | 中 |
| PostgreSQL 生产化 | — | 低 |
| JWT 用户认证 | — | 中 |
| 一图多食识别 | — | 高 |
| 云端部署（AWS/GCP） | — | 低 |

---

## 14. License

MIT License

---

*项目报告详见 [PROJECT_REPORT.md](./PROJECT_REPORT.md)*
