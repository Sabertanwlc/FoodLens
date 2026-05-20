# FoodLens — 食物识别与营养分析系统
## 项目报告

---

## 一、项目介绍

FoodLens 是一个基于深度学习的**端到端食物图像识别与营养分析系统**。用户上传食物照片，系统自动识别菜品，返回热量、蛋白质、碳水、脂肪等营养信息，并支持饮食记录与统计追踪。

### 核心功能

- **📷 拍照识别**：单张或多张食物照片上传，AI 自动识别菜品
- **🔬 营养分析**：实时显示每份食物的热量、蛋白、碳水、脂肪、纤维
- **📊 饮食记录**：保存每餐记录，支持自定义份量（克重）
- **📈 统计追踪**：日/周热量摄入趋势、营养目标对比
- **📚 食物字典**：101 种可识别食物的完整营养数据库

---

## 二、项目目标

| 目标 | 达成标准 | 状态 |
|------|---------|------|
| 训练一个食物图像分类模型 | ResNet50 在 Food-101 上达到 80%+ Top-1 准确率 | ✅ 81.54% Val / 87.16% Test |
| 构建营养数据库 | 覆盖 Food-101 全部 101 类食物的营养数据 | ✅ 101 条记录 |
| 提供 RESTful API | 图片上传、识别、用户管理、饮食记录、统计 | ✅ 9 个端点 |
| 开发 Web 前端 | 拍照→识别→营养→保存→统计，完整流程 | ✅ 4 页面 Streamlit |
| 容器化部署 | Docker Compose 一键启动 | ✅ |


---

## 三、项目规划

### 整体架构

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│ Streamlit │───▶│ FastAPI  │───▶│  PyTorch │───▶│  SQLite  │
│  前端     │    │  后端    │    │  ResNet50│    │  数据库   │
│ :8501     │◀───│ :8000    │◀───│  模型    │◀───│          │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
```

### 技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| 深度学习 | PyTorch 2.11 + torchvision | ResNet50 模型训练与推理 |
| 后端框架 | FastAPI 0.136 | RESTful API 服务 |
| 数据库 ORM | SQLAlchemy 2.0 (异步) | 数据模型与持久化 |
| 数据库 | SQLite | 开发阶段轻量存储 |
| 前端 | Streamlit 1.57 + Plotly | Web 交互界面 |
| 依赖管理 | Docker Compose | 一键部署 |

### 项目结构

```
foodlens/
├── model/           # 模型训练与推理
│   ├── train.py        训练脚本（带 TensorBoard）
│   ├── predict.py      推理脚本
│   ├── dataset.py      数据加载与预处理
│   ├── config.py       超参数配置
│   └── utils.py        工具函数
├── train_simple.py  简化训练脚本（稳定版）
├── api/              # FastAPI 后端
│   ├── main.py         API 路由（9 个端点）
│   ├── schemas.py      Pydantic 响应模型
│   └── deps.py         依赖注入
├── database/         # 数据库层
│   ├── models.py       SQLAlchemy ORM
│   ├── init_db.py      数据库初始化
│   └── nutrition_data.csv  101 类营养数据
├── frontend/         # Streamlit 前端
│   └── app.py          4 页面 Web 应用
├── data/             # 数据集与数据库文件
├── docker-compose.yml
└── Dockerfile
```

---

## 四、如何实现

### 4.1 数据准备

使用 **Food-101 数据集**（ETH Zurich），包含 101 类常见中西餐，每类 1000 张图片。

**数据划分（分层抽样）：**

| 集合 | 每类张数 | 总量 | 来源 |
|------|---------|------|------|
| 训练集 | 675 | 68,175 | 官方 train.txt 的 90% |
| 验证集 | 75 | 7,575 | 官方 train.txt 的 10%（分层抽样） |
| 测试集 | 250 | 25,250 | 官方 test.txt |

**关键修复**：最初验证集切分采用了简单的列表尾部切片，导致只覆盖 11/101 类。修复为按类别分层抽样后，验证集准确率从 0.95%（随机猜）变为 59.80%（真实学习）。

**数据增强**：RandomResizedCrop、RandomHorizontalFlip、ColorJitter（训练集）

### 4.2 模型训练

**模型架构**：ResNet50（ImageNet 预训练权重 IMAGENET1K_V2）

| 超参数 | 值 |
|--------|-----|
| 优化器 | SGD (momentum=0.9) |
| 初始学习率 | 1e-3 |
| 学习率调度 | StepLR (epoch 10: ×0.1, epoch 20: ×0.1) |
| Batch Size | 32 |
| Epochs | 30 |
| 损失函数 | CrossEntropyLoss |
| 权重衰减 | 1e-4 |

**训练过程**：
```
Epoch 01: val_acc=59.80%  — 迁移学习快速起步
Epoch 05: val_acc=76.92%  — 快速上升期
Epoch 10: val_acc=79.45%  — 学习率 1e-3→1e-4，突破平台
Epoch 20: val_acc=81.27%  — 学习率 1e-4→1e-5，精调
Epoch 29: val_acc=81.54%  🏆 最优模型
Epoch 30: test_acc=87.06% — 最终测试评估
```

### 4.3 数据库设计

三张表：

```sql
food_items     — 101 道菜品营养数据（热量/蛋白/碳水/脂肪/纤维）
users          — 用户注册
meal_records   — 每餐记录（外键关联到用户和食物）
```

每百克营养数据示例：
```
Pizza: 266 kcal | 11.0g protein | 30.0g carbs | 12.0g fat
Sushi: 130 kcal | 6.0g protein | 24.0g carbs | 1.5g fat
```

### 4.4 API 设计

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 健康检查 |
| POST | `/predict` | 图片上传+识别+营养查询 |
| POST | `/users` | 创建用户 |
| GET | `/users/find?username=` | 按用户名查找 |
| GET | `/users/{id}` | 获取用户 |
| POST | `/meals` | 记录一餐 |
| GET | `/meals/{id}` | 获取一餐详情 |
| GET | `/users/{id}/meals` | 饮食历史 |
| GET | `/stats/{id}?days=7` | 营养统计 |
| GET | `/foods` | 食物字典查询 |

### 4.5 前端交互流程

```
登录 → 上传图片 → 批量识别 → 
  每项：显示图片 / 名称 / 置信度 / 份量滑条 / 营养计算 →
  汇总：总热量 / 蛋白 / 碳水 / 脂肪 →
  一键保存到饮食记录 →
  查看饮食历史 & 营养统计图表
```

---

## 五、实际执行

### 5.1 完成进度

| 阶段 | 状态 | 耗时 |
|------|------|------|
| 项目骨架搭建 | ✅ | ~1h |
| 数据集下载+解压 | ✅ | ~1.5h（Kaggle 镜像） |
| 模型训练 30 epochs | ✅ | ~8.5h |
| 数据库初始化 | ✅ | ~5min |
| API 开发与测试 | ✅ | ~1h |
| 前端开发与联调 | ✅ | ~2h |
| Docker 配置 | ✅ | ~30min |

### 5.2 运行方式

```bash
# 本地运行
cd foodlens
uvicorn api.main:app --host 0.0.0.0 --port 8000 &   # 终端1: API
streamlit run frontend/app.py --server.port 8501 &   # 终端2: 前端

# 或一键部署
docker compose up
```

### 5.3 最终指标

| 指标 | 值 |
|------|-----|
| 最优验证准确率 | **81.54%** |
| 测试集准确率（最优模型） | **87.16%** |
| 测试损失（最优模型） | 0.463 |
| 模型参数量 | 23.7M |
| 模型文件大小 | 95.2 MB |
| 总训练耗时 | ~8h 30min (RTX 4070 Laptop) |

---

## 六、遇到的问题与解决方案

### 问题 1：验证集切分 Bug
**现象**：val_acc 始终 ~0.95%（等于随机猜 1/101）
**根因**：`train_paths[split:]` 取列表尾部 10%，文件按类别排列，只覆盖了 11/101 类
**修复**：改为按类别分层抽样，每类取 10% 作为验证集

### 问题 2：Windows 环境兼容性
**现象**：
- emoji 字符导致 GBK 编码崩溃
- DataLoader 多进程（num_workers>0）卡死
- torchvision.io.decode_image 不稳定
**修复**：
- 删除所有 .py 文件中的 emoji
- 设置 `num_workers=0`、`pin_memory=False`
- 改用 PIL `Image.open()` 加载图片

### 问题 3：模型训练中途卡死
**现象**：训练正常跑 1~2 个 epoch 后 GPU 利用率骤降至个位数
**根因**：多次中断训练导致僵尸 Python 进程积累，占用 GPU 显存（~7.5/8 GB），CUDA 驱动挂起
**修复**：`taskkill` 清理僵尸进程 + 每 epoch 重建 DataLoader + 定期 `gc.collect()` / `torch.cuda.empty_cache()`

### 问题 4：输出日志不可见
**现象**：Windows 管道缓冲导致 `print()` 输出不实时显示
**修复**：添加 `print = partial(print, flush=True)` + 日志文件 `train_log.txt`

### 问题 5：API 模型加载失败
**现象**：`/predict` 返回 500 错误
**根因**：
- 模块导入路径错误（`from config import` 找不到）
- 输入张量未移至 GPU（`RuntimeError: Input type FloatTensor vs cuda.FloatTensor`）
**修复**：`sys.path.insert` 修正路径 + 推理前 `tensor.to(DEVICE)`

### 问题 6：前端用户系统不完善
**现象**：用户无法真实注册，meal 保存硬编码
**修复**：增加 `GET /users/find?username=` API 端点，前端登录自动创建用户

### 问题 7：终端测试评估 Bug
**现象**：测试评估用的是最后一个 epoch 的模型而非最优模型
**修复**：测试前从 `foodlens_best.pth` 加载最优权重

---

## 七、项目总结与学习内容

### 7.1 技术收获

| 领域 | 学习内容 |
|------|---------|
| **计算机视觉** | 迁移学习（ImageNet → Food-101），数据增强，分层抽样 |
| **PyTorch** | ResNet50 微调，训练循环，断点续训，GPU 管理 |
| **FastAPI** | 异步 RESTful API，文件上传，Pydantic 模型校验 |
| **SQLAlchemy** | 异步 ORM，关系映射，查询优化 |
| **Streamlit** | Web 前端开发，状态管理，图表可视化 |
| **Docker** | Docker Compose 多容器编排 |
| **工程实践** | Bug 排查方法论，日志系统，Windows 兼容性处理 |

### 7.2 代码量统计

| 模块 | 代码行数 |
|------|---------|
| 模型训练 | ~600 行 |
| API 后端 | ~350 行 |
| 数据库 | ~200 行 |
| 前端 | ~400 行 |
| 其他（配置/Docker/文档） | ~200 行 |

### 7.3 数据验证

- 三集合完全隔离，无泄漏 ✅
- Test Acc 87% > Val Acc 81%，泛化良好 ✅
- 验证损失持续下降（1.628 → 0.720），无过拟合 ✅
- 手动验证多张图片，识别合理 ✅

### 7.4 可改进方向

| 改进方向 | 预期提升 | 难度 |
|---------|---------|------|
| Test-Time Augmentation（预测时多增强取平均） | +2~3% | 低 |
| Cosine Annealing 替换 StepLR | +1~2% | 低 |
| 在 FC 层前加 Dropout(0.5) | +0.5~1% | 低 |
| 延长训练到 50-100 epoch | +1~2% | 低 |
| CutMix / MixUp 增强 | +1~2% | 中 |
| 标签平滑（Label Smoothing） | +0.5~1% | 低 |
| 替换更大的模型（ResNet101 / EfficientNet） | +2~4% | 中 |
| 集成 PostgreSQL（替换 SQLite） | — | 低 |
| 用户认证 JWT | — | 中 |
| 照片 EXIF 提取 + 拍摄日期自动匹配 | — | 中 |

---

## 八、结论

FoodLens 项目从零搭建了一个完整的图像识别全栈应用：

1. **模型方面**：ResNet50 在 Food-101 上达到 **87.16% 测试准确率**，验证了迁移学习的有效性
2. **工程方面**：完整实现了模型训练 → 数据库 → API → 前端 → 容器化的端到端链路
3. **可靠性方面**：通过分层抽样、数据隔离、设备兼容性修复等手段确保结果可信
4. **实用方面**：用户可以拍照识菜、调克重、记饮食、看统计，形成完整闭环

项目过程中遇到的 9 个 Bug 全部已定位并修复，是一份可演示、可写入简历、可继续扩展的完整作品。

---

*报告生成日期：2026年5月21日*
*硬件环境：NVIDIA GeForce RTX 4070 Laptop GPU (8GB) | 34GB RAM | Windows 11*
