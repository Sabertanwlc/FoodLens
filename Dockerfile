FROM python:3.11-slim

WORKDIR /app

# 安装系统依赖（torchvision 需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目文件
COPY . .

# 端口
EXPOSE 8000

# 默认启动 API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
