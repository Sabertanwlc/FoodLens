#!/usr/bin/env python3
"""
稳健的 Food-101 数据集下载器
支持：断点续传、自动重试、进度显示
"""

import os
import sys
import time
import urllib.request
import urllib.error

# 多个备用源
MIRRORS = [
    # ETH Zurich 官方（最稳定）
    "https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz",
    # Kaggle 镜像（通过 kagglehub）
    "kaggle://kmader/food41",
]

DEST_DIR = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(DEST_DIR, "food-101.tar.gz")
TOTAL_SIZE = 5_000_000_000  # ~5 GB

# 临时文件（下载中）
TEMP = DEST + ".part"


def download_url(url: str, dest: str, resume: bool = True) -> bool:
    """
    下载文件，支持断点续传
    返回 True 表示成功
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }

    start_byte = 0
    mode = "wb"
    if resume and os.path.exists(dest):
        start_byte = os.path.getsize(dest)
        if start_byte > 0:
            headers["Range"] = f"bytes={start_byte}-"
            mode = "ab"
            print(f"  续传: 已有 {start_byte/1e6:.0f} MB")

    req = urllib.request.Request(url, headers=headers)

    for attempt in range(5):
        try:
            resp = urllib.request.urlopen(req, timeout=120)
            total = int(resp.headers.get("Content-Length", 0))

            # 如果服务器不支持断点续传，从头重新下载
            if start_byte > 0 and total == resp.length:
                # 服务器返回了完整内容，说明不支持 Range
                print("  服务器不支持续传，重新下载")
                start_byte = 0
                mode = "wb"
                open(dest, "wb").close()
                headers.pop("Range", None)
                req = urllib.request.Request(url, headers=headers)
                resp = urllib.request.urlopen(req, timeout=120)
                total = int(resp.headers.get("Content-Length", 0))

            total += start_byte
            downloaded = start_byte

            with open(dest, mode) as f:
                last_update = time.time()
                while True:
                    chunk = resp.read(1024 * 1024)  # 1 MB chunks
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)

                    now = time.time()
                    if now - last_update >= 2:  # 每 2s 更新进度
                        pct = downloaded / total * 100 if total > 0 else 0
                        speed = (downloaded - start_byte) / (now - time.time() + 1e-6)
                        print(f"\r  {pct:.1f}%  ({downloaded/1e6:.0f}/{total/1e6:.0f} MB)  "
                              f"{speed/1e6:.1f} MB/s", end="", flush=True)
                        last_update = now

            print()
            return True

        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            print(f"\n  ️  连接中断: {e}")
            if attempt < 4:
                wait = 10 * (attempt + 1)
                print(f"  等待 {wait}s 后重试 ({attempt+2}/5) …")
                time.sleep(wait)
            else:
                print("   下载失败（已达最大重试次数）")
                return False

    return False


def download_via_kagglehub():
    """通过 kagglehub 下载"""
    try:
        import kagglehub
        print("  [kagglehub] 正在下载 …")
        path = kagglehub.dataset_download("kmader/food41")
        # 找到下载的 tar.gz 文件
        for root, dirs, files in os.walk(path):
            for f in files:
                if f.endswith(".tar.gz") or "archive" in f:
                    src = os.path.join(root, f)
                    print(f"  找到文件: {src}")
                    # 复制到目标位置
                    import shutil
                    shutil.copy2(src, DEST)
                    print(f"  已复制到: {DEST}")
                    return True
        return False
    except Exception as e:
        print(f"  kagglehub 失败: {e}")
        return False


def main():
    print("=" * 50)
    print("Food-101 数据集下载")
    print("=" * 50)

    # 检查是否已存在
    if os.path.exists(DEST):
        sz = os.path.getsize(DEST)
        if sz > 4_500_000_000:  # 超过 4.5 GB 视为完整
            print(f" 数据集已存在: {DEST} ({sz/1e9:.1f} GB)")
            return
        else:
            print(f"️  文件不完整 ({sz/1e6:.0f} MB)，尝试续传或重新下载")
            if os.path.exists(TEMP):
                os.remove(TEMP)

    # 方式 1：直接下载（ethz 镜像）
    print("\n 方式 1: ETH Zurich 官方源")
    print(f"  目标: {DEST}")
    success = download_url(MIRRORS[0], DEST, resume=True)

    if not success:
        # 方式 2：kagglehub
        print("\n 方式 2: kagglehub 备用源")
        success = download_via_kagglehub()

    if success:
        sz = os.path.getsize(DEST)
        print(f"\n 下载完成! ({sz/1e9:.2f} GB)")
        print(f"   位置: {DEST}")
    else:
        print("\n 所有下载方式均失败")
        print("请手动下载: https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz")
        print("  并放置到: " + DEST)
        sys.exit(1)


if __name__ == "__main__":
    main()
