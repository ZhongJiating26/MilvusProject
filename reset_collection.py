#!/usr/bin/env python3
"""
重置Milvus集合，删除现有集合并创建新集合
"""

import os
import sys

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from pymilvus import connections, utility, Collection

def reset_collection():
    """重置集合"""
    print(f"连接到Milvus: {Config.MILVUS_HOST}:{Config.MILVUS_PORT}")
    connections.connect("default", host=Config.MILVUS_HOST, port=Config.MILVUS_PORT)
    
    # 检查集合是否存在
    if utility.has_collection(Config.COLLECTION_NAME):
        print(f"集合 {Config.COLLECTION_NAME} 已存在，正在删除...")
        utility.drop_collection(Config.COLLECTION_NAME)
        print(f"集合 {Config.COLLECTION_NAME} 已删除")
    
    # 创建新集合
    print(f"正在创建新集合 {Config.COLLECTION_NAME}，向量维度: {Config.EMBEDDING_DIM}")
    from src.database import create_collection_if_not_exists
    collection = create_collection_if_not_exists()
    print("新集合创建成功")
    
    return collection

if __name__ == "__main__":
    reset_collection()