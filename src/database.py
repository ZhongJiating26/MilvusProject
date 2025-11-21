import os
import sys

# 添加父目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pymilvus import (
    connections, utility, FieldSchema, CollectionSchema, DataType, Collection
)
from src.config import Config


def connect_milvus():
    connections.connect("default", host=Config.MILVUS_HOST, port=Config.MILVUS_PORT)


def create_collection_if_not_exists():
    connect_milvus()

    if utility.has_collection(Config.COLLECTION_NAME):
        return Collection(Config.COLLECTION_NAME)

    # 定义字段
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        # 向量字段 (基于子块生成)
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=Config.EMBEDDING_DIM),
        # 子块文本 (用于验证匹配内容)
        FieldSchema(name="child_text", dtype=DataType.VARCHAR, max_length=65535),
        # 父块文本 (核心：用于喂给 LLM 的上下文) - Milvus 支持 max_length 65535 bytes
        FieldSchema(name="parent_text", dtype=DataType.VARCHAR, max_length=65535),
        # 源文件路径/链接
        FieldSchema(name="source_path", dtype=DataType.VARCHAR, max_length=65535)
    ]

    schema = CollectionSchema(fields, description="RAG Parent-Child Collection")
    collection = Collection(name=Config.COLLECTION_NAME, schema=schema)

    # 创建索引
    index_params = {
        "metric_type": "COSINE",
        "index_type": "HNSW",
        "params": {"M": 8, "efConstruction": 64}
    }
    collection.create_index(field_name="embedding", index_params=index_params)
    print(f"Collection {Config.COLLECTION_NAME} created.")
    return collection