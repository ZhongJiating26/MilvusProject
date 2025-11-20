import os
import sys

# 添加父目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.database import connect_milvus
from pymilvus import Collection


class Retriever:
    def __init__(self, openai_client):
        connect_milvus()
        self.collection = Collection(Config.COLLECTION_NAME)
        self.collection.load()
        self.client = openai_client

    def search(self, query_text, top_k=3):
        # 1. Embedding Query
        query_vec = self.client.embeddings.create(
            input=[query_text],
            model="text-embedding-3-small"
        ).data[0].embedding

        # 2. Vector Search in Milvus
        search_params = {"metric_type": "COSINE", "params": {"ef": 64}}

        results = self.collection.search(
            data=[query_vec],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["parent_text", "source_path", "child_text"]
        )

        # 3. 结果处理 (去重)
        # 因为多个子句子可能属于同一个父段落，需要根据 parent_text 去重
        unique_contexts = {}

        for hits in results:
            for hit in hits:
                parent_text = hit.entity.get("parent_text")
                source_path = hit.entity.get("source_path")
                score = hit.distance

                # 用父文本内容做key进行去重，保留分数最高的
                if parent_text not in unique_contexts:
                    unique_contexts[parent_text] = {
                        "text": parent_text,
                        "source": source_path,
                        "score": score
                    }

        return list(unique_contexts.values())