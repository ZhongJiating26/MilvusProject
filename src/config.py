import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
    COLLECTION_NAME = "company_knowledge_base"

    # 嵌入模型配置 (这里以 OpenAI 为例，可换 HuggingFace)
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    EMBEDDING_DIM = 1536  # text-embedding-3-small 的维度

    # 切分配置
    PARENT_CHUNK_SIZE = 2000  # 大块阈值
    CHILD_CHUNK_SIZE = 200  # 小块句子阈值