import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
    COLLECTION_NAME = "company_knowledge_base"

    # 硅基流动 API 配置
    SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")
    SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
    
    # 嵌入模型配置
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")
    EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))  # bge-large-zh-v1.5 的维度
    
    # LLM 模型配置
    LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    # 切分配置UNK_SIZE = 2000  # 大块阈值
    CHILD_CHUNK_SIZE = 200  # 小块句子阈值

    DECISION_SIZE = 5000 # 是否切分决策大小

    # 视觉模型配置
    VISION_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"