import os
import sys
import importlib.util

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 由于 markitdown 包结构问题，暂时使用替代方案
# TODO: 等待 markitdown 包修复后再使用
try:
    from markitdown import MarkItDown
except ImportError:
    # 临时使用一个简单的转换函数替代
    class MarkItDown:
        def convert(self, file_path):
            # 简单的文本读取，实际应用中需要根据文件类型进行转换
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            class Result:
                def __init__(self, text):
                    self.text_content = text
            
            return Result(content)

from openai import OpenAI
from src.database import create_collection_if_not_exists, connect_milvus

# 直接导入 splitter 模块
spec = importlib.util.spec_from_file_location("splitter", os.path.join(os.path.dirname(__file__), "src/elt/splitter.py"))
splitter_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(splitter_module)
TextProcessor = splitter_module.TextProcessor

from src.config import Config

# 初始化 - 使用硅基流动的API
client = OpenAI(
    api_key=Config.SILICONFLOW_API_KEY,
    base_url=Config.SILICONFLOW_BASE_URL
)
md_converter = MarkItDown()
processor = TextProcessor()
collection = create_collection_if_not_exists()


def get_embedding(text):
    text = text.replace("\n", " ")
    return client.embeddings.create(input=[text], model=Config.EMBEDDING_MODEL).data[0].embedding


def main():
    raw_dir = "data/raw"

    # 遍历文件
    for filename in os.listdir(raw_dir):
        file_path = os.path.join(raw_dir, filename)

        # Step 1: 格式转换
        print(f"Converting {filename}...")
        result = md_converter.convert(file_path)
        markdown_content = result.text_content

        # Step 2 & 3: 切分
        records = processor.process_document(markdown_content, source_path=filename)

        # Step 4: 生成向量并入库
        print(f"Inserting {len(records)} chunks into Milvus...")

        vectors = []
        child_texts = []
        parent_texts = []
        source_paths = []

        for rec in records:
            # 对"子块"做 Embedding
            vec = get_embedding(rec['child_text'])

            vectors.append(vec)
            child_texts.append(rec['child_text'])
            parent_texts.append(rec['parent_text'])
            source_paths.append(rec['source_path'])

        # 批量插入
        entities = [
            vectors,
            child_texts,
            parent_texts,
            source_paths
        ]

        collection.insert(entities)
        collection.flush()
        print("Done.")


if __name__ == "__main__":
    main()