import os
import sys
import importlib.util
from markitdown import MarkItDown
from openai import OpenAI
from src.database import create_collection_if_not_exists, connect_milvus
from src.config import Config

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


from src.elt.splitter import TextProcessor

# 初始化
client = OpenAI(
    api_key=Config.SILICONFLOW_API_KEY,
    base_url=Config.SILICONFLOW_BASE_URL
)

#初始化转换器
md_converter = MarkItDown()
processor = TextProcessor()
collection = create_collection_if_not_exists()


def get_embedding(text):
    # 简单的预处理，去除换行符以免影响 Embedding 质量
    text = text.replace("\n", " ")
    # 注意：确保你的 Config.EMBEDDING_MODEL 是硅基流动支持的模型，例如 'BAAI/bge-m3' 或 'bge-large-zh-v1.5'
    return client.embeddings.create(input=[text], model=Config.EMBEDDING_MODEL).data[0].embedding


def main():
    raw_dir = "data/raw"

    # 支持的文件后缀白名单
    SUPPORTED_EXTENSIONS = ('.txt', '.md', '.pdf', '.docx', '.pptx', '.xlsx')

    print(f"Scanning directory: {raw_dir}")

    # 遍历文件
    for filename in os.listdir(raw_dir):
        file_path = os.path.join(raw_dir, filename)

        # 1. 跳过目录
        if os.path.isdir(file_path):
            continue

        # 2. 跳过隐藏文件 (如 Mac 的 .DS_Store)
        if filename.startswith('.'):
            continue

        # 3. 检查后缀是否支持
        if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
            print(f"[Skip] Unsupported file type: {filename}")
            continue

        try:
            # Step 1: 格式转换
            # MarkItDown 会根据文件扩展名自动识别并转换
            print(f"Converting {filename}...")
            result = md_converter.convert(file_path)#本方法仅本地模式处理，若要使用ai的ocr处理pdf，前往github.com/microsoft/markitdown
            markdown_content = result.text_content

            # 如果转换结果为空，跳过
            if not markdown_content or not markdown_content.strip():
                print(f"[Warn] No content extracted from {filename}")
                continue

            # Step 2 & 3: 切分
            records = processor.process_document(markdown_content, source_path=filename)

            if not records:
                print(f"[Warn] No chunks generated from {filename}")
                continue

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
            print(f"[Success] Processed {filename}")

        except Exception as e:
            print(f"[Error] Failed to process {filename}: {e}")
            # 可以在这里记录日志，不中断循环继续处理下一个文件

    # 循环结束后统一 flush
    collection.flush()
    print("All Done. Data flushed to Milvus.")


if __name__ == "__main__":
    main()