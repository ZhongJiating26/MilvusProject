# --- START OF FILE ingest.py ---
import os
import sys
import importlib.util
from openai import OpenAI
from docling.document_converter import DocumentConverter  # 【关键】引入 Docling
from src.database import create_collection_if_not_exists, connect_milvus
from src.config import Config

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.elt.splitter import TextProcessor

# 初始化 OpenAI 客户端
client = OpenAI(
    api_key=Config.SILICONFLOW_API_KEY,
    base_url=Config.SILICONFLOW_BASE_URL
)

# 【关键修改】初始化 Docling 转换器
# Docling 会自动加载布局分析模型，专门识别标题、表格和段落结构
doc_converter = DocumentConverter()

processor = TextProcessor()
collection = create_collection_if_not_exists()


def get_embedding(text):
    # 去除换行符以免影响 Embedding 质量
    text = text.replace("\n", " ")
    return client.embeddings.create(input=[text], model=Config.EMBEDDING_MODEL).data[0].embedding


def main():
    raw_dir = "data/raw"

    # Docling 支持的常见格式
    SUPPORTED_EXTENSIONS = ('.txt', '.md', '.pdf', '.docx', '.pptx', '.html')

    print(f"Scanning directory: {raw_dir}")

    # 遍历文件
    for filename in os.listdir(raw_dir):
        file_path = os.path.join(raw_dir, filename)

        if os.path.isdir(file_path) or filename.startswith('.'):
            continue

        if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
            print(f"[Skip] Unsupported file type: {filename}")
            continue

        try:
            print(f"Converting {filename} with Docling (Layout Analysis)...")

            # Step 1: 智能格式转换 (Docling)
            # 这步会调用 AI 模型进行版面分析，速度比普通转换稍慢，但结构极准
            conv_result = doc_converter.convert(file_path)

            # 导出为标准的 Markdown，Docling 会自动把大号字体识别为 # 标题
            markdown_content = conv_result.document.export_to_markdown()

            if not markdown_content or not markdown_content.strip():
                print(f"[Warn] No content extracted from {filename}")
                continue

            # Step 2 & 3: 切分 (交给 splitter.py)
            # 此时 markdown_content 里已经包含了正确的 #, ## 结构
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
                vec = get_embedding(rec['child_text'])

                vectors.append(vec)
                child_texts.append(rec['child_text'])
                parent_texts.append(rec['parent_text'])
                source_paths.append(rec['source_path'])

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
            import traceback
            traceback.print_exc()

    collection.flush()
    print("All Done. Data flushed to Milvus.")


if __name__ == "__main__":
    main()