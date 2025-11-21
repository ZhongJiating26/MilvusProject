import os
import sys
import re
import base64
import time  # 【新增 1】导入时间模块
import fitz  # PyMuPDF
from openai import OpenAI
from docling.document_converter import DocumentConverter

# 设置 HuggingFace 镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from src.database import create_collection_if_not_exists
from src.config import Config
from src.elt.splitter import TextProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 初始化
client = OpenAI(api_key=Config.SILICONFLOW_API_KEY, base_url=Config.SILICONFLOW_BASE_URL)
print("Initializing Docling (first time run may download models)...")
doc_converter = DocumentConverter()
processor = TextProcessor()
collection = create_collection_if_not_exists()


def get_embedding(text):
    text = text.replace("\n", " ")
    return client.embeddings.create(input=[text], model=Config.EMBEDDING_MODEL).data[0].embedding


# =========================================================
# 标题清洗函数 (解决 Word/Docling 加粗但不加 # 的问题)
# =========================================================
def standardize_markdown_headers(text):
    lines = text.split('\n')
    new_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            new_lines.append(line)
            continue

        clean_line = stripped.replace('**', '').strip()

        if re.match(r'^第[0-9一二三四五六七八九十百]+[章篇]', clean_line):
            if not clean_line.startswith('#'):
                new_lines.append(f"# {clean_line}")
            else:
                new_lines.append(line)
        elif re.match(r'^\d+(\.\d+)+', clean_line):
            if not clean_line.startswith('#'):
                new_lines.append(f"## {clean_line}")
            else:
                new_lines.append(line)
        elif re.match(r'^\d+\.\s+[\u4e00-\u9fa5]+', clean_line):
            if not clean_line.startswith('#'):
                new_lines.append(f"## {clean_line}")
            else:
                new_lines.append(line)
        else:
            new_lines.append(line)

    return "\n".join(new_lines)


# =========================================================
# PDF 处理函数
# =========================================================
def encode_image_to_base64(pix):
    img_data = pix.tobytes("png")
    return base64.b64encode(img_data).decode('utf-8')


def convert_pdf_via_api(file_path):
    print(f"   [API] Converting PDF via Vision Model...")
    doc = fitz.open(file_path)
    full_markdown_parts = []

    for page_num, page in enumerate(doc):
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        base64_image = encode_image_to_base64(pix)
        print(f"   -> Processing Page {page_num + 1}/{len(doc)}...")

        try:
            response = client.chat.completions.create(
                model="Qwen/Qwen2-VL-72B-Instruct",
                messages=[
                    {"role": "user", "content": [
                        {"type": "text",
                         "text": "转换图片为Markdown。严格使用 # 表示一级标题(如第一章)，## 表示二级标题(如1.1)。保留表格。"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                    ]}
                ],
                max_tokens=2048
            )
            full_markdown_parts.append(response.choices[0].message.content)
        except Exception as e:
            print(f"   [Error] Page {page_num} error: {e}")
            full_markdown_parts.append(page.get_text())

    return "\n\n".join(full_markdown_parts)


def main():
    # 【新增 2】开始计时
    start_time = time.time()

    raw_dir = "data/raw"
    print(f"Scanning: {raw_dir}")

    for filename in os.listdir(raw_dir):
        file_path = os.path.join(raw_dir, filename)
        if filename.startswith('.') or os.path.isdir(file_path): continue

        ext = os.path.splitext(filename)[1].lower()
        markdown_content = ""

        try:
            if ext == '.pdf':
                markdown_content = convert_pdf_via_api(file_path)
            elif ext in ['.docx', '.pptx', '.doc']:
                print(f"Converting {filename} with Docling...")
                res = doc_converter.convert(file_path)
                markdown_content = res.document.export_to_markdown()
            else:
                continue

            if not markdown_content.strip(): continue

            # 清洗标题
            print(f"   [Format] Standardizing headers for {filename}...")
            markdown_content = standardize_markdown_headers(markdown_content)

            records = processor.process_document(markdown_content, source_path=filename)
            print(f"Inserting {len(records)} chunks for {filename}...")

            data_batch = [[], [], [], []]
            for rec in records:
                vec = get_embedding(rec['child_text'])
                data_batch[0].append(vec)
                data_batch[1].append(rec['child_text'])
                data_batch[2].append(rec['parent_text'])
                data_batch[3].append(rec['source_path'])

            collection.insert(data_batch)
            print(f"[Success] {filename}")

        except Exception as e:
            print(f"[Error] {filename}: {e}")
            import traceback
            traceback.print_exc()

    collection.flush()

    # 【新增 3】结束计时并计算
    end_time = time.time()
    elapsed_time = end_time - start_time

    print("All Done. Data flushed to Milvus.")
    print(f"Total execution time: {elapsed_time:.2f} seconds")  # 保留两位小数


if __name__ == "__main__":
    main()