# --- START OF FILE splitter.py (Clean Version) ---
import os
import sys
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from src.config import Config


class TextProcessor:
    def __init__(self):
        self.decision_size = getattr(Config, 'DECISION_SIZE', 5000)

        # 1. 标题切分器
        self.headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False
        )

        # 2. 兜底切分器 (Parent)
        self.parent_force_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=100
        )

        # 3. 子块切分器 (Child)
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHILD_CHUNK_SIZE, chunk_overlap=20
        )

    def process_document(self, markdown_text, source_path):
        data_records = []
        if not markdown_text:
            return []

        # 打印前100个字看看 Docling 的转换效果
        # print(f"--- Markdown Preview ---\n{markdown_text[:200]}\n----------------------")

        # ==========================
        # 情况 A：短文档 (<= Limit)
        # ==========================
        if len(markdown_text) <= self.decision_size:
            print(f"   [Info] Small doc ({len(markdown_text)}). Whole doc as Parent.")
            # 生成 Child
            child_docs = self.child_splitter.create_documents([markdown_text])
            for child in child_docs:
                data_records.append({
                    "child_text": child.page_content,
                    "parent_text": markdown_text,  # Parent = 全文
                    "source_path": source_path
                })
            return data_records

        # ==========================
        # 情况 B：长文档 (> Limit)
        # ==========================
        print(f"   [Info] Large doc ({len(markdown_text)}). Splitting by headers.")

        # 1. 按标题切分 Parent
        initial_parents = self.markdown_splitter.split_text(markdown_text)

        # 2. 遍历 Parent，如果依然过长，进行强制二次切分
        for doc in initial_parents:
            parent_content = doc.page_content

            # 准备最终的 Parent 片段列表
            final_parent_chunks = []

            # 如果这一章还是太长（超过1000字），强制切碎
            if len(parent_content) > 1000:
                final_parent_chunks = self.parent_force_splitter.split_text(parent_content)
            else:
                final_parent_chunks = [parent_content]

            # 3. 处理每个 Parent 片段，生成 Child
            for p_chunk in final_parent_chunks:
                if len(p_chunk) < 10: continue

                child_docs = self.child_splitter.create_documents([p_chunk])
                for child in child_docs:
                    data_records.append({
                        "child_text": child.page_content,
                        "parent_text": p_chunk,  # 这里的 Parent 已经是切好的合适大小
                        "source_path": source_path
                    })

        return data_records