import os
import sys

# 添加父目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter


class TextProcessor:
    def __init__(self):
        # 1. 父切分器：按 Markdown 标题切分
        self.headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False
        )

        # 2. 子切分器：按句子/字符切分
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=20
        )

    def process_document(self, markdown_text, source_path):
        """
        返回格式: List of dicts
        [{
            "child_text": "子句内容...",
            "parent_text": "包含该子句的完整Markdown段落...",
            "source_path": "source.pdf"
        }, ...]
        """
        data_records = []

        # --- Step 2: 大块切分 (Parent) ---
        # 如果文本很短，markdown_splitter 会直接返回整体
        parent_docs = self.markdown_splitter.split_text(markdown_text)

        for parent_doc in parent_docs:
            parent_content = parent_doc.page_content

            # 简单的长度判断 (逻辑可根据需求优化)
            if len(parent_content) < 50:
                continue  # 太短忽略

            # --- Step 3: 小块切分 (Child) ---
            child_docs = self.child_splitter.create_documents([parent_content])

            for child in child_docs:
                record = {
                    "child_text": child.page_content,
                    "parent_text": parent_content,  # 冗余存储父文本
                    "source_path": source_path
                }
                data_records.append(record)

        return data_records