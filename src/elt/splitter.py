import os
import sys

# 添加父目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from src.config import Config  # 导入配置文件


class TextProcessor:
    def __init__(self):
        # 0. 读取全局决策字数
        self.decision_size = getattr(Config, 'DECISION_SIZE', 1000)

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

        # 2. 子切分器：按句子/字符切分 (用于长文档内部的大段落)
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=20
        )

    def process_document(self, markdown_text, source_path):
        data_records = []

        if not markdown_text:
            return []

        # ==================================================
        # 情况 A：文档较短 (例如 < 5000 字)
        # 需求：不按标题分（整个文档是 Parent），但要切成小块（Child）
        # ==================================================
        if len(markdown_text) <= self.decision_size:
            print(f"   [Info] Doc length ({len(markdown_text)}) <= Limit. Parent is whole doc, splitting children.")

            # 1. Parent 是整个文档
            parent_content = markdown_text

            # 2. Child 进行句子/字符切分
            child_docs = self.child_splitter.create_documents([parent_content])

            for child in child_docs:
                record = {
                    "child_text": child.page_content,  # 切分后的一句一句
                    "parent_text": parent_content,  # 完整的原文
                    "source_path": source_path
                }
                data_records.append(record)

            return data_records

        # ==================================================
        # 情况 B：文档较长 (例如 > 5000 字)
        # 需求：先按标题切分 (Parent)，再切成小块 (Child)
        # ==================================================
        print(f"   [Info] Doc length ({len(markdown_text)}) > Limit. Splitting headers for Parents.")

        # 1. 先按 Markdown 标题切分 (得到多个 Parents)
        parent_docs = self.markdown_splitter.split_text(markdown_text)

        for parent_doc in parent_docs:
            parent_content = parent_doc.page_content

            if len(parent_content) < 10:
                continue

            # 2. Child 进行句子/字符切分
            # 注意：即使 Parent 切出来只有 300 字，按照你的逻辑，也应该尝试切一下 Child
            # (如果 child_splitter 的 chunk_size 是 200，那么 300 字会被切成 2 块)
            child_docs = self.child_splitter.create_documents([parent_content])

            for child in child_docs:
                record = {
                    "child_text": child.page_content,  # 切分后的一句一句
                    "parent_text": parent_content,  # 当前标题下的完整段落
                    "source_path": source_path
                }
                data_records.append(record)

        return data_records