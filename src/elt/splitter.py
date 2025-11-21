import os
import sys
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from src.config import Config


class TextProcessor:
    def __init__(self):
        self.decision_size = getattr(Config, 'DECISION_SIZE', 5000)

        # ... h1_splitter 和 h2_splitter 保持不变 ...

        # 【修改重点】子切分器优化
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=getattr(Config, 'CHILD_CHUNK_SIZE', 200),
            chunk_overlap=getattr(Config, 'CHILD_CHUNK_OVERLAP', 20),

            # 【新增】分隔符优先级
            # 逻辑：优先在 "## " 标题前切断，其次在 "# " 前切断，再次在换行符切断。
            # 这样可以防止把下一个标题强行吸入当前块。
            separators=[
                "\n## ",  # 遇到二级标题，必须切断
                "\n# ",  # 遇到一级标题，必须切断
                "\n\n",  # 遇到段落，切断
                "\n",  # 遇到换行，切断
                " ",  # 遇到空格
                ""  # 逐字
            ]
        )

    def process_document(self, markdown_text, source_path):
        data_records = []
        if not markdown_text:
            return []

        # ==================================================
        # 逻辑层级 1: 检查全文长度
        # ==================================================

        # 如果全文小于阈值 (例如 300字 < 5000)
        if len(markdown_text) <= self.decision_size:
            print(f"   [Split Strategy] Short Doc ({len(markdown_text)}). Parent = Whole Doc.")
            return self._package_records(markdown_text, markdown_text, source_path)

        # ==================================================
        # 逻辑层级 2: 全文太长，尝试按【一级标题 #】切分
        # ==================================================
        print(f"   [Split Strategy] Large Doc ({len(markdown_text)}). Trying Level 1 Split (#)...")

        # 切分出一级块列表
        h1_docs = self.h1_splitter.split_text(markdown_text)

        for h1_doc in h1_docs:
            h1_content = h1_doc.page_content  # 这是一个一级标题的内容 (包含其下的二级、三级)

            # 检查这个一级块的长度
            # 如果一级块切出来小于阈值 (例如 2000字 < 5000)，就停止切分，直接用它做 Parent
            if len(h1_content) <= self.decision_size:
                # print(f"      -> Level 1 chunk accepted ({len(h1_content)} chars).")
                records = self._package_records(h1_content, h1_content, source_path)
                data_records.extend(records)

            else:
                # ==================================================
                # 逻辑层级 3: 一级块还是很长，按【二级标题 ##】继续切
                # ==================================================
                # print(f"      -> Level 1 chunk too large ({len(h1_content)}). Trying Level 2 Split (##)...")

                h2_docs = self.h2_splitter.split_text(h1_content)

                for h2_doc in h2_docs:
                    h2_content = h2_doc.page_content  # 这是二级标题的内容

                    # 不管二级切出来多大，都接受了 (符合你的要求：只切到二级)
                    # 如果你以后想继续切三级，可以在这里加个 if 继续套娃
                    records = self._package_records(h2_content, h2_content, source_path)
                    data_records.extend(records)

        return data_records

    def _package_records(self, child_source_text, parent_text, source_path):
        """
        辅助函数：将确定的 Parent 文本切分成 Child 并打包
        """
        results = []
        # 过滤极短的无效文本
        if len(parent_text) < 5:
            return results

        # 将 Parent 切分成一句一句 (Child)
        child_docs = self.child_splitter.create_documents([child_source_text])

        for child in child_docs:
            record = {
                "child_text": child.page_content,  # 细粒度的句子
                "parent_text": parent_text,  # 之前逻辑判定好的 Parent (全文/一级块/二级块)
                "source_path": source_path
            }
            results.append(record)
        return results