#!/usr/bin/env python3
"""
测试产品相关问答功能
"""

import os
import sys

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from src.config import Config
from src.search import Retriever

def test_query(question):
    """测试问答功能"""
    print(f"问题: {question}")
    
    # 使用硅基流动的API
    client = OpenAI(
        api_key=Config.SILICONFLOW_API_KEY,
        base_url=Config.SILICONFLOW_BASE_URL
    )
    retriever = Retriever(client)
    
    # 检索
    print("Searching Milvus...")
    contexts = retriever.search(question, top_k=5)
    
    if not contexts:
        return "抱歉，知识库中没有相关信息。", []
    
    # 构建Prompt
    context_str = ""
    sources = set()
    
    for i, ctx in enumerate(contexts):
        context_str += f"\n--- 参考片段 {i + 1} (来源: {ctx['source']}) ---\n"
        context_str += ctx['text']
        sources.add(ctx['source'])
    
    system_prompt = "你是一个企业助手。请基于以下提供的上下文回答用户问题。如果上下文不包含答案，请说明不知道。"
    user_prompt = f"上下文内容：\n{context_str}\n\n用户问题：{question}"
    
    # LLM回答
    print("Calling LLM...")
    response = client.chat.completions.create(
        model=Config.LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    
    answer = response.choices[0].message.content
    return answer, list(sources)

if __name__ == "__main__":
    # 测试问题列表
    test_questions = [
        "智能客服系统有哪些主要功能？",
        "数据分析平台的技术特点是什么？",
        "云服务的可用性是多少？",
        "智能客服系统的响应时间是多少？"
    ]
    
    for question in test_questions:
        print("\n" + "="*50)
        answer, refs = test_query(question)
        print("\n=== LLM 回答 ===")
        print(answer)
        print(f"\n[参考来源]: {', '.join(refs)}")
        print("="*50 + "\n")