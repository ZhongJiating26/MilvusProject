#!/usr/bin/env python3
"""
测试硅基流动API连接和基本功能
"""

import os
import sys

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from src.config import Config

def test_api_connection():
    """测试API连接"""
    print("测试硅基流动API连接...")
    
    try:
        client = OpenAI(
            api_key=Config.SILICONFLOW_API_KEY,
            base_url=Config.SILICONFLOW_BASE_URL
        )
        
        # 测试嵌入模型
        print(f"测试嵌入模型: {Config.EMBEDDING_MODEL}")
        embedding_response = client.embeddings.create(
            input="测试文本",
            model=Config.EMBEDDING_MODEL
        )
        embedding = embedding_response.data[0].embedding
        print(f"嵌入向量维度: {len(embedding)} (预期: {Config.EMBEDDING_DIM})")
        
        # 测试LLM模型
        print(f"测试LLM模型: {Config.LLM_MODEL}")
        chat_response = client.chat.completions.create(
            model=Config.LLM_MODEL,
            messages=[
                {"role": "user", "content": "请简单介绍一下你自己"}
            ],
            max_tokens=100
        )
        response_text = chat_response.choices[0].message.content
        print(f"LLM响应: {response_text[:50]}...")
        
        print("API连接测试成功！")
        return True
        
    except Exception as e:
        print(f"API连接测试失败: {str(e)}")
        return False

if __name__ == "__main__":
    # 检查环境变量
    if not Config.SILICONFLOW_API_KEY:
        print("错误: 未设置SILICONFLOW_API_KEY环境变量")
        print("请确保已复制.env.example为.env并填入正确的API密钥")
        sys.exit(1)
    
    # 运行测试
    success = test_api_connection()
    sys.exit(0 if success else 1)