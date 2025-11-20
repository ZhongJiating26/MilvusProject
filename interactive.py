#!/usr/bin/env python3
"""
交互式问答界面
"""

import os
import sys

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from src.config import Config
from src.search import Retriever

def ask_llm(question):
    """问答功能"""
    # 使用硅基流动的API
    client = OpenAI(
        api_key=Config.SILICONFLOW_API_KEY,
        base_url=Config.SILICONFLOW_BASE_URL
    )
    retriever = Retriever(client)
    
    # 检索
    print("正在搜索知识库...")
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
    print("正在生成回答...")
    response = client.chat.completions.create(
        model=Config.LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    
    answer = response.choices[0].message.content
    return answer, list(sources)

def main():
    """主函数"""
    print("=" * 60)
    print("欢迎使用企业知识库问答系统")
    print("=" * 60)
    print("输入 'exit' 或 'quit' 退出程序")
    print("输入 'help' 查看帮助信息")
    print("=" * 60)
    
    while True:
        try:
            question = input("\n请输入您的问题: ").strip()
            
            if question.lower() in ['exit', 'quit']:
                print("感谢使用，再见！")
                break
                
            if question.lower() == 'help':
                print("\n帮助信息:")
                print("- 您可以询问关于公司、产品、技术等方面的问题")
                print("- 系统会基于知识库内容为您提供回答")
                print("- 输入 'exit' 或 'quit' 可以退出程序")
                continue
                
            if not question:
                print("请输入有效的问题。")
                continue
                
            answer, refs = ask_llm(question)
            
            print("\n" + "=" * 60)
            print("回答:")
            print(answer)
            if refs:
                print(f"\n参考来源: {', '.join(refs)}")
            print("=" * 60)
            
        except KeyboardInterrupt:
            print("\n\n程序被用户中断，再见！")
            break
        except Exception as e:
            print(f"\n发生错误: {str(e)}")
            print("请重试或联系管理员。")

if __name__ == "__main__":
    main()