#!/usr/bin/env python3
"""
测试项目模块导入
"""

import os
import sys

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    print("Testing imports...")
    
    try:
        print("1. Testing config import...")
        from src.config import Config
        print("   ✓ Config imported successfully")
    except Exception as e:
        print(f"   ✗ Config import failed: {e}")
    
    try:
        print("2. Testing database import...")
        from src.database import create_collection_if_not_exists
        print("   ✓ Database imported successfully")
    except Exception as e:
        print(f"   ✗ Database import failed: {e}")
    
    try:
        print("3. Testing splitter import...")
        import importlib.util
        spec = importlib.util.spec_from_file_location("splitter", os.path.join(os.path.dirname(__file__), "src/elt/splitter.py"))
        splitter_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(splitter_module)
        TextProcessor = splitter_module.TextProcessor
        print("   ✓ Splitter imported successfully")
    except Exception as e:
        print(f"   ✗ Splitter import failed: {e}")
    
    try:
        print("4. Testing OpenAI import...")
        from openai import OpenAI
        print("   ✓ OpenAI imported successfully")
    except Exception as e:
        print(f"   ✗ OpenAI import failed: {e}")
    
    try:
        print("5. Testing pymilvus import...")
        from pymilvus import Collection
        print("   ✓ pymilvus imported successfully")
    except Exception as e:
        print(f"   ✗ pymilvus import failed: {e}")
    
    try:
        print("6. Testing langchain import...")
        from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
        print("   ✓ langchain imported successfully")
    except Exception as e:
        print(f"   ✗ langchain import failed: {e}")
    
    try:
        print("7. Testing markitdown import...")
        import markitdown
        print("   ✓ markitdown imported successfully")
    except Exception as e:
        print(f"   ✗ markitdown import failed: {e}")

if __name__ == "__main__":
    test_imports()