# Milvus RAG 项目

这是一个基于 Milvus 的检索增强生成(RAG)项目，用于构建企业知识库问答系统。

## 项目结构

```
Milvus/
├── main.py              # 主程序，提供问答交互界面
├── interactive.py       # 交互式问答界面
├── ingest.py            # 数据摄取脚本，用于将文档导入 Milvus 向量数据库
├── reset_collection.py  # 重置Milvus集合工具
├── requirements.txt     # 项目依赖
├── .env.example         # 环境变量示例文件
├── .env                 # 环境变量配置文件（需自行创建）
├── data/                # 数据目录
│   └── raw/             # 原始文档存放目录
│       ├── sample.txt   # 示例文档
│       └── products.txt # 产品信息文档
├── src/                 # 源代码目录
│   ├── config.py        # 配置文件，管理所有系统配置参数
│   ├── database.py      # Milvus 数据库连接和集合创建
│   ├── search.py        # 向量检索功能
│   └── elt/             # 数据处理模块
│       └── splitter.py  # 文本切分处理，实现父子分块策略
└── test_*.py            # 测试文件（可选）
    ├── test_imports.py  # 模块导入测试
    ├── test_query.py    # 基础问答功能测试
    ├── test_products.py # 产品相关问答测试
    └── test_siliconflow.py # API连接测试
```

### 核心文件说明

#### 主要程序
- **main.py**: 提供命令行问答交互界面，支持单次问答
- **interactive.py**: 提供交互式问答界面，支持连续对话
- **ingest.py**: 数据摄取脚本，支持多种文档格式的处理和向量化
- **reset_collection.py**: 数据库重置工具，用于清空和重建Milvus集合

#### 配置与依赖
- **requirements.txt**: 项目依赖列表，包括Milvus、LangChain、硅基流动API等
- **.env.example**: 环境变量配置模板
- **.env**: 实际环境变量配置（需自行创建，包含API密钥等敏感信息）

#### 数据目录
- **data/raw/**: 存放待处理的原始文档，支持PDF、DOCX、PPTX、TXT、MD等格式

#### 源代码模块
- **src/config.py**: 集中管理所有配置参数，包括API密钥、模型配置、数据库连接等
- **src/database.py**: Milvus数据库连接和集合管理，定义数据结构和索引
- **src/search.py**: 向量检索功能，实现相似度搜索和结果去重
- **src/elt/splitter.py**: 文本切分处理，实现父子分块策略，平衡检索精度和上下文完整性

#### 测试文件
- **test_imports.py**: 验证所有依赖模块是否正确导入
- **test_query.py**: 测试基础问答功能
- **test_products.py**: 测试产品相关问答
- **test_siliconflow.py**: 测试API连接和模型调用

## 安装依赖

```bash
pip install -r requirements.txt
```

## 配置环境变量

1. 复制 `.env.example` 为 `.env`
2. 在 `.env` 文件中填入你的硅基流动 API Key 和 Milvus 配置

### 硅基流动 API 配置

本项目已配置为使用硅基流动(SiliconFlow)的API服务，包括：
- 嵌入模型：BAAI/bge-large-zh-v1.5 (1024维)
- 语言模型：Qwen/Qwen2.5-7B-Instruct

如需更换模型，请修改 `.env` 文件中的相应配置。

## 使用方法

### 数据摄取

将需要处理的文档放入 `data/raw` 目录，然后运行：

```bash
python ingest.py
```

### 问答交互

运行主程序：

```bash
python main.py
```

然后输入问题，系统会从知识库中检索相关信息并生成回答。

## 注意事项

1. 确保 Milvus 服务已启动并可访问
2. 确保硅基流动 API Key 有效且有足够额度
3. markitdown 包当前版本(0.0.1a1)存在导入问题，项目中已提供临时解决方案
4. 如果更换嵌入模型，请确保更新 `EMBEDDING_DIM` 值以匹配新模型的向量维度