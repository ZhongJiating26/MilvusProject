# Milvus RAG 项目

这是一个基于 Milvus 的检索增强生成(RAG)项目，用于构建企业知识库问答系统。

## 项目结构

- `main.py`: 主程序，提供问答交互界面
- `ingest.py`: 数据摄取脚本，用于将文档导入 Milvus 向量数据库
- `src/`: 源代码目录
  - `config.py`: 配置文件
  - `database.py`: Milvus 数据库连接和集合创建
  - `search.py`: 向量检索功能
  - `elt/splitter.py`: 文本切分处理
- `requirements.txt`: 项目依赖
- `.env.example`: 环境变量示例文件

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