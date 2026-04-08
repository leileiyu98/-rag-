# RAG Baseline (LangChain 版)

一个使用 **LangChain** 框架实现的简单 RAG（检索增强生成）基线项目，用于学习和理解 RAG 技术。

## 项目特点

- 使用 **LangChain** 框架简化 RAG 开发
- 支持多种文档格式（txt、md、pdf）
- 使用阿里百炼 DashScope API（兼容 OpenAI 接口）
- 本地向量存储（ChromaDB）
- 友好的命令行交互界面

## 技术栈

| 组件 | 技术 |
|------|------|
| 框架 | LangChain |
| 文档加载 | `langchain_community.document_loaders` |
| 文本切分 | `langchain_text_splitters` |
| 嵌入模型 | `langchain_openai.OpenAIEmbeddings` |
| 向量存储 | `langchain_chroma.Chroma` |
| LLM | `langchain_openai.ChatOpenAI` |
| RAG 链 | `create_retrieval_chain` |

## 快速开始

### 1. 安装依赖

```bash
# 创建虚拟环境
uv venv

# 激活虚拟环境
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# 安装依赖
uv pip install -e .
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，并填入你的 DashScope API 密钥：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```env
DASHSCOPE_API_KEY='你的API密钥'
```

### 3. 准备文档

将文档放入 `data/` 目录，支持格式：
- `.txt` - 纯文本文件
- `.md` - Markdown 文件
- `.pdf` - PDF 文件

### 4. 文档入库

```bash
rag-baseline ingest
```

### 5. 开始问答

```bash
rag-baseline ask "你的问题"
```

## CLI 命令

| 命令 | 说明 | 示例 |
|------|------|------|
| `ingest` | 文档入库 | `rag-baseline ingest -d ./data` |
| `ask` | 问答 | `rag-baseline ask "什么是RAG？"` |
| `status` | 查看状态 | `rag-baseline status` |

## 项目结构

```
rag_baseline/
├── src/rag_baseline/          # 源代码
│   ├── __init__.py
│   ├── config.py              # 配置管理
│   ├── loader.py              # 文档加载（LangChain）
│   ├── chunking.py            # 文本切分（LangChain）
│   ├── embedding.py           # 嵌入模型（LangChain）
│   ├── store.py               # 向量存储（LangChain）
│   ├── qa.py                  # RAG 链（LangChain）
│   └── main.py                # CLI 入口
├── data/                       # 文档目录
├── chroma_db/                  # 向量数据库
├── .env                        # 环境变量
└── pyproject.toml              # 项目配置
```

## LangChain 核心组件说明

### 1. 文档加载器
```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader

loader = DirectoryLoader(
    "./data",
    glob="**/*.txt",
    loader_cls=TextLoader
)
docs = loader.load()
```

### 2. 文本切分器
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)
chunks = splitter.split_documents(docs)
```

### 3. 嵌入模型
```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-v4",
    api_key="...",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)
```

### 4. 向量存储
```python
from langchain_chroma import Chroma

vector_store = Chroma(
    collection_name="rag_baseline",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)
```

### 5. RAG 链
```python
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# 创建文档组合链
combine_docs_chain = create_stuff_documents_chain(llm, prompt)

# 创建检索链
qa_chain = create_retrieval_chain(retriever, combine_docs_chain)

# 执行问答
result = qa_chain.invoke({"input": question})
```

## 配置说明

在 `.env` 文件中可以配置以下参数：

```env
# API 配置
DASHSCOPE_API_KEY=你的API密钥
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 模型配置
LLM_MODEL=qwen-plus
EMBEDDING_MODEL=text-embedding-v4

# 向量数据库
CHROMA_PERSIST_DIR=./chroma_db
CHROMA_COLLECTION=rag_baseline

# 文本切分
CHUNK_SIZE=800
CHUNK_OVERLAP=120

# 检索
TOP_K=4
```

## 学习建议

1. 先阅读 `LEARNING_GUIDE.md` 了解 RAG 原理
2. 对比原生实现和 LangChain 实现的差异
3. 理解 LangChain 的抽象层如何简化开发
4. 尝试修改链的配置，观察效果变化

## 许可证

MIT License
