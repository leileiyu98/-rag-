# RAG Baseline (LangChain 版) 学习指南

## 目录

1. [项目概述](#项目概述)
2. [LangChain 简介](#langchain-简介)
3. [核心组件详解](#核心组件详解)
4. [代码阅读指南](#代码阅读指南)
5. [对比：原生实现 vs LangChain](#对比原生实现-vs-langchain)
6. [进阶学习建议](#进阶学习建议)

---

## 项目概述

本项目是一个使用 **LangChain** 框架实现的 RAG（检索增强生成）基线系统。相比原生实现，LangChain 提供了更高层次的抽象，让开发者可以更专注于业务逻辑而非底层细节。

### 什么是 LangChain？

LangChain 是一个用于开发 LLM 应用的框架，它提供了：

- **标准化接口**：统一的组件接口，方便替换不同实现
- **链式组合**：将多个组件串联成工作流
- **预置组件**：文档加载、文本切分、向量存储等开箱即用
- **社区生态**：丰富的第三方集成

---

## LangChain 简介

### LangChain 的核心概念

```
┌─────────────────────────────────────────────────────────────┐
│                      LangChain 架构                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    │
│   │  Document   │───▶│  Text       │───▶│  Vector     │    │
│   │  Loaders    │    │  Splitters  │    │  Store      │    │
│   └─────────────┘    └─────────────┘    └─────────────┘    │
│          │                   │                   │          │
│          ▼                   ▼                   ▼          │
│   ┌─────────────────────────────────────────────────────┐  │
│   │                    Chains / Agents                   │  │
│   │         (create_retrieval_chain, etc.)               │  │
│   └─────────────────────────────────────────────────────┘  │
│                            │                                │
│                            ▼                                │
│   ┌─────────────────────────────────────────────────────┐  │
│   │                    LLM / Chat Model                  │  │
│   └─────────────────────────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### LangChain 的优势

| 特性 | 说明 |
|------|------|
| **简化开发** | 几行代码完成复杂功能 |
| **组件化** | 易于替换和扩展 |
| **标准化** | 统一的接口规范 |
| **生态丰富** | 大量预置集成 |

---

## 核心组件详解

### 1. 文档加载器（Document Loaders）

**文件**: `loader.py`

```python
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
)

# LangChain 自动处理文件读取
loader = DirectoryLoader(
    "./data",
    glob="**/*.txt",
    loader_cls=TextLoader
)
docs = loader.load()  # 返回 List[Document]
```

**关键概念**:
- `Document` 是 LangChain 的标准文档对象，包含 `page_content` 和 `metadata`
- `DirectoryLoader` 可以递归加载整个目录
- 自动处理编码问题

### 2. 文本切分器（Text Splitters）

**文件**: `chunking.py`

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)
chunks = splitter.split_documents(docs)
```

**关键概念**:
- `RecursiveCharacterTextSplitter` 递归地按分隔符切分
- 优先顺序：`\n\n` > `\n` > ` ` > 字符
- 保持语义完整性

### 3. 嵌入模型（Embeddings）

**文件**: `embedding.py`

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-v4",
    api_key="...",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)
```

**关键概念**:
- LangChain 的 `Embeddings` 接口统一了不同提供商的嵌入模型
- 自动处理批量请求和重试

### 4. 向量存储（Vector Store）

**文件**: `store.py`

```python
from langchain_chroma import Chroma

vector_store = Chroma(
    collection_name="rag_baseline",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 添加文档
vector_store.add_documents(chunks)

# 获取检索器
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

**关键概念**:
- `VectorStore` 接口统一了不同的向量数据库
- `as_retriever()` 方法将向量存储转换为检索器

### 5. RAG 链（RAG Chain）

**文件**: `qa.py`

```python
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# 步骤 1：创建文档组合链
# 将检索到的文档组合成上下文，传递给 LLM
combine_docs_chain = create_stuff_documents_chain(
    llm=llm,
    prompt=prompt
)

# 步骤 2：创建检索链
# 先检索相关文档，然后用 combine_docs_chain 生成答案
qa_chain = create_retrieval_chain(
    retriever=retriever,
    combine_docs_chain=combine_docs_chain
)

# 步骤 3：执行问答
result = qa_chain.invoke({"input": question})
```

**关键概念**:
- `create_stuff_documents_chain`：将所有文档"塞"进提示词
- `create_retrieval_chain`：先检索，再生成
- 链可以嵌套组合

---

## 代码阅读指南

### 推荐阅读顺序

```
1. config.py      → 了解配置管理
2. loader.py      → 了解文档加载
3. chunking.py    → 了解文本切分
4. embedding.py   → 了解嵌入模型
5. store.py       → 了解向量存储
6. qa.py          → 了解 RAG 链
7. main.py        → 了解 CLI 入口
```

### 每个文件的重点

#### `config.py`
- 使用 `pydantic-settings` 管理配置
- 环境变量自动加载

#### `loader.py`
- `DirectoryLoader` 的使用
- 多种文件类型的处理

#### `chunking.py`
- `RecursiveCharacterTextSplitter` 的使用
- 切分参数的含义

#### `embedding.py`
- `OpenAIEmbeddings` 的使用
- DashScope 的兼容配置

#### `store.py`
- `Chroma` 向量存储的使用
- 检索器的获取

#### `qa.py`
- `create_retrieval_chain` 的使用
- 提示词模板的定义

#### `main.py`
- Typer CLI 的定义
- 命令的组织方式

---

## 对比：原生实现 vs LangChain

### 代码量对比

| 功能 | 原生实现 | LangChain 实现 |
|------|----------|----------------|
| 文档加载 | ~100 行 | ~20 行 |
| 文本切分 | ~60 行 | ~10 行 |
| 嵌入生成 | ~50 行 | ~5 行 |
| 向量存储 | ~80 行 | ~15 行 |
| RAG 流程 | ~100 行 | ~30 行 |
| **总计** | **~390 行** | **~80 行** |

### 实现方式对比

#### 文档加载

**原生实现**:
```python
# 需要手动处理每种文件类型
def load_document(file_path: Path) -> Document:
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return load_txt(file_path)
    elif suffix == ".pdf":
        return load_pdf(file_path)
    # ... 更多类型
```

**LangChain**:
```python
# 一行代码搞定
loader = DirectoryLoader("./data", glob="**/*")
docs = loader.load()
```

#### RAG 流程

**原生实现**:
```python
# 需要手动串联每个步骤
query_embedding = embed_query(question)
retrieved = vector_store.query(query_embedding)
context = build_context(retrieved)
answer = llm.generate(prompt.format(context=context, question=question))
```

**LangChain**:
```python
# 链式调用，自动处理
qa_chain = create_retrieval_chain(retriever, combine_docs_chain)
result = qa_chain.invoke({"input": question})
```

### 优缺点对比

| 维度 | 原生实现 | LangChain |
|------|----------|-----------|
| **学习价值** | ⭐⭐⭐⭐⭐ 深入理解原理 | ⭐⭐⭐ 理解抽象层 |
| **开发效率** | ⭐⭐ 需要写很多代码 | ⭐⭐⭐⭐⭐ 几行代码搞定 |
| **可控性** | ⭐⭐⭐⭐⭐ 完全可控 | ⭐⭐⭐ 受框架限制 |
| **维护成本** | ⭐⭐ 需要自己维护 | ⭐⭐⭐⭐ 社区维护 |
| **扩展性** | ⭐⭐⭐ 自己实现扩展 | ⭐⭐⭐⭐⭐ 丰富的生态 |

---

## 进阶学习建议

### 1. 深入理解 LangChain 的链

```python
# 自定义链
from langchain_core.runnables import RunnablePassthrough

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)
```

### 2. 探索更多组件

- **Agent**: 让 LLM 自主决策使用哪些工具
- **Memory**: 对话历史管理
- **Output Parsers**: 结构化输出解析

### 3. 阅读官方文档

- [LangChain 官方文档](https://python.langchain.com/)
- [LangChain  cookbook](https://github.com/langchain-ai/langchain/tree/master/cookbook)

### 4. 对比其他框架

- **LlamaIndex**: 专注于 RAG 的框架
- **Haystack**: 企业级搜索框架

---

## 总结

LangChain 通过提供高层次的抽象，大大简化了 RAG 应用的开发。对于初学者来说：

1. **先学原生实现**：理解底层原理
2. **再用 LangChain**：提高开发效率
3. **对比学习**：理解框架的价值和代价

希望这个指南能帮助你更好地理解和使用 LangChain！
