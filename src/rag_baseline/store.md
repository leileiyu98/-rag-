# store.py - 向量存储模块详解

## 模块概述

`store.py` 是 RAG Baseline 项目的向量存储模块，负责将文本块（chunks）转换为向量嵌入并持久化存储，同时提供高效的向量检索功能。该模块使用 **ChromaDB** 作为底层向量数据库，通过 LangChain 的 `Chroma` 封装类进行操作。

### 核心功能

1. **向量存储**：将文档的嵌入向量存储到本地数据库
2. **持久化**：数据保存在磁盘，程序重启后不会丢失
3. **相似性检索**：根据查询向量找到最相似的文档
4. **集合管理**：支持清空/重置数据集合

---

## 完整代码

```python
"""向量存储模块 - 使用 LangChain 的 Chroma 向量存储"""

from pathlib import Path
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_baseline.config import settings


def get_vector_store(embeddings: Embeddings) -> Chroma:
    """
    获取 LangChain Chroma 向量存储实例
    
    Args:
        embeddings: LangChain 嵌入模型实例
        
    Returns:
        Chroma: LangChain Chroma 向量存储实例
    """
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=settings.chroma_persist_dir,
    )


def add_documents(vector_store: Chroma, documents: List[Document]) -> None:
    """
    添加文档到向量存储
    
    Args:
        vector_store: Chroma 向量存储实例
        documents: 要添加的 Document 对象列表
    """
    vector_store.add_documents(documents)


def get_retriever(vector_store: Chroma, top_k: Optional[int] = None):
    """
    获取检索器
    
    Args:
        vector_store: Chroma 向量存储实例
        top_k: 检索数量（默认使用配置值）
        
    Returns:
        检索器对象
    """
    search_kwargs = {"k": top_k or settings.top_k}
    return vector_store.as_retriever(search_kwargs=search_kwargs)


def reset_collection() -> None:
    """
    重置集合（删除并重新创建）
    
    用于清空所有数据重新开始
    """
    import shutil
    
    persist_dir = Path(settings.chroma_persist_dir)
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
        print(f"已删除向量数据库目录: {persist_dir}")
```

---

## 逐行解析

### 1. 模块级文档字符串

```python
"""向量存储模块 - 使用 LangChain 的 Chroma 向量存储"""
```

说明该模块的核心功能：**使用 LangChain 封装的 Chroma 向量数据库进行文档存储和检索**。

---

### 2. 导入语句

```python
from pathlib import Path
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_baseline.config import settings
```

#### 导入详解

| 导入 | 来源 | 用途 |
|------|------|------|
| `Path` | `pathlib` | 现代化的路径处理，用于删除数据库目录 |
| `List`, `Optional` | `typing` | 类型注解 |
| `Chroma` | `langchain_chroma` | LangChain 对 ChromaDB 的封装类 |
| `Document` | `langchain_core.documents` | LangChain 标准文档对象 |
| `Embeddings` | `langchain_core.embeddings` | 嵌入模型接口类型 |
| `settings` | `rag_baseline.config` | 项目配置 |

#### 为什么选择 ChromaDB？

| 向量数据库 | 特点 | 适用场景 |
|------------|------|----------|
| **ChromaDB** | 轻量级、本地优先、易用 | **本项目选择**，适合学习和中小型项目 |
| Pinecone | 云端托管、高性能 | 生产环境、大规模数据 |
| Weaviate | 支持 GraphQL、模块化 | 复杂查询需求 |
| Milvus | 分布式、高性能 | 企业级大规模应用 |
| FAISS | Facebook 开源、纯本地 | 需要极致性能优化 |

ChromaDB 的优势在于：**零配置启动、自动持久化、API 简洁**，非常适合学习和原型开发。

---

### 3. get_vector_store 函数

```python
def get_vector_store(embeddings: Embeddings) -> Chroma:
    """
    获取 LangChain Chroma 向量存储实例
    
    Args:
        embeddings: LangChain 嵌入模型实例
        
    Returns:
        Chroma: LangChain Chroma 向量存储实例
    """
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=settings.chroma_persist_dir,
    )
```

#### 函数解析

| 元素 | 说明 |
|------|------|
| 参数 `embeddings` | 从 `embedding.py` 获取的嵌入模型实例，用于将文本转换为向量 |
| 返回类型 `Chroma` | LangChain 的 Chroma 封装类实例 |

#### Chroma 类参数详解

| 参数 | 值 | 说明 |
|------|-----|------|
| `collection_name` | `settings.chroma_collection` (默认 "rag_baseline") | 集合名称，类似关系数据库的表名 |
| `embedding_function` | `embeddings` | 嵌入模型实例，用于文本向量化 |
| `persist_directory` | `settings.chroma_persist_dir` (默认 "./chroma_db") | 数据持久化目录路径 |

#### 配置值来源

```python
# config.py
class Settings(BaseSettings):
    chroma_persist_dir: str = "./chroma_db"    # 向量数据库持久化目录
    chroma_collection: str = "rag_baseline"    # 集合（表）名称
```

#### 工作原理

```
┌─────────────────────────────────────────────────────────────────┐
│                    get_vector_store 调用流程                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. 检查 persist_directory 是否存在                             │
│     ├── 不存在：创建新数据库                                     │
│     └── 存在：加载已有数据库                                     │
│                                                                 │
│  2. 在数据库中查找 collection_name 指定的集合                    │
│     ├── 不存在：创建新集合                                       │
│     └── 存在：使用已有集合                                       │
│                                                                 │
│  3. 返回 Chroma 实例，绑定 embedding_function                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**重要特性**：
- **自动持久化**：数据自动保存到磁盘，程序重启后可恢复
- **延迟加载**：首次调用时才实际连接数据库
- **幂等性**：多次调用返回等效的存储实例

---

### 4. add_documents 函数

```python
def add_documents(vector_store: Chroma, documents: List[Document]) -> None:
    """
    添加文档到向量存储
    
    Args:
        vector_store: Chroma 向量存储实例
        documents: 要添加的 Document 对象列表
    """
    vector_store.add_documents(documents)
```

#### 函数解析

| 元素 | 说明 |
|------|------|
| `vector_store` | 从 `get_vector_store()` 获取的 Chroma 实例 |
| `documents` | 从 `chunking.py` 切分后的 Document 列表 |

#### add_documents 内部流程

```
┌─────────────────────────────────────────────────────────────────┐
│                    add_documents 内部流程                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  documents = [                                                  │
│      Document(page_content="文本块1...", metadata={...}),       │
│      Document(page_content="文本块2...", metadata={...}),       │
│      ...                                                        │
│  ]                                                              │
│                                                                 │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────┐                        │
│  │  1. 提取 page_content（文本内容）    │                        │
│  └─────────────────────────────────────┘                        │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────┐                        │
│  │  2. embedding_function 向量化       │                        │
│  │     "文本块1" → [0.12, -0.34, ...]  │                        │
│  │     "文本块2" → [-0.56, 0.78, ...]  │                        │
│  └─────────────────────────────────────┘                        │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────┐                        │
│  │  3. 存储到 ChromaDB                 │                        │
│  │     - 向量数据                      │                        │
│  │     - 原始文本（page_content）       │                        │
│  │     - 元数据（metadata）             │                        │
│  └─────────────────────────────────────┘                        │
│       │                                                         │
│       ▼                                                         │
│  自动持久化到磁盘 ./chroma_db/                                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

#### 存储的数据结构

ChromaDB 中每条记录包含：

| 字段 | 类型 | 内容 |
|------|------|------|
| `id` | string | 唯一标识符（自动生成） |
| `embedding` | float[] | 向量嵌入（如 1536 维） |
| `document` | string | 原始文本内容（page_content） |
| `metadata` | dict | 元数据（source 等） |

---

### 5. get_retriever 函数

```python
def get_retriever(vector_store: Chroma, top_k: Optional[int] = None):
    """
    获取检索器
    
    Args:
        vector_store: Chroma 向量存储实例
        top_k: 检索数量（默认使用配置值）
        
    Returns:
        检索器对象
    """
    search_kwargs = {"k": top_k or settings.top_k}
    return vector_store.as_retriever(search_kwargs=search_kwargs)
```

#### 函数解析

| 元素 | 说明 |
|------|------|
| `vector_store` | Chroma 向量存储实例 |
| `top_k` | 可选参数，指定返回最相似的文档数量 |
| `search_kwargs` | 检索参数字典，`k` 表示返回数量 |
| 返回值 | LangChain Retriever 对象 |

#### 默认配置

```python
# config.py
top_k: int = 4  # 检索时返回的最相似文档数量
```

#### 检索器的工作原理

```
┌─────────────────────────────────────────────────────────────────┐
│                      检索器工作流程                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  用户提问: "什么是机器学习？"                                    │
│                                                                 │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────┐                        │
│  │  1. embedding_function 向量化查询    │                        │
│  │     "什么是机器学习？" → [0.23, -0.15, ...]                  │
│  └─────────────────────────────────────┘                        │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────┐                        │
│  │  2. ChromaDB 相似性搜索              │                        │
│  │     - 计算查询向量与所有存储向量的距离                            │
│  │     - 使用余弦相似度或欧氏距离                                    │
│  │     - 排序返回最相似的 top_k 个                                  │
│  └─────────────────────────────────────┘                        │
│       │                                                         │
│       ▼                                                         │
│  返回: [Document1, Document2, Document3, Document4]              │
│  （按相似度从高到低排序）                                         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

#### 相似性计算

ChromaDB 默认使用 **余弦相似度（Cosine Similarity）**：

```
similarity(A, B) = (A · B) / (||A|| × ||B||)

其中：
- A · B 是向量点积
- ||A|| 是向量 A 的模长
- 结果范围 [-1, 1]，值越大越相似
```

---

### 6. reset_collection 函数

```python
def reset_collection() -> None:
    """
    重置集合（删除并重新创建）
    
    用于清空所有数据重新开始
    """
    import shutil
    
    persist_dir = Path(settings.chroma_persist_dir)
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
        print(f"已删除向量数据库目录: {persist_dir}")
```

#### 函数解析

| 元素 | 说明 |
|------|------|
| `import shutil` | 在函数内部导入，避免模块级依赖 |
| `shutil.rmtree()` | 递归删除整个目录树 |
| 作用 | 彻底删除向量数据库，下次启动时会自动重建 |

#### 使用场景

```python
# main.py 中的使用
@app.command()
def ingest(data_dir: Path, recreate: bool = False):
    if recreate:
        reset_collection()  # 清空旧数据
        console.print("[yellow]集合重置完成[/yellow]")
    
    # ... 重新导入数据
```

命令行使用：
```bash
# 重新创建集合（删除已有数据）
python -m rag_baseline.main ingest --recreate
# 或
python -m rag_baseline.main ingest -r
```

#### 注意事项

| 注意点 | 说明 |
|--------|------|
| 数据不可恢复 | 删除后无法恢复，请确保有原始文档备份 |
| 需要重启程序 | 删除后需要重新运行程序以创建新的数据库连接 |
| 权限问题 | 确保程序有删除目录的权限 |

---

## 在 RAG 流程中的位置

```
┌─────────────────────────────────────────────────────────────────────┐
│                          RAG 完整流程                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐          │
│   │  loader.py  │────▶│ chunking.py │────▶│embedding.py │          │
│   │   加载文档   │     │  切分文本   │     │  生成向量   │          │
│   └─────────────┘     └─────────────┘     └──────┬──────┘          │
│                                                  │                  │
│                                                  ▼                  │
│   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐          │
│   │    QA       │◀────│  store.py   │◀────│  add_docs   │          │
│   │   问答      │     │  向量数据库  │     │  存储向量   │          │
│   │             │     │             │     │             │          │
│   │  retriever  │────▶│  similarity │     │  persist    │          │
│   │   .invoke   │     │   search    │     │  持久化     │          │
│   └─────────────┘     └─────────────┘     └─────────────┘          │
│                                                                     │
│   store.py 的核心作用：                                             │
│   1. 存储：将文本块的向量嵌入持久化保存                               │
│   2. 检索：根据查询向量找到最相似的文档                               │
│   3. 管理：支持清空/重置数据集合                                      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 使用示例

### 完整的数据入库流程

```python
from rag_baseline.loader import load_documents
from rag_baseline.chunking import split_documents
from rag_baseline.embedding import get_embeddings
from rag_baseline.store import get_vector_store, add_documents
from pathlib import Path

# 步骤1：加载文档
documents = load_documents(Path("./data"))
print(f"加载了 {len(documents)} 个文档")

# 步骤2：切分文档
chunks = split_documents(documents)
print(f"切分成 {len(chunks)} 个文本块")

# 步骤3：获取嵌入模型
embeddings = get_embeddings()

# 步骤4：获取向量存储
vector_store = get_vector_store(embeddings)

# 步骤5：添加到向量存储
add_documents(vector_store, chunks)
print("文档已存储到向量数据库")

# 查看集合中的文档数量
count = vector_store._collection.count()
print(f"集合中共有 {count} 个文档块")
```

### 检索示例

```python
from rag_baseline.store import get_vector_store, get_retriever
from rag_baseline.embedding import get_embeddings

# 获取向量存储和检索器
embeddings = get_embeddings()
vector_store = get_vector_store(embeddings)
retriever = get_retriever(vector_store, top_k=3)

# 执行检索
question = "什么是人工智能？"
results = retriever.invoke(question)

print(f"问题: {question}")
print(f"找到 {len(results)} 个相关文档:\n")

for i, doc in enumerate(results, 1):
    print(f"--- 结果 {i} ---")
    print(f"来源: {doc.metadata['source']}")
    print(f"内容: {doc.page_content[:200]}...")
    print()
```

### 重置集合

```python
from rag_baseline.store import reset_collection

# 清空所有数据
reset_collection()
# 输出: 已删除向量数据库目录: ./chroma_db
```

---

## 数据库文件结构

运行程序后，`./chroma_db` 目录结构如下：

```
chroma_db/
├── chroma.sqlite3          # 主数据库文件（SQLite 格式）
└── <collection_uuid>/      # 集合数据目录
    ├── data_level0.bin     # 向量数据（二进制）
    ├── header.bin          # 索引头信息
    └── length.bin          # 数据长度信息
```

### 数据查看

可以使用 SQLite 客户端查看元数据：

```bash
# 使用 sqlite3 命令行
sqlite3 chroma_db/chroma.sqlite3

# 查看集合
SELECT * FROM collections;

# 查看文档数量
SELECT COUNT(*) FROM embedding_metadata;
```

---

## 常见问题

### Q1: 数据存储在哪里？会丢失吗？

**A**: 
- 数据存储在 `./chroma_db` 目录（可配置）
- 数据是持久化的，程序重启不会丢失
- 如需备份，直接复制整个 `chroma_db` 目录即可

### Q2: 可以存储多少文档？

**A**: 
- ChromaDB 使用 SQLite 作为元数据存储，理论上支持数百万条记录
- 向量数据存储在二进制文件中，受限于磁盘空间
- 对于超大规模数据（千万级以上），建议使用 Pinecone、Milvus 等云端服务

### Q3: 如何查看已存储的文档？

**A**:
```python
# 获取所有文档
all_docs = vector_store.get()
print(f"共有 {len(all_docs['ids'])} 个文档")

# 查看前5个
for i in range(min(5, len(all_docs['ids']))):
    print(f"ID: {all_docs['ids'][i]}")
    print(f"内容: {all_docs['documents'][i][:100]}...")
    print(f"元数据: {all_docs['metadatas'][i]}")
    print()
```

### Q4: 可以更新或删除单个文档吗？

**A**: 可以，Chroma 支持 CRUD 操作：

```python
# 删除指定 ID 的文档
vector_store.delete(ids=["doc_id_1", "doc_id_2"])

# 更新文档（先删除再添加）
vector_store.delete(ids=["doc_id_1"])
vector_store.add_documents([new_doc], ids=["doc_id_1"])
```

### Q5: 支持多用户/并发访问吗？

**A**: 
- ChromaDB 支持并发读取
- 写入操作会锁定数据库，不建议高并发写入
- 生产环境多用户场景建议使用 Chroma 的 Server 模式或云端服务

---

## 扩展建议

### 1. 添加批量添加功能

```python
def add_documents_batch(vector_store: Chroma, documents: List[Document], batch_size: int = 100) -> None:
    """分批添加文档，避免一次性加载过多数据"""
    from tqdm import tqdm
    
    for i in tqdm(range(0, len(documents), batch_size), desc="添加文档"):
        batch = documents[i:i + batch_size]
        vector_store.add_documents(batch)
```

### 2. 添加相似度阈值过滤

```python
def get_retriever_with_threshold(vector_store: Chroma, top_k: int = 4, threshold: float = 0.7):
    """
    获取带相似度阈值的检索器
    只返回相似度超过阈值的文档
    """
    search_kwargs = {
        "k": top_k,
        "score_threshold": threshold,
    }
    return vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs=search_kwargs
    )
```

### 3. 添加 MMR（最大边际相关性）检索

```python
def get_mmr_retriever(vector_store: Chroma, top_k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5):
    """
    获取 MMR 检索器
    - 既考虑与查询的相似度，又考虑结果之间的多样性
    - fetch_k: 初始候选数量
    - lambda_mult: 多样性权重（0-1，越大越注重多样性）
    """
    search_kwargs = {
        "k": top_k,
        "fetch_k": fetch_k,
        "lambda_mult": lambda_mult,
    }
    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs
    )
```

### 4. 添加数据库备份功能

```python
import shutil
from datetime import datetime

def backup_collection(backup_dir: str = "./backups") -> str:
    """备份向量数据库"""
    persist_dir = Path(settings.chroma_persist_dir)
    if not persist_dir.exists():
        raise FileNotFoundError(f"数据库目录不存在: {persist_dir}")
    
    # 创建备份目录
    backup_path = Path(backup_dir) / f"chroma_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 复制数据库
    shutil.copytree(persist_dir, backup_path)
    print(f"数据库已备份到: {backup_path}")
    
    return str(backup_path)
```

---

## 相关文件

| 文件 | 说明 |
|------|------|
| [embedding.py](embedding.py) | 提供 Embeddings 实例给 get_vector_store() |
| [chunking.py](chunking.py) | 提供切分后的 Document 给 add_documents() |
| [qa.py](qa.py) | 调用 get_retriever() 进行文档检索 |
| [main.py](main.py) | CLI 入口，调用 store.py 的所有函数 |
| [config.py](config.py) | 配置 chroma_collection 和 chroma_persist_dir |

---

## 总结

`store.py` 是一个简洁但功能完整的向量存储模块：

1. **存储功能**：`get_vector_store()` + `add_documents()` 实现文档向量持久化
2. **检索功能**：`get_retriever()` 提供相似性搜索能力
3. **管理功能**：`reset_collection()` 支持数据清空
4. **配置驱动**：所有参数从 `config.py` 读取，支持环境变量覆盖

它是 RAG 流程的"记忆中枢"，负责保存文档的向量表示，并在问答时快速检索相关内容。
