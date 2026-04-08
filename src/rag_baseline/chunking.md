# chunking.py - 文本切分模块详解

## 模块概述

`chunking.py` 是 RAG Baseline 项目的文本切分模块，负责将加载的文档切分成适当大小的文本块（chunks）。这是 RAG（检索增强生成）流程中的关键步骤，因为：

1. **嵌入模型有输入限制**：大多数嵌入模型有最大输入长度限制（如 512、1024、2048 tokens）
2. **检索精度**：较小的文本块能更精确地匹配用户查询
3. **上下文窗口限制**：LLM 的上下文窗口有限，需要精简的上下文

该模块使用 LangChain 的 `RecursiveCharacterTextSplitter`，它会智能地按语义边界（段落、句子）切分，尽量保持文本的完整性。

---

## 完整代码

```python
"""文本切分模块 - 使用 LangChain 的文本切分器"""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_baseline.config import settings


def split_documents(documents: List[Document]) -> List[Document]:
    """
    将文档切分为多个文本块
    
    使用 LangChain 的 RecursiveCharacterTextSplitter 进行智能切分
    优先按段落、句子切分，保持语义完整性
    
    Args:
        documents: LangChain Document 对象列表
        
    Returns:
        切分后的 Document 对象列表
    """
    # 创建文本切分器
    # RecursiveCharacterTextSplitter 会递归地按不同分隔符切分
    # 优先顺序：段落(\n\n) > 换行(\n) > 空格( ) > 字符
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,      # 每个块的最大字符数
        chunk_overlap=settings.chunk_overlap,  # 重叠字符数
        length_function=len,                   # 计算长度的函数
        is_separator_regex=False,              # 分隔符不是正则表达式
    )
    
    # 执行切分
    chunks = text_splitter.split_documents(documents)
    
    return chunks
```

---

## 逐行解析

### 1. 模块级文档字符串

```python
"""文本切分模块 - 使用 LangChain 的文本切分器"""
```

说明该模块的核心功能：**使用 LangChain 框架提供的文本切分器来实现文档的智能切分**。

---

### 2. 导入语句

```python
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_baseline.config import settings
```

#### 导入详解

| 导入 | 来源 | 用途 |
|------|------|------|
| `List` | `typing` | 类型注解，标注列表类型 |
| `Document` | `langchain_core.documents` | LangChain 标准文档对象，输入和输出都是 Document 列表 |
| `RecursiveCharacterTextSplitter` | `langchain_text_splitters` | 递归字符文本切分器，核心切分工具 |
| `settings` | `rag_baseline.config` | 项目配置，包含 `chunk_size` 和 `chunk_overlap` 参数 |

**为什么是 `RecursiveCharacterTextSplitter`？**

LangChain 提供了多种文本切分器：

| 切分器 | 特点 | 适用场景 |
|--------|------|----------|
| `CharacterTextSplitter` | 简单按字符数切分 | 快速切分，不关注语义 |
| `RecursiveCharacterTextSplitter` | 递归按语义边界切分 | **推荐**，保持语义完整性 |
| `TokenTextSplitter` | 按 Token 数量切分 | 需要精确控制 Token 数 |
| `MarkdownHeaderTextSplitter` | 按 Markdown 标题切分 | Markdown 文档 |

本项目选择 `RecursiveCharacterTextSplitter` 是因为它在切分大小和语义完整性之间取得了最佳平衡。

---

### 3. 函数定义

```python
def split_documents(documents: List[Document]) -> List[Document]:
```

#### 函数签名解析

| 元素 | 说明 |
|------|------|
| `documents: List[Document]` | 输入参数，从 `loader.py` 加载的 Document 对象列表 |
| `-> List[Document]` | 返回类型，切分后的 Document 对象列表（数量更多，每个更小） |

#### 文档字符串

```python
"""
将文档切分为多个文本块

使用 LangChain 的 RecursiveCharacterTextSplitter 进行智能切分
优先按段落、句子切分，保持语义完整性

Args:
    documents: LangChain Document 对象列表
    
Returns:
    切分后的 Document 对象列表
"""
```

强调了核心特点：**智能切分**和**保持语义完整性**。

---

### 4. 创建文本切分器

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,      # 每个块的最大字符数
    chunk_overlap=settings.chunk_overlap,  # 重叠字符数
    length_function=len,                   # 计算长度的函数
    is_separator_regex=False,              # 分隔符不是正则表达式
)
```

#### 参数详解

| 参数 | 值 | 说明 |
|------|-----|------|
| `chunk_size` | `settings.chunk_size` (默认 800) | 每个文本块的最大字符数 |
| `chunk_overlap` | `settings.chunk_overlap` (默认 120) | 相邻块之间的重叠字符数 |
| `length_function` | `len` | 计算文本长度的函数，这里使用 Python 内置的 `len()`（按字符计数） |
| `is_separator_regex` | `False` | 分隔符是否为正则表达式，False 表示使用普通字符串 |

#### 配置值来源

这些值来自 `config.py`：

```python
# config.py
class Settings(BaseSettings):
    chunk_size: int = 800      # 每个文本块的最大字符数
    chunk_overlap: int = 120   # 相邻文本块之间的重叠字符数
```

可以通过 `.env` 文件或环境变量覆盖：

```bash
# .env
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
```

---

### 5. RecursiveCharacterTextSplitter 的工作原理

这是理解该模块的关键。`RecursiveCharacterTextSplitter` 采用**递归切分策略**：

#### 默认分隔符优先级（从高到低）

```python
["\n\n", "\n", " ", ""]  # 段落 > 换行 > 空格 > 字符
```

#### 切分算法流程

```
┌─────────────────────────────────────────────────────────────┐
│                 RecursiveCharacterTextSplitter               │
│                        递归切分算法                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. 尝试用第一个分隔符 "\n\n"（段落）切分                    │
│     ├── 如果每个块都 <= chunk_size：完成切分                 │
│     └── 如果有块 > chunk_size：进入步骤 2                    │
│                                                             │
│  2. 对超长的块，用第二个分隔符 "\n"（换行）切分              │
│     ├── 如果每个子块都 <= chunk_size：完成                   │
│     └── 如果还有超长的：进入步骤 3                           │
│                                                             │
│  3. 用第三个分隔符 " "（空格）切分                           │
│     ├── 如果每个子块都 <= chunk_size：完成                   │
│     └── 如果还有超长的：进入步骤 4                           │
│                                                             │
│  4. 最后用 ""（单个字符）强制切分                            │
│     └── 一定能满足 chunk_size 要求                           │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

#### 图示示例

假设有一篇长文章，设置了 `chunk_size=800`：

```
原始文档：
┌──────────────────────────────────────────────────────────────┐
│ 段落1                                                        │
│                                                              │
│ 段落2（很长，超过800字符）                                    │
│ ...                                                          │
│                                                              │
│ 段落3                                                        │
└──────────────────────────────────────────────────────────────┘

第一次切分（按段落）：
┌──────────────┐  ┌──────────────────────────────┐  ┌──────────┐
│   段落1      │  │        段落2（太长）          │  │  段落3   │
│  (300字符)   │  │        (1200字符)             │  │ (400字符)│
└──────────────┘  └──────────────────────────────┘  └──────────┘
                         │
                         ▼
第二次切分（段落2按换行）：
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│   段落2-第1部分   │  │   段落2-第2部分   │  │   段落2-第3部分   │
│    (500字符)     │  │    (400字符)     │  │    (300字符)     │
└──────────────────┘  └──────────────────┘  └──────────────────┘

最终结果：
┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
│  Chunk1  │ │  Chunk2  │ │  Chunk3  │ │  Chunk4  │ │  Chunk5  │
│  段落1   │ │段落2-第1 │ │段落2-第2 │ │段落2-第3 │ │  段落3   │
│ (300字)  │ │ (500字)  │ │ (400字)  │ │ (300字)  │ │ (400字)  │
└──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘
```

---

### 6. 重叠（Overlap）机制

```python
chunk_overlap=120  # 相邻块之间重叠120个字符
```

#### 为什么要重叠？

**问题**：如果在段落边界切分，可能会切断重要的上下文信息。

**示例**：
```
原文：
"...人工智能的发展经历了多个阶段。第一个阶段是符号主义AI，
它使用逻辑规则来表示知识。第二个阶段是连接主义..."

如果正好在"符号主义AI，"后面切分：
Chunk1: "...人工智能的发展经历了多个阶段。第一个阶段是符号主义AI，"
Chunk2: "它使用逻辑规则来表示知识。第二个阶段是连接主义..."

问题：Chunk2 开头的"它"指代不明，丢失了上下文。
```

**解决方案**：添加重叠区域

```
Chunk1: "...人工智能的发展经历了多个阶段。第一个阶段是符号主义AI，它使用逻辑..."
         └────────────────────────────────────┘└────────────────────────┘
                    主要内容                      重叠区域(120字符)

Chunk2: "...符号主义AI，它使用逻辑规则来表示知识。第二个阶段是连接主义..."
         └────────────────────────┘└────────────────────────────────────┘
              重叠区域(120字符)              主要内容
```

这样，Chunk2 包含了足够的上下文，能正确理解"它"指的是"符号主义AI"。

#### 重叠大小的选择

| 重叠大小 | 效果 | 适用场景 |
|----------|------|----------|
| 0 | 无重叠，切分边界可能丢失上下文 | 简单场景，节省存储 |
| 50-100 | 较小重叠，平衡存储和上下文 | 一般文档 |
| 100-200 | 较大重叠，更好的上下文保持 | **本项目默认(120)** |
| >200 | 很大重叠，存储开销大 | 需要强上下文关联的文档 |

---

### 7. 执行切分

```python
chunks = text_splitter.split_documents(documents)
```

#### split_documents 方法

这是 `RecursiveCharacterTextSplitter` 的核心方法：

1. **输入**：`List[Document]` - 原始文档列表
2. **处理**：对每个文档应用递归切分算法
3. **输出**：`List[Document]` - 切分后的文本块列表

#### Document 对象的变化

切分前后的 Document 对象对比：

```python
# 切分前（原始文档）
Document(
    page_content="完整的文档内容，可能有几千字甚至更多...",
    metadata={
        "source": "/path/to/article.txt"
    }
)

# 切分后（多个小块）
[
    Document(
        page_content="文档的前800字符内容...",
        metadata={
            "source": "/path/to/article.txt"
        }
    ),
    Document(
        page_content="接下来的800字符，包含前120字符的重叠...",
        metadata={
            "source": "/path/to/article.txt"
        }
    ),
    # ... 更多块
]
```

**注意**：metadata 会被保留到每个 chunk 中，这样后续可以追溯来源。

---

### 8. 返回结果

```python
return chunks
```

返回切分后的 Document 列表，供下一步（`embedding.py`）生成向量嵌入。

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
│   └─────────────┘     └──────┬──────┘     └─────────────┘          │
│                              │                                      │
│                              ▼                                      │
│   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐          │
│   │    QA       │◀────│  store.py   │◀────│  向量存储   │          │
│   │   问答      │     │ 向量数据库  │     │             │          │
│   └─────────────┘     └─────────────┘     └─────────────┘          │
│                                                                     │
│   chunking.py 的核心作用：                                          │
│   1. 将大文档切分成适合嵌入模型处理的小块                              │
│   2. 保持语义边界，避免切断句子或段落                                  │
│   3. 添加重叠，保持块之间的上下文关联                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 使用示例

### 在 main.py 中的调用

```python
from rag_baseline.loader import load_documents
from rag_baseline.chunking import split_documents
from pathlib import Path

# 步骤1：加载文档
documents = load_documents(Path("./data"))
print(f"原始文档数: {len(documents)}")
# 输出: 原始文档数: 5

# 步骤2：切分文档
chunks = split_documents(documents)
print(f"切分后的文本块数: {len(chunks)}")
# 输出: 切分后的文本块数: 23

# 查看第一个块
first_chunk = chunks[0]
print(f"块大小: {len(first_chunk.page_content)} 字符")
print(f"来源: {first_chunk.metadata['source']}")
print(f"内容预览: {first_chunk.page_content[:100]}...")
```

### 手动测试切分效果

```python
from langchain_core.documents import Document
from rag_baseline.chunking import split_documents

# 创建一个测试文档
test_doc = Document(
    page_content="""
人工智能是计算机科学的一个分支。

它致力于创造能够模拟人类智能的系统。这些系统可以学习、推理、感知和理解语言。

机器学习是人工智能的一个重要子领域。它使用统计技术让计算机从数据中学习模式。

深度学习是机器学习的一种方法。它使用多层神经网络来处理复杂的数据。
    """.strip(),
    metadata={"source": "test.txt"}
)

# 切分
chunks = split_documents([test_doc])

print(f"切分成 {len(chunks)} 个块:\n")
for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i+1} ({len(chunk.page_content)} 字符) ---")
    print(chunk.page_content[:200])
    print()
```

---

## 参数调优指南

### chunk_size 的选择

| chunk_size | 特点 | 适用场景 |
|------------|------|----------|
| 200-400 | 非常小的块，检索精度高 | 问答系统，需要精确匹配 |
| 500-800 | **推荐范围**，平衡精度和上下文 | **本项目默认(800)** |
| 1000-1500 | 较大的块，更多上下文 | 文档摘要，需要理解长段落 |
| >1500 | 很大的块，接近嵌入模型限制 | 特殊场景，需要完整章节 |

### chunk_overlap 的选择

| chunk_overlap | 特点 | 适用场景 |
|---------------|------|----------|
| 0 | 无重叠，存储效率高 | 独立段落，上下文不连续 |
| 50-100 | 较小重叠 | 一般文档 |
| 100-200 | **推荐范围**，良好上下文保持 | **本项目默认(120)** |
| >200 | 很大重叠，存储开销大 | 高度连续的叙述性文本 |

### 经验公式

```
overlap = chunk_size × 0.1 ~ 0.15

例如：
- chunk_size = 800 → overlap = 80 ~ 120
- chunk_size = 1000 → overlap = 100 ~ 150
```

---

## 常见问题

### Q1: 切分后块的大小不均匀怎么办？

**A**: 这是正常的。`RecursiveCharacterTextSplitter` 优先保持语义边界，所以：
- 如果段落很短，块可能小于 `chunk_size`
- 如果段落很长且没有合适的切分点，块可能略大于 `chunk_size`

如果需要严格的大小控制，可以使用 `CharacterTextSplitter`，但会牺牲语义完整性。

### Q2: 中文和英文的切分有区别吗？

**A**: `RecursiveCharacterTextSplitter` 对中英文都适用，因为：
- 分隔符（段落、换行、空格）在两种语言中都存在
- 但中文没有空格分词，所以第三步（按空格切分）对中文效果有限
- 如需更精确的中文切分，可以考虑使用 `jieba` 等中文分词工具自定义分隔符

### Q3: 如何处理代码、Markdown 等特殊格式？

**A**: LangChain 提供了专门的切分器：

```python
# Markdown 切分器 - 按标题层级切分
from langchain_text_splitters import MarkdownHeaderTextSplitter

markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "Header 1"), ("##", "Header 2")]
)

# 代码切分器 - 按语法结构切分
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import Language

code_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=800,
    chunk_overlap=120
)
```

### Q4: 切分后的块数太多/太少怎么办？

**A**: 
- **太多**：增大 `chunk_size`，减少块数，每个块包含更多上下文
- **太少**：减小 `chunk_size`，增加块数，提高检索精度

---

## 扩展建议

### 1. 添加切分统计信息

```python
def split_documents(documents: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # 添加统计信息
    total_chars = sum(len(doc.page_content) for doc in documents)
    chunk_sizes = [len(chunk.page_content) for chunk in chunks]
    
    print(f"切分统计:")
    print(f"  原始文档: {len(documents)} 个, 总字符: {total_chars}")
    print(f"  生成块数: {len(chunks)} 个")
    print(f"  平均块大小: {sum(chunk_sizes) / len(chunk_sizes):.0f} 字符")
    print(f"  最小块: {min(chunk_sizes)} 字符, 最大块: {max(chunk_sizes)} 字符")
    
    return chunks
```

### 2. 添加元数据增强

```python
def split_documents(documents: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # 为每个块添加序号信息
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_total"] = len(chunks)
    
    return chunks
```

### 3. 按文档类型使用不同切分策略

```python
def split_documents(documents: List[Document]) -> List[Document]:
    all_chunks = []
    
    for doc in documents:
        source = doc.metadata.get("source", "")
        
        # 根据文件类型选择切分器
        if source.endswith(".md"):
            # Markdown 使用标题切分
            splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=[("#", "H1"), ("##", "H2")]
            )
        elif source.endswith(".py"):
            # Python 代码使用语法感知的切分
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=Language.PYTHON,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap
            )
        else:
            # 默认切分器
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                length_function=len,
                is_separator_regex=False,
            )
        
        chunks = splitter.split_documents([doc])
        all_chunks.extend(chunks)
    
    return all_chunks
```

---

## 相关文件

| 文件 | 说明 |
|------|------|
| [loader.py](loader.py) | 上游模块，提供 Document 输入 |
| [embedding.py](embedding.py) | 下游模块，将 chunks 转换为向量 |
| [config.py](config.py) | 配置 chunk_size 和 chunk_overlap |
| [main.py](main.py) | CLI 入口，调用 `split_documents()` |

---

## 总结

`chunking.py` 是一个简洁但关键的模块：

1. **核心功能**：使用 `RecursiveCharacterTextSplitter` 智能切分文档
2. **智能切分**：按段落→换行→空格→字符的优先级递归切分
3. **上下文保持**：通过 `chunk_overlap` 保持块之间的语义关联
4. **配置驱动**：参数从 `config.py` 读取，支持环境变量覆盖

它是 RAG 流程的"桥梁"，将大文档转化为适合嵌入和检索的小块，同时尽量保持语义完整性。
