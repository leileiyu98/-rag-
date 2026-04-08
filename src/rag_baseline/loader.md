# loader.py - 文档加载模块详解

## 模块概述

`loader.py` 是 RAG Baseline 项目的文档加载模块，负责从文件系统中读取各种格式的文档（如 `.txt`、`.md`、`.pdf`），并将其转换为 LangChain 的 `Document` 对象，供后续的文本切分和向量存储使用。

该模块是整个 RAG 流程的第一步：**文档摄取（Ingestion）**。

---

## 完整代码

```python
"""文档加载模块 - 使用 LangChain 的文档加载器"""

from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    DirectoryLoader,
)
from langchain_core.documents import Document


def load_documents(data_dir: Path) -> List[Document]:
    """
    递归加载目录中的所有支持格式的文档
    
    使用 LangChain 的 DirectoryLoader 自动识别文件类型并加载
    
    Args:
        data_dir: 包含文档的目录路径
        
    Returns:
        LangChain Document 对象列表
    """
    documents = []
    
    # 加载文本文件 (.txt, .md)
    text_loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        recursive=True,
        show_progress=False,
        silent_errors=True,
    )
    
    # 加载 Markdown 文件
    md_loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        recursive=True,
        show_progress=False,
        silent_errors=True,
    )
    
    # 加载 PDF 文件
    pdf_loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        recursive=True,
        show_progress=False,
        silent_errors=True,
    )
    
    # 分别加载各类型文件
    for loader in [text_loader, md_loader, pdf_loader]:
        try:
            docs = loader.load()
            documents.extend(docs)
        except Exception as e:
            print(f"警告: 加载文档时出错: {e}")
    
    return documents
```

---

## 逐行解析

### 1. 模块级文档字符串

```python
"""文档加载模块 - 使用 LangChain 的文档加载器"""
```

这是模块的文档字符串（docstring），说明了该模块的用途：**使用 LangChain 框架提供的文档加载器来实现文档加载功能**。

---

### 2. 导入语句

```python
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    DirectoryLoader,
)
from langchain_core.documents import Document
```

#### 标准库导入

| 导入 | 用途 |
|------|------|
| `pathlib.Path` | 现代化的路径处理类，比 `os.path` 更面向对象，支持跨平台 |
| `typing.List` | 类型注解，用于标注函数返回列表类型 |

#### LangChain 导入

| 导入 | 来源 | 用途 |
|------|------|------|
| `TextLoader` | `langchain_community.document_loaders` | 加载纯文本文件（.txt, .md, .py 等） |
| `PyPDFLoader` | `langchain_community.document_loaders` | 加载 PDF 文件，自动提取文本内容 |
| `DirectoryLoader` | `langchain_community.document_loaders` | 批量加载整个目录中的文件 |
| `Document` | `langchain_core.documents` | LangChain 的标准文档对象，包含 `page_content` 和 `metadata` |

**设计说明**：
- `langchain_community` 包含社区贡献的各种文档加载器
- `langchain_core` 包含 LangChain 的核心数据结构和接口
- 这种分层设计使得核心功能与社区扩展分离

---

### 3. 函数定义

```python
def load_documents(data_dir: Path) -> List[Document]:
```

#### 函数签名解析

| 元素 | 说明 |
|------|------|
| `data_dir: Path` | 输入参数，类型为 `pathlib.Path`，表示要扫描的目录路径 |
| `-> List[Document]` | 返回类型注解，表示函数返回一个 `Document` 对象的列表 |

#### 文档字符串

```python
"""
递归加载目录中的所有支持格式的文档

使用 LangChain 的 DirectoryLoader 自动识别文件类型并加载

Args:
    data_dir: 包含文档的目录路径
    
Returns:
    LangChain Document 对象列表
"""
```

遵循 Google 风格的文档字符串格式，清晰说明了：
- 函数功能：递归加载多种格式的文档
- 参数说明：`data_dir` 是输入的目录路径
- 返回值：Document 对象列表

---

### 4. 初始化文档列表

```python
documents = []
```

创建一个空列表，用于存储从各个加载器获取的 Document 对象。

---

### 5. 文本文件加载器

```python
text_loader = DirectoryLoader(
    str(data_dir),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
    recursive=True,
    show_progress=False,
    silent_errors=True,
)
```

#### DirectoryLoader 参数详解

| 参数 | 值 | 说明 |
|------|-----|------|
| `str(data_dir)` | 目录路径字符串 | DirectoryLoader 需要字符串路径，所以将 `Path` 对象转换 |
| `glob="**/*.txt"` | 匹配模式 | `**` 表示递归所有子目录，`*` 匹配任意文件名，`.txt` 匹配扩展名 |
| `loader_cls=TextLoader` | 加载器类 | 使用 TextLoader 来加载匹配到的每个文件 |
| `loader_kwargs` | `{"encoding": "utf-8"}` | 传递给 TextLoader 的参数，指定 UTF-8 编码 |
| `recursive=True` | 布尔值 | 递归扫描子目录 |
| `show_progress=False` | 布尔值 | 不显示进度条（在 CLI 工具中已由 Rich 控制输出） |
| `silent_errors=True` | 布尔值 | 遇到错误时不抛出异常，静默跳过问题文件 |

**为什么单独处理 .txt 和 .md？**

虽然两者都用 `TextLoader` 加载，但分别配置可以：
1. 更灵活地控制不同格式的处理方式
2. 便于后续扩展（如为 Markdown 添加特殊解析）
3. 代码更清晰，每种格式独立配置

---

### 6. Markdown 文件加载器

```python
md_loader = DirectoryLoader(
    str(data_dir),
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
    recursive=True,
    show_progress=False,
    silent_errors=True,
)
```

与文本加载器几乎相同，只是 `glob` 模式改为 `"**/*.md"`，专门匹配 Markdown 文件。

---

### 7. PDF 文件加载器

```python
pdf_loader = DirectoryLoader(
    str(data_dir),
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    recursive=True,
    show_progress=False,
    silent_errors=True,
)
```

#### PDF 加载的特殊性

| 特点 | 说明 |
|------|------|
| `loader_cls=PyPDFLoader` | 使用专门的 PDF 加载器，内部使用 `pypdf` 库解析 PDF |
| 无 `loader_kwargs` | PyPDFLoader 不需要额外的编码参数，PDF 是二进制格式 |
| 自动分页 | PyPDFLoader 会将 PDF 的每一页作为一个独立的 Document |

**PyPDFLoader 工作原理**：
1. 读取 PDF 文件的二进制内容
2. 使用 `pypdf` 库解析页面结构和文本
3. 提取每页的文本内容
4. 为每页创建 Document 对象，metadata 中包含页码信息

---

### 8. 执行加载

```python
for loader in [text_loader, md_loader, pdf_loader]:
    try:
        docs = loader.load()
        documents.extend(docs)
    except Exception as e:
        print(f"警告: 加载文档时出错: {e}")
```

#### 执行流程

1. **遍历加载器**：依次执行文本、Markdown、PDF 三个加载器
2. **调用 load()**：每个加载器的 `load()` 方法会：
   - 扫描目录匹配文件
   - 使用指定的 `loader_cls` 加载每个文件
   - 返回 Document 对象列表
3. **合并结果**：使用 `extend()` 将新加载的文档追加到总列表
4. **异常处理**：捕获所有异常，打印警告但不中断程序

#### 为什么需要 try-except？

即使设置了 `silent_errors=True`，DirectoryLoader 仍可能在以下情况抛出异常：
- 目录权限问题
- 磁盘读取错误
- 文件被其他进程锁定

通过 try-except 确保单个加载器的失败不会影响其他格式的加载。

---

### 9. 返回结果

```python
return documents
```

返回包含所有加载文档的列表。每个 Document 对象包含：

```python
Document(
    page_content="文档的实际文本内容...",
    metadata={
        "source": "/path/to/file.txt",  # 文件路径
        # PDF 还会有 "page": 1 等额外信息
    }
)
```

---

## 在 RAG 流程中的位置

```
┌─────────────────────────────────────────────────────────────┐
│                      RAG 完整流程                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐ │
│   │   loader.py  │───▶│  chunking.py │───▶│ embedding.py │ │
│   │  加载文档    │    │  切分文本    │    │  生成向量    │ │
│   └──────────────┘    └──────────────┘    └──────────────┘ │
│          │                                            │     │
│          │    ┌──────────────┐    ┌──────────────┐    │     │
│          └───▶│   store.py   │◀───│     QA       │◀───┘     │
│               │ 向量数据库存储│    │   问答交互   │          │
│               └──────────────┘    └──────────────┘          │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

`loader.py` 是整个流程的入口，负责将外部文件转换为程序可处理的 Document 对象。

---

## 使用示例

### 在 main.py 中的调用

```python
from pathlib import Path
from rag_baseline.loader import load_documents

# 指定数据目录
data_dir = Path("./data")

# 加载所有文档
documents = load_documents(data_dir)

# 输出结果
print(f"共加载 {len(documents)} 个文档")
for doc in documents:
    print(f"来源: {doc.metadata['source']}")
    print(f"内容长度: {len(doc.page_content)} 字符")
```

### 支持的文件结构

```
data/
├── docs/
│   ├── article1.txt
│   ├── article2.txt
│   └── notes.md
├── papers/
│   ├── research1.pdf
│   └── research2.pdf
└── README.md
```

`load_documents(Path("./data"))` 会递归加载所有子目录中的 `.txt`、`.md`、`.pdf` 文件。

---

## 扩展建议

### 1. 添加更多文件格式支持

```python
# 添加 Word 文档支持
from langchain_community.document_loaders import Docx2txtLoader

docx_loader = DirectoryLoader(
    str(data_dir),
    glob="**/*.docx",
    loader_cls=Docx2txtLoader,
    recursive=True,
    silent_errors=True,
)
```

### 2. 添加网页加载支持

```python
from langchain_community.document_loaders import WebBaseLoader

# 直接加载网页
web_loader = WebBaseLoader("https://example.com/article")
web_docs = web_loader.load()
```

### 3. 添加自定义预处理

```python
def load_documents(data_dir: Path) -> List[Document]:
    documents = []
    # ... 加载代码 ...
    
    # 添加后处理：清理空白字符
    for doc in documents:
        doc.page_content = doc.page_content.strip()
        # 合并多个空行
        import re
        doc.page_content = re.sub(r'\n{3,}', '\n\n', doc.page_content)
    
    return documents
```

---

## 常见问题

### Q1: 为什么使用 `pathlib.Path` 而不是字符串？

**A**: `pathlib` 是 Python 3.4+ 推荐的路径处理方式，优势包括：
- 面向对象，方法链式调用（如 `path.parent / "subdir"`）
- 自动处理不同操作系统的路径分隔符（Windows `\` vs Unix `/`）
- 丰富的路径操作方法（`exists()`, `is_file()`, `glob()` 等）

### Q2: 如何处理大文件或大量文件？

**A**: 当前实现会一次性加载所有文档到内存。对于大规模数据，建议：
- 使用生成器模式惰性加载
- 分批处理，每批加载后立刻切分和存储
- 考虑使用更高效的存储格式（如 Parquet）

### Q3: PDF 加载失败怎么办？

**A**: 可能的解决方案：
- 检查 PDF 是否为扫描版（图片），需要使用 OCR
- 安装额外的依赖：`pip install pypdf`
- 尝试其他 PDF 加载器如 `PyMuPDFLoader` 或 `PDFPlumberLoader`

---

## 相关文件

| 文件 | 说明 |
|------|------|
| [main.py](main.py) | CLI 入口，调用 `load_documents()` |
| [chunking.py](chunking.py) | 接收 Document 列表进行文本切分 |
| [config.py](config.py) | 配置管理（如需要添加文件类型配置） |

---

## 总结

`loader.py` 是一个简洁而功能完整的文档加载模块，通过 LangChain 的加载器实现了：

1. **多格式支持**：TXT、Markdown、PDF
2. **递归扫描**：自动遍历子目录
3. **错误处理**：静默跳过问题文件
4. **统一接口**：返回标准的 LangChain Document 对象

它是整个 RAG 系统的数据入口，为后续的文本处理和向量检索奠定基础。
