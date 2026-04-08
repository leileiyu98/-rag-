# main.py - CLI 入口模块详解

## 模块概述

`main.py` 是 RAG Baseline 项目的命令行界面（CLI）入口模块，负责整合所有功能模块，提供用户友好的命令行交互界面。它使用 **Typer** 框架构建命令行应用，使用 **Rich** 库美化输出，是整个项目的"指挥中心"。

### 核心功能

1. **文档入库** (`ingest` 命令)：将文档加载、切分、嵌入并存储到向量数据库
2. **智能问答** (`ask` 命令)：基于已入库的文档回答问题
3. **状态查看** (`status` 命令)：显示配置信息和数据库状态

***

## 完整代码

```python
"""CLI 入口模块 - 使用 Typer 实现命令行交互界面"""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_baseline.config import settings
from rag_baseline.loader import load_documents
from rag_baseline.chunking import split_documents
from rag_baseline.embedding import get_embeddings
from rag_baseline.store import get_vector_store, add_documents, reset_collection
from rag_baseline.qa import ask_question

# 创建 Typer 应用实例
app = typer.Typer(
    name="rag-baseline",
    help="使用 LangChain 的简单 RAG（检索增强生成）学习项目",
    add_completion=False,
)

# 创建 Rich 控制台实例，用于美化输出
console = Console()


@app.command()
def ingest(
    data_dir: Path = typer.Option(
        "./data",
        "--data-dir",
        "-d",
        help="包含待入库文档的目录路径",
    ),
    recreate: bool = typer.Option(
        False,
        "--recreate",
        "-r",
        help="重新创建集合（删除已有数据）",
    ),
) -> None:
    """
    将文档导入向量数据库
    
    该命令会执行以下步骤：
    1. 加载指定目录中的所有文档
    2. 将文档切分为小块
    3. 生成嵌入向量并存储到 ChromaDB
    """
    console.print(Panel.fit("[bold blue]RAG Baseline (LangChain) - 文档入库[/bold blue]"))

    # 检查数据目录是否存在
    if not data_dir.exists():
        console.print(f"[red]错误: 数据目录 '{data_dir}' 不存在[/red]")
        raise typer.Exit(1)

    # 如果需要，重置集合
    if recreate:
        reset_collection()
        console.print("[yellow]集合重置完成[/yellow]")

    # ========== 步骤 1：加载文档 ==========
    with console.status("[blue]正在加载文档...[/blue]"):
        documents = load_documents(data_dir)

    if not documents:
        console.print("[yellow]警告: 数据目录中没有找到文档[/yellow]")
        raise typer.Exit(0)

    console.print(f"[green]已加载 {len(documents)} 个文档[/green]")

    # ========== 步骤 2：切分文档 ==========
    with console.status("[blue]正在切分文档...[/blue]"):
        chunks = split_documents(documents)
    console.print(f"[green]已创建 {len(chunks)} 个文本块[/green]")

    # ========== 步骤 3：存储到向量数据库 ==========
    with console.status("[blue]正在生成嵌入向量并存储...[/blue]"):
        embeddings = get_embeddings()
        vector_store = get_vector_store(embeddings)
        add_documents(vector_store, chunks)

    console.print(f"[green]成功存储到向量数据库[/green]")
    console.print("[bold green]文档入库完成！[/bold green]")


@app.command()
def ask(
    question: str = typer.Argument(..., help="你的问题"),
    top_k: Optional[int] = typer.Option(
        None,
        "--top-k",
        "-k",
        help="检索的文档数量（默认使用配置值）",
    ),
) -> None:
    """
    基于已入库的文档回答问题
    
    该命令会：
    1. 检索最相关的文档片段
    2. 使用 LLM 生成答案
    """
    console.print(Panel.fit("[bold blue]RAG Baseline (LangChain) - 智能问答[/bold blue]"))

    # 执行问答
    with console.status("[blue]正在思考...[/blue]"):
        result = ask_question(question, top_k=top_k)

    # 显示答案
    console.print()
    console.print(Panel(
        result["answer"],
        title="[bold green]答案[/bold green]",
        border_style="green",
    ))

    # 显示来源
    if result.get("context"):
        table = Table(title="参考来源", show_header=True, header_style="bold magenta")
        table.add_column("序号", style="cyan", width=4)
        table.add_column("来源", style="blue")
        table.add_column("内容预览", style="dim")

        for i, doc in enumerate(result["context"][:4], 1):
            source = doc.metadata.get("source", "未知")
            content = doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
            table.add_row(str(i), source, content)

        console.print(table)


@app.command()
def status() -> None:
    """显示向量数据库的当前状态"""
    console.print(Panel.fit("[bold blue]RAG Baseline (LangChain) - 状态信息[/bold blue]"))

    # 获取向量存储
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    
    # 获取集合信息
    try:
        count = vector_store._collection.count()
    except Exception:
        count = 0

    # 显示配置信息
    config_table = Table(title="配置信息", show_header=True, header_style="bold cyan")
    config_table.add_column("配置项", style="blue")
    config_table.add_column("当前值", style="green")

    config_table.add_row("LLM 模型", settings.llm_model)
    config_table.add_row("嵌入模型", settings.embedding_model)
    config_table.add_row("文本块大小", str(settings.chunk_size))
    config_table.add_row("重叠大小", str(settings.chunk_overlap))
    config_table.add_row("检索数量 (Top K)", str(settings.top_k))
    config_table.add_row("集合名称", settings.chroma_collection)
    config_table.add_row("持久化目录", settings.chroma_persist_dir)

    console.print(config_table)
    console.print()

    # 显示集合状态
    collection_table = Table(title="集合状态", show_header=True, header_style="bold cyan")
    collection_table.add_column("属性", style="blue")
    collection_table.add_column("值", style="green")
    collection_table.add_row("文档块总数", str(count))
    console.print(collection_table)


if __name__ == "__main__":
    app()
```

***

## 逐行解析

### 1. 模块级文档字符串

```python
"""CLI 入口模块 - 使用 Typer 实现命令行交互界面"""
```

说明该模块的核心功能：**使用 Typer 框架构建命令行交互界面**。

***

### 2. 导入语句

```python
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_baseline.config import settings
from rag_baseline.loader import load_documents
from rag_baseline.chunking import split_documents
from rag_baseline.embedding import get_embeddings
from rag_baseline.store import get_vector_store, add_documents, reset_collection
from rag_baseline.qa import ask_question
```

#### 导入详解

| 导入                                                      | 来源             | 用途        |
| ------------------------------------------------------- | -------------- | --------- |
| `Path`                                                  | `pathlib`      | 路径处理      |
| `Optional`                                              | `typing`       | 类型注解      |
| `typer`                                                 | 第三方库           | 构建 CLI 应用 |
| `Console`, `Panel`, `Table`                             | `rich`         | 美化终端输出    |
| `settings`                                              | `config.py`    | 项目配置      |
| `load_documents`                                        | `loader.py`    | 文档加载      |
| `split_documents`                                       | `chunking.py`  | 文本切分      |
| `get_embeddings`                                        | `embedding.py` | 嵌入模型      |
| `get_vector_store`, `add_documents`, `reset_collection` | `store.py`     | 向量存储操作    |
| `ask_question`                                          | `qa.py`        | 问答功能      |

#### 为什么选择 Typer？

| 框架        | 特点              | 适用场景                       |
| --------- | --------------- | -------------------------- |
| **Typer** | 基于类型注解，自动生成帮助信息 | **本项目选择**，现代 Python CLI 首选 |
| Click     | 功能强大，历史悠久       | 复杂 CLI 应用                  |
| argparse  | 标准库，无需安装        | 简单脚本                       |
| Fire      | Google 出品，极简    | 快速原型                       |

Typer 的优势在于：**类型安全、自动生成帮助、代码简洁**。

#### 为什么选择 Rich？

Rich 是一个 Python 库，用于在终端中渲染富文本（颜色、样式、表格、进度条等）。它让命令行界面更加美观和用户友好。

***

### 3. 创建 Typer 应用实例

```python
# 创建 Typer 应用实例
app = typer.Typer(
    name="rag-baseline",
    help="使用 LangChain 的简单 RAG（检索增强生成）学习项目",
    add_completion=False,
)
```

#### Typer 配置详解

| 参数               | 值                           | 说明             |
| ---------------- | --------------------------- | -------------- |
| `name`           | `"rag-baseline"`            | 应用名称，显示在帮助信息中  |
| `help`           | `"使用 LangChain 的简单 RAG..."` | 应用的描述信息        |
| `add_completion` | `False`                     | 禁用自动补全功能（简化使用） |

#### 应用实例的作用

`app` 是 Typer 应用的核心对象，所有命令都注册到这个实例上。类似于 Flask 的 `app` 对象。

***

### 4. 创建 Rich 控制台实例

```python
# 创建 Rich 控制台实例，用于美化输出
console = Console()
```

`Console` 是 Rich 的核心类，提供以下功能：

- 彩色文本输出
- 样式标记（如 `[red]错误[/red]`）
- 进度指示器
- 表格、面板等高级组件

***

### 5. ingest 命令 - 文档入库

```python
@app.command()
def ingest(
    data_dir: Path = typer.Option(
        "./data",
        "--data-dir",
        "-d",
        help="包含待入库文档的目录路径",
    ),
    recreate: bool = typer.Option(
        False,
        "--recreate",
        "-r",
        help="重新创建集合（删除已有数据）",
    ),
) -> None:
    """
    将文档导入向量数据库
    
    该命令会执行以下步骤：
    1. 加载指定目录中的所有文档
    2. 将文档切分为小块
    3. 生成嵌入向量并存储到 ChromaDB
    """
```

#### 装饰器 `@app.command()`

将函数注册为 CLI 命令。函数名 `ingest` 成为命令名。

#### 参数详解

| 参数         | 类型     | 默认值        | 选项                 | 说明     |
| ---------- | ------ | ---------- | ------------------ | ------ |
| `data_dir` | `Path` | `"./data"` | `--data-dir`, `-d` | 数据目录路径 |
| `recreate` | `bool` | `False`    | `--recreate`, `-r` | 是否重置集合 |

#### typer.Option 详解

```python
data_dir: Path = typer.Option(
    "./data",           # 默认值
    "--data-dir",       # 长选项名
    "-d",               # 短选项名
    help="...",         # 帮助信息
)
```

Typer 会根据类型注解自动生成：

- 命令行选项解析
- 类型转换（字符串 → Path）
- 帮助信息

***

### 6. ingest 命令 - 欢迎面板

```python
console.print(Panel.fit("[bold blue]RAG Baseline (LangChain) - 文档入库[/bold blue]"))
```

#### Rich 面板（Panel）

```
┌─────────────────────────────────────────┐
│  RAG Baseline (LangChain) - 文档入库    │
└─────────────────────────────────────────┘
```

- `Panel.fit()`：自适应内容宽度
- `[bold blue]`：Rich 样式标记，粗体蓝色

#### Rich 样式标记语法

```
[style]内容[/style]

常用样式：
- [red]红色[/red]
- [green]绿色[/green]
- [bold]粗体[/bold]
- [dim]暗淡[/dim]
```

***

### 7. ingest 命令 - 目录检查

```python
# 检查数据目录是否存在
if not data_dir.exists():
    console.print(f"[red]错误: 数据目录 '{data_dir}' 不存在[/red]")
    raise typer.Exit(1)
```

#### 错误处理

| 代码                  | 作用          |
| ------------------- | ----------- |
| `data_dir.exists()` | 检查路径是否存在    |
| `[red]...[/red]`    | 红色错误信息      |
| `typer.Exit(1)`     | 以错误码 1 退出程序 |

#### 退出码约定

| 退出码 | 含义     |
| --- | ------ |
| 0   | 成功     |
| 1   | 一般错误   |
| 其他  | 特定错误类型 |

***

### 8. ingest 命令 - 重置集合

```python
# 如果需要，重置集合
if recreate:
    reset_collection()
    console.print("[yellow]集合重置完成[/yellow]")
```

当用户指定 `--recreate` 或 `-r` 时，清空向量数据库，重新开始。

***

### 9. ingest 命令 - 步骤 1：加载文档

```python
# ========== 步骤 1：加载文档 ==========
with console.status("[blue]正在加载文档...[/blue]"):
    documents = load_documents(data_dir)

if not documents:
    console.print("[yellow]警告: 数据目录中没有找到文档[/yellow]")
    raise typer.Exit(0)

console.print(f"[green]已加载 {len(documents)} 个文档[/green]")
```

#### console.status 进度指示器

```python
with console.status("[blue]正在加载文档...[/blue]"):
    # 执行耗时操作
    documents = load_documents(data_dir)
```

显示一个旋转的进度指示器和文本，直到代码块执行完成。

#### 流程图

```
┌─────────────────────────────────────────────────────────────┐
│                      文档加载流程                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌─────────────────┐                                       │
│   │ 显示: 正在加载... │ ◀── 旋转进度指示器                    │
│   └────────┬────────┘                                       │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                       │
│   │ load_documents() │                                       │
│   │   扫描目录       │                                       │
│   │   加载文件       │                                       │
│   └────────┬────────┘                                       │
│            │                                                │
│       ┌────┴────┐                                           │
│       ▼         ▼                                           │
│   无文档      有文档                                         │
│      │          │                                            │
│      ▼          ▼                                            │
│   警告退出   显示: 已加载 N 个文档                            │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

***

### 10. ingest 命令 - 步骤 2：切分文档

```python
# ========== 步骤 2：切分文档 ==========
with console.status("[blue]正在切分文档...[/blue]"):
    chunks = split_documents(documents)
console.print(f"[green]已创建 {len(chunks)} 个文本块[/green]")
```

调用 `chunking.py` 的 `split_documents()` 函数，将文档切分成小块。

***

### 11. ingest 命令 - 步骤 3：存储到向量数据库

```python
# ========== 步骤 3：存储到向量数据库 ==========
with console.status("[blue]正在生成嵌入向量并存储...[/blue]"):
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    add_documents(vector_store, chunks)

console.print(f"[green]成功存储到向量数据库[/green]")
console.print("[bold green]文档入库完成！[/bold green]")
```

#### 完整入库流程

```
┌─────────────────────────────────────────────────────────────────────┐
│                        文档入库完整流程                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   步骤 1: 加载文档                                                   │
│   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐          │
│   │   .txt      │     │             │     │  Document   │          │
│   │   .md   ────┼────▶│  loader.py  ├────▶│   对象      │          │
│   │   .pdf      │     │             │     │   列表      │          │
│   └─────────────┘     └─────────────┘     └──────┬──────┘          │
│                                                  │                  │
│   步骤 2: 切分文档                                │                  │
│   ┌─────────────┐     ┌─────────────┐           │                  │
│   │  Document   │     │             │           │                  │
│   │   列表  ────┼────▶│ chunking.py ├───────────┘                  │
│   │             │     │             │                              │
│   └─────────────┘     └──────┬──────┘                              │
│                              │                                      │
│   步骤 3: 存储向量            ▼                                      │
│   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐          │
│   │   chunks    │     │             │     │   Chroma    │          │
│   │   列表  ────┼────▶│  store.py   ├────▶│   数据库    │          │
│   │             │     │             │     │             │          │
│   └─────────────┘     └─────────────┘     └─────────────┘          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

***

### 12. ask 命令 - 智能问答

```python
@app.command()
def ask(
    question: str = typer.Argument(..., help="你的问题"),
    top_k: Optional[int] = typer.Option(
        None,
        "--top-k",
        "-k",
        help="检索的文档数量（默认使用配置值）",
    ),
) -> None:
    """
    基于已入库的文档回答问题
    
    该命令会：
    1. 检索最相关的文档片段
    2. 使用 LLM 生成答案
    """
```

#### 参数详解

| 参数         | 类型              | 必需 | 选项              | 说明     |
| ---------- | --------------- | -- | --------------- | ------ |
| `question` | `str`           | 是  | 位置参数            | 用户的问题  |
| `top_k`    | `Optional[int]` | 否  | `--top-k`, `-k` | 检索文档数量 |

#### typer.Argument vs typer.Option

```python
# Argument: 位置参数，必需
def ask(question: str = typer.Argument(...)):
    # 使用: python main.py ask "什么是AI？"

# Option: 选项参数，可选
def ask(top_k: int = typer.Option(None)):
    # 使用: python main.py ask "什么是AI？" --top-k 5
```

***

### 13. ask 命令 - 执行问答

```python
console.print(Panel.fit("[bold blue]RAG Baseline (LangChain) - 智能问答[/bold blue]"))

# 执行问答
with console.status("[blue]正在思考...[/blue]"):
    result = ask_question(question, top_k=top_k)
```

调用 `qa.py` 的 `ask_question()` 函数执行完整的 RAG 流程。

***

### 14. ask 命令 - 显示答案

```python
# 显示答案
console.print()
console.print(Panel(
    result["answer"],
    title="[bold green]答案[/bold green]",
    border_style="green",
))
```

#### Rich 面板效果

```
┌─────────────────────────────────────────┐
│  答案                                   │  ◀── title
├─────────────────────────────────────────┤
│                                         │
│  机器学习是人工智能的一个分支...        │  ◀── content
│  它使计算机能够从数据中学习...          │
│                                         │
└─────────────────────────────────────────┘
     ▲
     └── border_style="green" (绿色边框)
```

***

### 15. ask 命令 - 显示来源

```python
# 显示来源
if result.get("context"):
    table = Table(title="参考来源", show_header=True, header_style="bold magenta")
    table.add_column("序号", style="cyan", width=4)
    table.add_column("来源", style="blue")
    table.add_column("内容预览", style="dim")

    for i, doc in enumerate(result["context"][:4], 1):
        source = doc.metadata.get("source", "未知")
        content = doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
        table.add_row(str(i), source, content)

    console.print(table)
```

#### Rich 表格效果

```
                        参考来源
┌──────┬─────────────────────┬──────────────────────────────────────┐
│ 序号 │ 来源                │ 内容预览                             │
├──────┼─────────────────────┼──────────────────────────────────────┤
│  1   │ ./data/ai_intro.md  │ 机器学习是人工智能的一个分支，它使...│
│  2   │ ./data/ml_types.txt │ 监督学习是机器学习的一种类型，需要...│
│  3   │ ./data/deep_learning│ 深度学习是机器学习的一种方法，使用...│
└──────┴─────────────────────┴──────────────────────────────────────┘
```

***

### 16. status 命令 - 状态查看

```python
@app.command()
def status() -> None:
    """显示向量数据库的当前状态"""
    console.print(Panel.fit("[bold blue]RAG Baseline (LangChain) - 状态信息[/bold blue]"))

    # 获取向量存储
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    
    # 获取集合信息
    try:
        count = vector_store._collection.count()
    except Exception:
        count = 0
```

获取向量数据库中文档块的总数。

***

### 17. status 命令 - 配置信息表

```python
# 显示配置信息
config_table = Table(title="配置信息", show_header=True, header_style="bold cyan")
config_table.add_column("配置项", style="blue")
config_table.add_column("当前值", style="green")

config_table.add_row("LLM 模型", settings.llm_model)
config_table.add_row("嵌入模型", settings.embedding_model)
config_table.add_row("文本块大小", str(settings.chunk_size))
config_table.add_row("重叠大小", str(settings.chunk_overlap))
config_table.add_row("检索数量 (Top K)", str(settings.top_k))
config_table.add_row("集合名称", settings.chroma_collection)
config_table.add_row("持久化目录", settings.chroma_persist_dir)

console.print(config_table)
console.print()
```

#### 显示效果

```
                              配置信息
┌───────────────────┬──────────────────────────────────────┐
│ 配置项            │ 当前值                               │
├───────────────────┼──────────────────────────────────────┤
│ LLM 模型          │ qwen-plus                            │
│ 嵌入模型          │ text-embedding-v4                    │
│ 文本块大小        │ 800                                  │
│ 重叠大小          │ 120                                  │
│ 检索数量 (Top K)  │ 4                                    │
│ 集合名称          │ rag_baseline                         │
│ 持久化目录        │ ./chroma_db                          │
└───────────────────┴──────────────────────────────────────┘
```

***

### 18. status 命令 - 集合状态表

```python
# 显示集合状态
collection_table = Table(title="集合状态", show_header=True, header_style="bold cyan")
collection_table.add_column("属性", style="blue")
collection_table.add_column("值", style="green")
collection_table.add_row("文档块总数", str(count))
console.print(collection_table)
```

***

### 19. 程序入口

```python
if __name__ == "__main__":
    app()
```

标准的 Python 程序入口。当直接运行文件时，执行 `app()` 启动 Typer 应用。

***

## 命令使用示例

### 1. 查看帮助

```bash
# 查看所有命令
python -m rag_baseline.main --help

# 查看 ingest 命令帮助
python -m rag_baseline.main ingest --help

# 查看 ask 命令帮助
python -m rag_baseline.main ask --help
```

### 2. 文档入库

```bash
# 基本用法（使用默认 ./data 目录）
python -m rag_baseline.main ingest

# 指定数据目录
python -m rag_baseline.main ingest --data-dir ./my_docs
python -m rag_baseline.main ingest -d ./my_docs

# 重置并重新导入
python -m rag_baseline.main ingest --recreate
python -m rag_baseline.main ingest -r

# 组合使用
python -m rag_baseline.main ingest -d ./my_docs -r
```

### 3. 智能问答

```bash
# 基本用法
python -m rag_baseline.main ask "什么是机器学习？"

# 指定检索数量
python -m rag_baseline.main ask "什么是深度学习？" --top-k 6
python -m rag_baseline.main ask "什么是深度学习？" -k 6
```

### 4. 查看状态

```bash
python -m rag_baseline.main status
```

***

## 项目架构图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           main.py (CLI 入口)                             │
│                              命令调度中心                                │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐             │
│   │   ingest     │    │     ask      │    │    status    │             │
│   │   文档入库    │    │   智能问答   │    │   状态查看   │             │
│   └──────┬───────┘    └──────┬───────┘    └──────┬───────┘             │
│          │                   │                   │                      │
│          ▼                   ▼                   ▼                      │
│   ┌──────────────────────────────────────────────────────────┐         │
│   │                      功能模块层                           │         │
│   ├──────────┬──────────┬──────────┬──────────┬──────────────┤         │
│   │ loader.py│chunking  │embedding │ store.py │   qa.py      │         │
│   │ 加载文档  │.py 切分  │.py 嵌入  │ 向量存储  │  问答        │         │
│   └──────────┴──────────┴──────────┴──────────┴──────────────┘         │
│                              ▲                                          │
│                              │                                          │
│   ┌──────────────────────────────────────────────────────────┐         │
│   │                      配置层                               │         │
│   │                      config.py                           │         │
│   └──────────────────────────────────────────────────────────┘         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

***

## 扩展建议

### 1. 添加交互式问答模式

```python
@app.command()
def chat():
    """进入交互式问答模式"""
    console.print(Panel.fit("[bold blue]交互式问答模式 (输入 'quit' 退出)[/bold blue]"))
    
    while True:
        question = console.input("[bold green]你: [/bold green]")
        
        if question.lower() in ("quit", "exit", "q"):
            console.print("[yellow]再见！[/yellow]")
            break
        
        with console.status("[blue]思考中...[/blue]"):
            result = ask_question(question)
        
        console.print(f"[bold cyan]AI: [/bold cyan]{result['answer']}\n")
```

### 2. 添加批量问答

```python
@app.command()
def batch_ask(
    questions_file: Path = typer.Argument(..., help="问题列表文件路径"),
    output_file: Path = typer.Option("answers.json", "--output", "-o"),
):
    """批量回答问题"""
    import json
    
    # 读取问题列表
    with open(questions_file, "r", encoding="utf-8") as f:
        questions = [line.strip() for line in f if line.strip()]
    
    answers = []
    for question in questions:
        result = ask_question(question)
        answers.append({
            "question": question,
            "answer": result["answer"],
        })
    
    # 保存结果
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(answers, f, ensure_ascii=False, indent=2)
    
    console.print(f"[green]已保存 {len(answers)} 个答案到 {output_file}[/green]")
```

### 3. 添加文档导出功能

```python
@app.command()
def export(
    output_file: Path = typer.Option("export.json", "--output", "-o"),
):
    """导出向量数据库中的所有文档"""
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    
    # 获取所有文档
    data = vector_store.get()
    
    import json
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "ids": data["ids"],
            "documents": data["documents"],
            "metadatas": data["metadatas"],
        }, f, ensure_ascii=False, indent=2)
    
    console.print(f"[green]已导出 {len(data['ids'])} 个文档到 {output_file}[/green]")
```

***

## 相关文件

| 文件                           | 说明                     |
| ---------------------------- | ---------------------- |
| [config.py](config.py)       | 提供 settings 配置         |
| [loader.py](loader.py)       | ingest 命令调用            |
| [chunking.py](chunking.py)   | ingest 命令调用            |
| [embedding.py](embedding.py) | ingest、ask、status 命令调用 |
| [store.py](store.py)         | ingest、ask、status 命令调用 |
| [qa.py](qa.py)               | ask 命令调用               |

***

## 总结

`main.py` 是 RAG Baseline 项目的 CLI 入口和指挥中心：

1. **Typer 框架**：提供现代化的命令行界面，自动生成帮助信息
2. **Rich 美化**：使用颜色、面板、表格提升用户体验
3. **命令设计**：`ingest`、`ask`、`status` 三个核心命令覆盖完整工作流
4. **模块整合**：协调调用所有功能模块，实现端到端的 RAG 流程

它是用户与 RAG 系统交互的桥梁，让复杂的技术通过简单的命令变得易用。
