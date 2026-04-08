# qa.py - 问答模块详解

## 模块概述

`qa.py` 是 RAG Baseline 项目的问答模块，是整个 RAG（检索增强生成）流程的最终环节。它整合了向量检索和大语言模型（LLM），实现基于文档的智能问答功能。

### RAG 的核心思想

```
┌─────────────────────────────────────────────────────────────────────┐
│                         RAG 工作流程                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   用户提问: "什么是机器学习？"                                       │
│                                                                     │
│       │                                                             │
│       ▼                                                             │
│   ┌─────────────────┐    ┌─────────────────┐    ┌───────────────┐  │
│   │   1. 检索       │───▶│   2. 构建上下文  │───▶│  3. LLM生成   │  │
│   │   (Retriever)   │    │   (Context)     │    │   (Answer)    │  │
│   └─────────────────┘    └─────────────────┘    └───────────────┘  │
│                                                                     │
│   从向量数据库中找到      将检索到的文档组织        LLM基于上下文    │
│   最相关的文档片段        成结构化的上下文          生成最终答案     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 核心功能

1. **LLM 初始化**：配置和创建大语言模型实例
2. **文档检索**：调用检索器获取相关文档
3. **上下文构建**：将检索结果组织成 LLM 可理解的格式
4. **答案生成**：使用提示词模板引导 LLM 生成答案

---

## 完整代码

```python
"""问答模块 - 使用 LangChain 的 RAG 链"""

from typing import Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag_baseline.config import settings
from rag_baseline.store import get_vector_store, get_retriever
from rag_baseline.embedding import get_embeddings


def get_llm():
    """
    获取 LangChain LLM 实例
    
    使用 ChatOpenAI 配合 DashScope 兼容接口
    
    Returns:
        ChatOpenAI: LangChain LLM 实例
    """
    return ChatOpenAI(
        model_name=settings.llm_model,            # 模型名称
        api_key=settings.dashscope_api_key,       # API 密钥
        base_url=settings.dashscope_base_url,     # DashScope 基础 URL
        temperature=0.7,                          # 创造性程度
    )


def ask_question(question: str, top_k: Optional[int] = None):
    """
    回答问题
    
    使用 LangChain 实现 RAG 流程：
    1. 检索相关文档
    2. 构建上下文
    3. 调用 LLM 生成答案
    
    Args:
        question: 用户问题
        top_k: 检索数量
        
    Returns:
        包含答案和来源的字典
    """
    # 初始化组件
    llm = get_llm()
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    retriever = get_retriever(vector_store, top_k=top_k)
    
    # 步骤 1：检索相关文档
    retrieved_docs = retriever.invoke(question)
    
    # 步骤 2：构建上下文
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        context_parts.append(f"[S{i}] {doc.page_content}")
    context = "\n\n".join(context_parts)
    
    # 步骤 3：定义提示词模板
    system_prompt = """你是一个基于检索的问答助手。请使用以下检索到的上下文来回答问题。
如果你不知道答案，请明确说明"根据提供的资料，我无法回答这个问题"。
请保持回答简洁、准确，并在回答中自然地引用来源信息。

上下文：
{context}"""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 步骤 4：调用 LLM 生成答案
    chain = prompt | llm
    result = chain.invoke({
        "context": context,
        "input": question,
    })
    
    return {
        "question": question,
        "answer": result.content,
        "context": retrieved_docs,
    }
```

---

## 逐行解析

### 1. 模块级文档字符串

```python
"""问答模块 - 使用 LangChain 的 RAG 链"""
```

说明该模块的核心功能：**使用 LangChain 框架实现 RAG（检索增强生成）问答链**。

---

### 2. 导入语句

```python
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag_baseline.config import settings
from rag_baseline.store import get_vector_store, get_retriever
from rag_baseline.embedding import get_embeddings
```

#### 导入详解

| 导入 | 来源 | 用途 |
|------|------|------|
| `Optional` | `typing` | 类型注解，表示可选参数 |
| `ChatPromptTemplate` | `langchain_core.prompts` | 聊天提示词模板，用于构建 LLM 输入 |
| `ChatOpenAI` | `langchain_openai` | OpenAI 兼容的聊天模型接口 |
| `settings` | `rag_baseline.config` | 项目配置 |
| `get_vector_store`, `get_retriever` | `rag_baseline.store` | 向量存储和检索器 |
| `get_embeddings` | `rag_baseline.embedding` | 嵌入模型 |

#### 为什么选择 ChatOpenAI？

本项目使用阿里云的 **DashScope** 平台（灵积模型服务），它提供了 OpenAI 兼容的 API 接口。通过 `ChatOpenAI` 类并配置 `base_url`，可以直接调用通义千问等国产大模型。

| 方式 | 优点 | 缺点 |
|------|------|------|
| `ChatOpenAI` + DashScope | 兼容性好，代码可迁移 | 需要配置 base_url |
| `DashScope` 官方 SDK | 原生支持，功能完整 | 与 LangChain 集成需要额外工作 |

---

### 3. get_llm 函数

```python
def get_llm():
    """
    获取 LangChain LLM 实例
    
    使用 ChatOpenAI 配合 DashScope 兼容接口
    
    Returns:
        ChatOpenAI: LangChain LLM 实例
    """
    return ChatOpenAI(
        model_name=settings.llm_model,            # 模型名称
        api_key=settings.dashscope_api_key,       # API 密钥
        base_url=settings.dashscope_base_url,     # DashScope 基础 URL
        temperature=0.7,                          # 创造性程度
    )
```

#### 函数解析

返回一个配置好的 `ChatOpenAI` 实例，用于与 LLM 交互。

#### ChatOpenAI 参数详解

| 参数 | 值 | 说明 |
|------|-----|------|
| `model_name` | `settings.llm_model` (默认 "qwen-plus") | 模型名称 |
| `api_key` | `settings.dashscope_api_key` | API 密钥，从环境变量或 .env 读取 |
| `base_url` | `settings.dashscope_base_url` | DashScope API 基础 URL |
| `temperature` | `0.7` | 采样温度，控制输出的随机性 |

#### 配置值来源

```python
# config.py
class Settings(BaseSettings):
    # DashScope API 配置
    dashscope_api_key: Optional[str] = None
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    
    # 模型配置
    llm_model: str = "qwen-plus"  # 大语言模型名称
```

#### temperature 参数详解

```
temperature 范围: 0.0 ~ 2.0

├─ 0.0: 确定性输出，每次回答几乎相同
│        适合：事实查询、代码生成
│
├─ 0.7: 平衡创造性和确定性（本项目默认值）
│        适合：一般问答、解释说明
│
└─ 1.0+: 更具创造性，输出更随机
         适合：创意写作、头脑风暴
```

#### DashScope 支持的模型

| 模型 | 说明 | 适用场景 |
|------|------|----------|
| `qwen-plus` | 通义千问增强版（默认） | 通用对话、复杂任务 |
| `qwen-turbo` | 通义千问极速版 | 快速响应、简单任务 |
| `qwen-max` | 通义千问旗舰版 | 高难度推理、专业领域 |
| `qwen-coder-plus` | 代码专用模型 | 编程辅助、代码解释 |

---

### 4. ask_question 函数

```python
def ask_question(question: str, top_k: Optional[int] = None):
    """
    回答问题
    
    使用 LangChain 实现 RAG 流程：
    1. 检索相关文档
    2. 构建上下文
    3. 调用 LLM 生成答案
    
    Args:
        question: 用户问题
        top_k: 检索数量
        
    Returns:
        包含答案和来源的字典
    """
```

#### 函数签名解析

| 元素 | 说明 |
|------|------|
| `question: str` | 用户的问题，必填参数 |
| `top_k: Optional[int]` | 检索文档数量，可选，默认使用配置值 |
| 返回值 `dict` | 包含 question、answer、context 的字典 |

---

### 5. 初始化组件

```python
# 初始化组件
llm = get_llm()
embeddings = get_embeddings()
vector_store = get_vector_store(embeddings)
retriever = get_retriever(vector_store, top_k=top_k)
```

#### 组件初始化流程

```
┌─────────────────────────────────────────────────────────────────────┐
│                        组件初始化流程                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   get_llm()                                                         │
│       └──▶ ChatOpenAI 实例 (qwen-plus)                              │
│               └──▶ 用于生成答案                                      │
│                                                                     │
│   get_embeddings()                                                  │
│       └──▶ OpenAIEmbeddings 实例 (text-embedding-v4)                │
│               └──▶ 用于向量检索（查询向量化）                         │
│                                                                     │
│   get_vector_store(embeddings)                                      │
│       └──▶ Chroma 实例                                              │
│               └──▶ 连接向量数据库                                     │
│                                                                     │
│   get_retriever(vector_store, top_k)                                │
│       └──▶ Retriever 实例                                           │
│               └──▶ 用于相似性搜索                                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

### 6. 步骤 1：检索相关文档

```python
# 步骤 1：检索相关文档
retrieved_docs = retriever.invoke(question)
```

#### 检索过程详解

```
┌─────────────────────────────────────────────────────────────────────┐
│                        文档检索过程                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   输入: "什么是机器学习？"                                          │
│                                                                     │
│       │                                                             │
│       ▼                                                             │
│   ┌─────────────────────────────────────┐                           │
│   │  1. 问题向量化                      │                           │
│   │     "什么是机器学习？"              │                           │
│   │          ↓ embeddings               │                           │
│   │     [0.23, -0.15, 0.87, ...]        │                           │
│   │     (1536 维向量)                   │                           │
│   └─────────────────────────────────────┘                           │
│       │                                                             │
│       ▼                                                             │
│   ┌─────────────────────────────────────┐                           │
│   │  2. 相似性搜索                      │                           │
│   │     在 ChromaDB 中查找最相似的向量   │                           │
│   │     使用余弦相似度计算相似度         │                           │
│   └─────────────────────────────────────┘                           │
│       │                                                             │
│       ▼                                                             │
│   输出: [Document1, Document2, Document3, Document4]                 │
│   （按相似度排序，top_k=4）                                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

#### 检索结果示例

```python
retrieved_docs = [
    Document(
        page_content="机器学习是人工智能的一个分支，它使计算机能够从数据中学习...",
        metadata={"source": "./data/ai_intro.md"}
    ),
    Document(
        page_content="深度学习是机器学习的一种方法，使用神经网络处理复杂数据...",
        metadata={"source": "./data/deep_learning.txt"}
    ),
    # ... 更多文档
]
```

---

### 7. 步骤 2：构建上下文

```python
# 步骤 2：构建上下文
context_parts = []
for i, doc in enumerate(retrieved_docs, 1):
    context_parts.append(f"[S{i}] {doc.page_content}")
context = "\n\n".join(context_parts)
```

#### 上下文构建详解

| 代码 | 作用 |
|------|------|
| `enumerate(retrieved_docs, 1)` | 遍历文档，从 1 开始编号 |
| `f"[S{i}] {doc.page_content}"` | 为每个文档添加来源标记，如 `[S1]`、`[S2]` |
| `"\n\n".join(context_parts)` | 用双换行分隔各文档 |

#### 构建后的上下文示例

```
输入文档:
┌─────────────────────────────────────────────────────────────────────┐
│ Document 1: "机器学习是 AI 的分支..." (来自 ai_intro.md)            │
│ Document 2: "深度学习是 ML 的方法..." (来自 deep_learning.txt)      │
│ Document 3: "监督学习需要标注数据..." (来自 ml_types.md)            │
└─────────────────────────────────────────────────────────────────────┘

构建后的上下文:
┌─────────────────────────────────────────────────────────────────────┐
│ [S1] 机器学习是 AI 的分支...                                        │
│                                                                     │
│ [S2] 深度学习是 ML 的方法...                                        │
│                                                                     │
│ [S3] 监督学习需要标注数据...                                        │
└─────────────────────────────────────────────────────────────────────┘
```

**为什么要添加 `[S{i}]` 标记？**

1. **来源追溯**：LLM 可以在回答中引用这些标记，指明信息来源
2. **防止混淆**：明确区分不同文档的内容边界
3. **便于验证**：用户可以根据标记找到原始文档

---

### 8. 步骤 3：定义提示词模板

```python
# 步骤 3：定义提示词模板
system_prompt = """你是一个基于检索的问答助手。请使用以下检索到的上下文来回答问题。
如果你不知道答案，请明确说明"根据提供的资料，我无法回答这个问题"。
请保持回答简洁、准确，并在回答中自然地引用来源信息。

上下文：
{context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])
```

#### 提示词工程（Prompt Engineering）

提示词模板由两部分组成：

| 角色 | 内容 | 作用 |
|------|------|------|
| `system` | 系统提示词 | 定义 AI 的角色和行为准则 |
| `human` | 用户输入 | 用户的问题 |

#### 系统提示词解析

```
"你是一个基于检索的问答助手。"
└──▶ 定义角色：让模型明确自己的任务定位

"请使用以下检索到的上下文来回答问题。"
└──▶ 约束条件：必须使用提供的上下文，不能依赖预训练知识

"如果你不知道答案，请明确说明..."
└──▶ 诚实性要求：避免幻觉（hallucination），不知道就承认

"请保持回答简洁、准确..."
└──▶ 输出风格：控制回答长度和质量

"并在回答中自然地引用来源信息。"
└──▶ 可追溯性：让模型引用 [S1]、[S2] 等标记

"上下文：\n{context}"
└──▶ 占位符：{context} 会被实际检索到的内容替换
```

#### ChatPromptTemplate

`ChatPromptTemplate` 是 LangChain 的提示词模板类，支持多角色对话格式：

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是助手..."),      # 系统消息
    ("human", "{input}"),           # 用户消息（带变量）
    ("ai", "好的，我明白了。"),      # AI 消息（可选，用于 few-shot）
])
```

这种格式与 OpenAI、DashScope 等聊天模型的 API 格式一致。

---

### 9. 步骤 4：调用 LLM 生成答案

```python
# 步骤 4：调用 LLM 生成答案
chain = prompt | llm
result = chain.invoke({
    "context": context,
    "input": question,
})
```

#### LangChain 表达式语言（LCEL）

```python
chain = prompt | llm
```

这是 LangChain 的管道操作符（`|`），类似于 Unix 管道的概念：

```
输入数据 ──▶ prompt ──▶ llm ──▶ 输出结果

其中：
- prompt: 将输入格式化为消息列表
- llm: 调用大语言模型生成回复
```

#### 完整调用流程

```
┌─────────────────────────────────────────────────────────────────────┐
│                      LLM 调用流程                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   chain.invoke({                                                    │
│       "context": "[S1] 机器学习是...\n\n[S2] 深度学习是...",        │
│       "input": "什么是机器学习？"                                   │
│   })                                                                │
│                                                                     │
│       │                                                             │
│       ▼                                                             │
│   ┌─────────────────────────────────────┐                           │
│   │  prompt 格式化                      │                           │
│   │                                     │                           │
│   │  system: 你是基于检索的问答助手...   │                           │
│   │         上下文：                    │                           │
│   │         [S1] 机器学习是...          │                           │
│   │         [S2] 深度学习是...          │                           │
│   │                                     │                           │
│   │  human: 什么是机器学习？            │                           │
│   └─────────────────────────────────────┘                           │
│       │                                                             │
│       ▼                                                             │
│   ┌─────────────────────────────────────┐                           │
│   │  调用 DashScope API                 │                           │
│   │  model: qwen-plus                   │                           │
│   │  temperature: 0.7                   │                           │
│   └─────────────────────────────────────┘                           │
│       │                                                             │
│       ▼                                                             │
│   返回: AIMessage(content="机器学习是人工智能的一个分支...")         │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

### 10. 返回结果

```python
return {
    "question": question,
    "answer": result.content,
    "context": retrieved_docs,
}
```

#### 返回结构

| 字段 | 类型 | 说明 |
|------|------|------|
| `question` | `str` | 原始问题 |
| `answer` | `str` | LLM 生成的答案（`result.content` 提取文本内容） |
| `context` | `List[Document]` | 检索到的原始文档列表，用于溯源 |

#### 返回示例

```python
{
    "question": "什么是机器学习？",
    "answer": "机器学习是人工智能的一个分支，它使计算机能够从数据中学习规律，而无需显式编程[S1]。深度学习则是机器学习的一种方法，使用多层神经网络处理复杂数据[S2]。",
    "context": [
        Document(page_content="机器学习是人工智能的一个分支...", metadata={...}),
        Document(page_content="深度学习是机器学习的一种方法...", metadata={...}),
    ]
}
```

---

## 在 RAG 流程中的位置

```
┌─────────────────────────────────────────────────────────────────────┐
│                          RAG 完整流程                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   数据准备阶段                                                       │
│   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐          │
│   │  loader.py  │────▶│ chunking.py │────▶│embedding.py │          │
│   │   加载文档   │     │  切分文本   │     │  生成向量   │          │
│   └─────────────┘     └─────────────┘     └──────┬──────┘          │
│                                                  │                  │
│                                                  ▼                  │
│   ┌──────────────────────────────────────────────────────────┐     │
│   │                    store.py                              │     │
│   │              向量数据库存储                               │     │
│   └──────────────────────────────────────────────────────────┘     │
│                              ▲                                      │
│                              │                                      │
│   问答阶段                    │                                      │
│   ┌─────────────┐            │                                      │
│   │   qa.py     │────────────┘                                      │
│   │  问答模块   │                                                   │
│   │             │    1. get_retriever() ◀── 从 store 获取检索器      │
│   │             │    2. retriever.invoke() ──▶ 向量检索             │
│   │             │    3. 构建上下文                                   │
│   │             │    4. LLM 生成答案                                │
│   └─────────────┘                                                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 使用示例

### 在 main.py 中的调用

```python
from rag_baseline.qa import ask_question

# 提问
result = ask_question("什么是人工智能？", top_k=4)

# 输出答案
print(f"问题: {result['question']}")
print(f"答案: {result['answer']}")

# 显示参考来源
print("\n参考来源:")
for i, doc in enumerate(result['context'], 1):
    print(f"[{i}] {doc.metadata['source']}")
```

### 完整问答流程测试

```python
from rag_baseline.qa import ask_question

# 测试问题
test_questions = [
    "什么是机器学习？",
    "深度学习和机器学习有什么区别？",
    "监督学习和无监督学习有什么不同？",
]

for question in test_questions:
    print(f"\n{'='*50}")
    print(f"问题: {question}")
    print('='*50)
    
    result = ask_question(question, top_k=3)
    
    print(f"\n答案:\n{result['answer']}")
    print(f"\n参考来源:")
    for i, doc in enumerate(result['context'], 1):
        source = doc.metadata.get('source', '未知')
        preview = doc.page_content[:80] + "..."
        print(f"  [{i}] {source}")
        print(f"      {preview}")
```

---

## 提示词优化建议

### 1. 添加 Few-Shot 示例

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "什么是深度学习？"),
    ("ai", "深度学习是机器学习的一个子领域，它使用多层神经网络来学习数据的层次化表示[S1]。"),
    ("human", "{input}"),
])
```

### 2. 添加输出格式要求

```python
system_prompt = """你是一个基于检索的问答助手...

请按以下格式回答：
1. 直接回答：简洁明了的答案
2. 详细解释：基于上下文的详细说明
3. 参考来源：列出使用的 [S{n}] 标记

上下文：
{context}"""
```

### 3. 添加语言约束

```python
system_prompt = """你是一个基于检索的问答助手...

重要约束：
- 必须使用中文回答
- 回答长度控制在 200 字以内
- 如果上下文不足，明确说明"信息不足"

上下文：
{context}"""
```

---

## 常见问题

### Q1: 为什么使用 `ChatOpenAI` 而不是专门的 DashScope 类？

**A**: DashScope 提供了 OpenAI 兼容的 API 接口，使用 `ChatOpenAI` 有以下优势：
1. **代码可移植性**：可以轻松切换到其他 OpenAI 兼容服务
2. **LangChain 生态**：更好的与 LangChain 其他组件集成
3. **统一接口**：与项目中 `OpenAIEmbeddings` 保持一致

### Q2: 如何减少 LLM 的幻觉（Hallucination）？

**A**: 本模块采取了以下措施：
1. **明确约束**：提示词中要求"使用提供的上下文"
2. **诚实性要求**：明确指示"不知道就承认"
3. **来源引用**：要求引用 `[S{n}]` 标记，便于验证
4. **低 temperature**：0.7 是创造性和确定性的平衡

### Q3: 可以流式输出答案吗？

**A**: 可以，修改如下：

```python
def ask_question_stream(question: str, top_k: Optional[int] = None):
    """流式输出答案"""
    # ... 初始化组件和检索 ...
    
    chain = prompt | llm
    
    # 使用 stream 代替 invoke
    for chunk in chain.stream({
        "context": context,
        "input": question,
    }):
        yield chunk.content  # 逐字/逐句输出
```

### Q4: 如何评估 RAG 的效果？

**A**: 可以从以下维度评估：

| 维度 | 指标 | 方法 |
|------|------|------|
| 检索质量 | 召回率、精确率 | 人工标注相关文档 |
| 答案质量 | 准确性、完整性 | 人工评分 |
| 响应速度 | 检索时间、生成时间 | 日志记录 |
| 用户体验 | 满意度 | 用户反馈 |

---

## 扩展建议

### 1. 添加重排序（Reranking）

```python
def ask_question_with_rerank(question: str, top_k: int = 4, rerank_k: int = 10):
    """使用重排序提高检索质量"""
    # 初始检索更多文档
    retriever = get_retriever(vector_store, top_k=rerank_k)
    initial_docs = retriever.invoke(question)
    
    # 使用重排序模型（如 bge-reranker）
    from langchain.retrievers import ContextualCompressionRetriever
    from langchain_community.document_transformers import EmbeddingsRedundantFilter
    
    # 压缩和重排序
    compressor = EmbeddingsRedundantFilter(embeddings=embeddings)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=retriever
    )
    
    final_docs = compression_retriever.invoke(question)[:top_k]
    # ... 后续流程
```

### 2. 添加对话历史支持

```python
from langchain_core.messages import HumanMessage, AIMessage

def ask_question_with_history(question: str, history: list = None, top_k: int = 4):
    """支持多轮对话"""
    history = history or []
    
    # 构建带历史的提示词
    messages = [("system", system_prompt)]
    
    for h in history:
        messages.append(("human", h["question"]))
        messages.append(("ai", h["answer"]))
    
    messages.append(("human", "{input}"))
    
    prompt = ChatPromptTemplate.from_messages(messages)
    # ... 后续流程
```

### 3. 添加答案缓存

```python
from functools import lru_cache
import hashlib

def _get_cache_key(question: str, top_k: int) -> str:
    """生成缓存键"""
    return hashlib.md5(f"{question}:{top_k}".encode()).hexdigest()

def ask_question_with_cache(question: str, top_k: Optional[int] = None):
    """带缓存的问答"""
    cache_key = _get_cache_key(question, top_k or settings.top_k)
    
    # 检查缓存
    if cache_key in answer_cache:
        return answer_cache[cache_key]
    
    # 执行问答
    result = ask_question(question, top_k)
    
    # 存入缓存
    answer_cache[cache_key] = result
    return result
```

---

## 相关文件

| 文件 | 说明 |
|------|------|
| [store.py](store.py) | 提供 `get_vector_store()` 和 `get_retriever()` |
| [embedding.py](embedding.py) | 提供 `get_embeddings()` |
| [config.py](config.py) | 配置 llm_model、temperature 等参数 |
| [main.py](main.py) | CLI 入口，调用 `ask_question()` |

---

## 总结

`qa.py` 是 RAG 系统的核心交互模块：

1. **LLM 封装**：`get_llm()` 提供配置好的大语言模型实例
2. **RAG 流程**：`ask_question()` 实现完整的检索-生成流程
3. **提示词工程**：精心设计的系统提示词约束 LLM 行为
4. **可追溯性**：通过 `[S{n}]` 标记实现答案来源追溯

它是用户与 RAG 系统交互的接口，将向量检索和 LLM 生成完美结合，实现基于文档的智能问答。
