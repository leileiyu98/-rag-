"""问答模块 - 使用 LangChain 的 RAG 链"""

from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag_baseline.config import settings
from rag_baseline.store import get_vector_store, get_retriever
from rag_baseline.embedding import get_embeddings
from rag_baseline.query_rewrite import rewrite_query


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


def _get_all_documents_from_store(vector_store) -> List[Document]:
    """
    从向量存储中获取所有文档
    
    用于混合检索构建 BM25 索引
    
    Args:
        vector_store: Chroma 向量存储实例
        
    Returns:
        List[Document]: 所有文档列表
    """
    # 获取集合中的所有数据
    result = vector_store._collection.get()
    
    documents = []
    for i, doc_content in enumerate(result["documents"]):
        # 重建 Document 对象
        metadata = result["metadatas"][i] if result["metadatas"] else {}
        doc = Document(page_content=doc_content, metadata=metadata)
        documents.append(doc)
    
    return documents


def _retrieve_documents(vector_store, query: str, top_k: Optional[int] = None) -> List[Document]:
    """
    检索文档，支持普通检索和混合检索
    
    Args:
        vector_store: Chroma 向量存储实例
        query: 查询字符串
        top_k: 返回结果数量
        
    Returns:
        List[Document]: 检索结果
    """
    k = top_k or settings.top_k
    
    if settings.enable_hybrid_retrieval:
        # 混合检索：Dense + Sparse
        from rag_baseline.hybrid_retriever import get_hybrid_retriever
        
        # 获取所有文档构建 BM25 索引
        all_docs = _get_all_documents_from_store(vector_store)
        
        # 使用混合检索器
        hybrid_retriever = get_hybrid_retriever(
            vector_store=vector_store,
            documents=all_docs,
            top_k=k,
        )
        return hybrid_retriever.retrieve(query)
    else:
        # 普通检索：仅 Dense（向量相似度）
        retriever = get_retriever(vector_store, top_k=k)
        return retriever.invoke(query)


def ask_question(question: str, top_k: Optional[int] = None):
    """
    回答问题
    
    使用 LangChain 实现 RAG 流程：
    1. 检索相关文档（支持混合检索）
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
    
    # 步骤 1：查询改写（如果启用）
    # 改写后的查询仅用于检索，不改变原始问题
    search_query = rewrite_query(question) #如果ENABLE_QUERY_REWRITE为True，就用rewrite_query改写question，否则就用question
    
    # 步骤 2：检索相关文档（支持混合检索）
    retrieved_docs = _retrieve_documents(vector_store, search_query, top_k)
    
    # 步骤 3：构建上下文
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        context_parts.append(f"[S{i}] {doc.page_content}") #把检索到的document内容提取，变成一个List[str]
    context = "\n\n".join(context_parts) #List[str] -> str
    
    # 步骤 4：定义提示词模板
    system_prompt = """你是一个基于检索的问答助手。请使用以下检索到的上下文来回答问题。
如果你不知道答案，请明确说明"根据提供的资料，我无法回答这个问题"。
请保持回答简洁、准确，并在回答中自然地引用来源信息。

上下文：
{context}"""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 步骤 5：调用 LLM 生成答案（使用原始问题，不是改写后的问题）
    chain = prompt | llm
    result = chain.invoke({
        "context": context,
        "input": question,  # 重要：使用用户原始问题，不是 search_query
    })
    
    return {
        "question": question,
        "answer": result.content,
        "context": retrieved_docs,
    }
