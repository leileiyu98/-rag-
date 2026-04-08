"""向量存储模块 - 使用 LangChain 的 Chroma 向量存储

支持两种检索模式：
1. Similarity Search（默认）：按相似度排序，返回最相似的文档
2. MMR (Maximal Marginal Relevance)：在相似度和多样性之间权衡，避免返回重复内容
"""

from pathlib import Path
from typing import List, Literal, Optional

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


def get_retriever(
    vector_store: Chroma,
    top_k: Optional[int] = None,
    retrieval_mode: Optional[Literal["similarity", "mmr"]] = None, #通过此代码可以切换检索模式，默认是similarity模式
) -> Chroma:
    """
    获取检索器，支持 Similarity 和 MMR 两种模式
    
    MMR (Maximal Marginal Relevance) 检索原理：
    - 先从向量库中找出 fetch_k 个最相似的候选文档
    - 然后使用 MMR 算法从中选择 k 个文档
    - 算法会权衡相似度和多样性，lambda_mult 越大越注重多样性
    
    适用场景：
    - similarity：默认模式，适合大多数情况
    - mmr：当检索结果重复度高时，用 MMR 增加多样性
    
    Args:
        vector_store: Chroma 向量存储实例
        top_k: 检索数量（默认使用配置值）
        retrieval_mode: 检索模式，"similarity" 或 "mmr"（默认使用配置值）
        
    Returns:
        Chroma: 配置好的检索器对象
    """
    # 使用传入参数或配置默认值
    k = top_k or settings.top_k
    mode = retrieval_mode or settings.retrieval_mode
    
    if mode == "mmr":
        # MMR 检索：相似度和多样性的权衡
        # fetch_k: 候选池大小，必须 >= k
        # lambda_mult: 多样性权重，0=只考虑相似度，1=只考虑多样性
        search_kwargs = {
            "k": k,
            "fetch_k": max(settings.mmr_fetch_k, k),  # 确保 fetch_k >= k
            "lambda_mult": settings.mmr_lambda_mult,
        }
        # 使用 MMR 检索类型
        return vector_store.as_retriever(
            search_type="mmr",
            search_kwargs=search_kwargs,
        )
    else:
        # Similarity 检索（默认）：纯相似度排序
        search_kwargs = {"k": k}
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
