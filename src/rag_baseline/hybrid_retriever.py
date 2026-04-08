"""混合检索模块 - Hybrid Retrieval (Dense + Sparse) - 工程版本

基于分数的加权融合实现：
1. Dense 检索：使用 similarity_search_with_score 获取余弦相似度
2. Sparse 检索：使用 BM25 分数
3. 分数归一化：Min-Max 归一化到 [0,1] 区间
4. 加权融合：final_score = alpha * dense_norm + beta * sparse_norm
5. 重排序：按融合分数降序排列

核心优势：
- 可量化的排序依据
- 可调的权重参数
- 工程级可解释性
"""

import hashlib
from typing import Dict, List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from rag_baseline.config import settings


class SimpleBM25Retriever:
    """
    简单的 BM25 关键词检索器
    
    基于 rank-bm25 库实现，轻量高效
    """
    
    def __init__(self, documents: List[Document]):
        """
        初始化 BM25 检索器
        
        Args:
            documents: 文档列表，用于构建 BM25 索引
        """
        self.documents = documents
        self.tokenized_docs = [
            self._simple_tokenize(doc.page_content)
            for doc in documents
        ] #输出类型为 List[List[str]]
        self.bm25 = BM25Okapi(self.tokenized_docs)
    
    def _simple_tokenize(self, text: str) -> List[str]:
        """
        简单分词：按非字母数字字符分割
        
        适合中文和英文混合场景，无需额外依赖
        """
        import re
        tokens = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+|\d+', text.lower())
        return tokens
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        """
        执行 BM25 检索
        
        Args:
            query: 查询字符串
            top_k: 返回结果数量
            
        Returns:
            List[Tuple[Document, float]]: (文档, BM25分数) 列表
        """
        tokenized_query = self._simple_tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        # 按分数排序，获取 top_k 索引
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k] #输出类型为 List[int]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.documents[idx], float(scores[idx])))
        #输出类型为 List[Tuple[Document, float]]
        return results


class HybridRetriever:
    """
    混合检索器：基于分数的加权融合（工程版本）
    
    融合公式：final_score = alpha * dense_norm + beta * sparse_norm
    """
    
    def __init__(
        self,
        vector_store: Chroma,
        documents: List[Document],
        top_k: int = 5,
        alpha: float = 0.7,  # Dense 权重
        beta: float = 0.3,   # Sparse 权重
    ):
        """
        初始化混合检索器
        
        Args:
            vector_store: Chroma 向量存储实例
            documents: 所有文档（用于构建 BM25 索引）
            top_k: 最终返回结果数量
            alpha: Dense 检索权重（默认 0.7）
            beta: Sparse 检索权重（默认 0.3）
        """
        self.vector_store = vector_store
        self.top_k = top_k
        self.alpha = alpha
        self.beta = beta
        
        # 初始化 BM25 检索器
        self.bm25_retriever = SimpleBM25Retriever(documents)
    
    def _get_doc_id(self, doc: Document) -> str:
        """
        生成文档唯一标识（用于去重）
        
        策略：
        1. source + page（最准确）
        2. source + 内容哈希（兜底）
        """
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        
        if page is not None:
            return f"{source}#page={page}"
        else:
            content_prefix = doc.page_content[:100].strip()
            content_hash = hashlib.md5(content_prefix.encode()).hexdigest()[:8]
            return f"{source}#hash={content_hash}"
    
    def _min_max_normalize(
        self,
        scores: List[float]
    ) -> List[float]:
        """
        Min-Max 归一化：将分数映射到 [0, 1] 区间
        
        公式：normalized = (score - min) / (max - min)
        
        Args:
            scores: 原始分数列表
            
        Returns:
            List[float]: 归一化后的分数列表
        """
        if not scores:
            return []
        
        min_score = min(scores)
        max_score = max(scores)
        
        # 避免除零
        if max_score == min_score:
            return [1.0] * len(scores)
        
        return [
            (score - min_score) / (max_score - min_score)
            for score in scores
        ]
    
    def _fuse_results(
        self,
        dense_results: List[Tuple[Document, float]],
        sparse_results: List[Tuple[Document, float]],
    ) -> List[Document]:
        """
        融合 Dense 和 Sparse 检索结果（基于分数的加权融合）
        
        步骤：
        1. 分别归一化 dense_score 和 sparse_score 到 [0,1]
        2. 构建文档池，合并两路结果
        3. 对每个文档计算融合分数：
           - 只来自 dense：final = alpha * dense_norm
           - 只来自 sparse：final = beta * sparse_norm
           - 同时来自两者：final = alpha * dense_norm + beta * sparse_norm
        4. 按融合分数降序排列，取 top_k
        
        Args:
            dense_results: (文档, 余弦相似度) 列表
            sparse_results: (文档, BM25分数) 列表
            
        Returns:
            List[Document]: 融合排序后的文档列表
        """
        # 步骤 1：归一化分数
        dense_docs, dense_scores = zip(*dense_results) if dense_results else ([], [])
        sparse_docs, sparse_scores = zip(*sparse_results) if sparse_results else ([], [])
        
        dense_norm = self._min_max_normalize(list(dense_scores))
        sparse_norm = self._min_max_normalize(list(sparse_scores))
        
        # 步骤 2：构建文档池（用 doc_id 作为 key）
        doc_pool: Dict[str, Tuple[Document, float, float]] = {}
        # 结构：{doc_id: (document, dense_norm_score, sparse_norm_score)}
        # 初始值：dense_norm=0, sparse_norm=0
        
        # 加入 Dense 结果
        for i, (doc, _) in enumerate(dense_results):
            doc_id = self._get_doc_id(doc)
            doc_pool[doc_id] = (doc, dense_norm[i], 0.0)
        
        # 加入 Sparse 结果（可能覆盖或叠加）
        for i, (doc, _) in enumerate(sparse_results):
            doc_id = self._get_doc_id(doc)
            if doc_id in doc_pool:
                # 已存在，叠加 sparse 分数
                existing_doc, d_score, _ = doc_pool[doc_id]
                doc_pool[doc_id] = (existing_doc, d_score, sparse_norm[i])
            else:
                # 新文档
                doc_pool[doc_id] = (doc, 0.0, sparse_norm[i])
        
        # 步骤 3：计算融合分数
        fused_results = []
        for doc_id, (doc, d_norm, s_norm) in doc_pool.items():
            # 加权融合公式
            final_score = self.alpha * d_norm + self.beta * s_norm
            fused_results.append((doc, final_score))
        
        # 步骤 4：按融合分数降序排列，取 top_k
        fused_results.sort(key=lambda x: x[1], reverse=True)
        
        return [doc for doc, _ in fused_results[:self.top_k]]
    
    def retrieve(self, query: str) -> List[Document]:
        """
        执行混合检索（基于分数的加权融合版本）
        
        流程：
        1. Dense 检索：获取 (文档, 余弦相似度)
        2. Sparse 检索：获取 (文档, BM25分数)
        3. 分数归一化：分别归一化到 [0,1]
        4. 加权融合：按 alpha/beta 权重计算最终分数
        5. 重排序：按融合分数降序排列
        
        Args:
            query: 查询字符串
            
        Returns:
            List[Document]: 检索结果
        """
        # 1. Dense 检索（带分数）
        # similarity_search_with_score 返回 [(Document, distance)]
        # distance 是余弦距离，需要转换为相似度：similarity = 1 - distance
        dense_with_distance = self.vector_store.similarity_search_with_score(
            query, k=self.top_k * 2
        ) #输出类型为 List[Tuple[Document, float]]
        dense_results = [
            (doc, 1.0 - score)  # 转换为相似度（越高越好）
            for doc, score in dense_with_distance
        ]
        
        # 2. Sparse 检索（BM25 分数）
        sparse_results = self.bm25_retriever.retrieve(query, top_k=self.top_k * 2)
        
        # 3. 融合（归一化 + 加权 + 重排序）
        merged_results = self._fuse_results(dense_results, sparse_results)
        
        return merged_results


def get_hybrid_retriever(
    vector_store: Chroma,
    documents: List[Document],
    top_k: Optional[int] = None,
) -> HybridRetriever:
    """
    获取混合检索器实例
    
    权重从配置读取，默认：
    - alpha (Dense): 0.7
    - beta (Sparse): 0.3
    
    Args:
        vector_store: Chroma 向量存储实例
        documents: 所有文档（用于构建 BM25 索引）
        top_k: 返回结果数量
        
    Returns:
        HybridRetriever: 混合检索器实例
    """
    k = top_k or settings.top_k
    return HybridRetriever(
        vector_store=vector_store,
        documents=documents,
        top_k=k,
        alpha=settings.hybrid_dense_weight,
        beta=settings.hybrid_sparse_weight,
    )
