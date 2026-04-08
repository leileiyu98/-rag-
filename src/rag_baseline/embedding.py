"""嵌入向量服务模块 - 使用 LangChain 的嵌入模型"""

from langchain_openai import OpenAIEmbeddings

from rag_baseline.config import settings


def get_embeddings():
    """
    获取 LangChain 嵌入模型实例
    
    使用 OpenAIEmbeddings 配合 DashScope 兼容接口
    
    Returns:
        OpenAIEmbeddings: LangChain 嵌入模型实例
    """
    return OpenAIEmbeddings(
        model=settings.embedding_model,           # 嵌入模型名称
        api_key=settings.dashscope_api_key,       # API 密钥
        base_url=settings.dashscope_base_url,     # DashScope 基础 URL
        check_embedding_ctx_length=False,         # 禁用 token 长度检查（DashScope 不支持）
        chunk_size=10,                            # 每次只处理10个文档（避免API限制）
        # 注意：text-embedding-v4 默认输出 1536 维，但可以通过 dimensions 参数调整
    )
