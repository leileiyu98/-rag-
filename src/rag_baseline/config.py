"""配置管理模块 - 使用 pydantic-settings 从环境变量加载配置"""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    应用程序配置类
    
    自动从 .env 文件和环境变量加载配置
    使用 pydantic 进行类型验证
    """

    model_config = SettingsConfigDict(
        env_file=".env",              # 从 .env 文件加载配置
        env_file_encoding="utf-8",    # 文件编码
        extra="ignore",               # 忽略未定义的配置项
    )

    # ==================== DashScope API 配置 ====================
    # 阿里百炼平台的 API 密钥和基础 URL
    dashscope_api_key: Optional[str] = None  # API 密钥，从 .env 文件读取
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"  # API 基础 URL

    # ==================== 模型配置 ====================
    llm_model: str = "qwen-plus"                    # 大语言模型名称
    embedding_model: str = "text-embedding-v4"      # 嵌入模型名称

    # ==================== Chroma 向量数据库配置 ====================
    chroma_persist_dir: str = "./chroma_db"         # 向量数据库持久化目录
    chroma_collection: str = "rag_baseline"         # 集合（表）名称

    # ==================== 文本切分配置 ====================
    chunk_size: int = 800      # 每个文本块的最大字符数
    chunk_overlap: int = 120   # 相邻文本块之间的重叠字符数

    # ==================== 检索配置 ====================
    top_k: int = 4                      # 检索时返回的最相似文档数量
    retrieval_mode: str = "similarity"  # 检索模式：similarity（默认）或 mmr
    mmr_fetch_k: int = 20               # MMR 候选池大小（从多少个候选中选择）
    mmr_lambda_mult: float = 0.5        # MMR 多样性权重（0-1，越大多样性越强）
    
    # ==================== 查询改写配置 ====================
    enable_query_rewrite: bool = False  # 是否启用查询改写（检索前用 LLM 优化查询）
    
    # ==================== 混合检索配置 ====================
    enable_hybrid_retrieval: bool = False  # 是否启用混合检索（Dense + Sparse）
    hybrid_dense_weight: float = 0.7       # Dense 检索权重（默认 0.7，向量语义匹配更重要）
    hybrid_sparse_weight: float = 0.3      # Sparse 检索权重（默认 0.3，关键词匹配辅助）


@lru_cache
def get_settings() -> Settings:
    """
    获取配置实例（带缓存）
    
    使用 lru_cache 装饰器确保配置只被加载一次，提高性能
    
    Returns:
        Settings: 配置实例
    """
    return Settings()


# 全局配置实例（延迟加载）
# 其他模块通过 from rag_baseline.config import settings 导入使用
settings = get_settings()
