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
