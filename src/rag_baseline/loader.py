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
