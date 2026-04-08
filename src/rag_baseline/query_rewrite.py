"""查询改写模块 - 用于检索前优化用户问题

Query Rewrite 的作用：
- 将模糊、简短或口语化的问题改写成更适合向量检索的形式
- 提高检索的相关性和召回率
- 改写后的 query 仅用于检索，不改变原始问题

使用场景：
- 用户问题太简短："奖学金" → "广东工业大学奖学金申请条件和流程是什么？"
- 用户问题口语化："我想知道怎么申请交换生" → "广东工业大学交换生申请流程和要求"
- 用户问题有歧义："毕业要求" → "广东工业大学本科生毕业学分要求和条件"
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag_baseline.config import settings


def get_rewrite_llm():
    """
    获取用于查询改写的 LLM
    
    使用较低 temperature，保证改写结果稳定
    
    Returns:
        ChatOpenAI: LangChain LLM 实例
    """
    return ChatOpenAI(
        model_name=settings.llm_model,
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
        temperature=0.3,  # 较低温度，改写更稳定
    )


def rewrite_query(original_query: str) -> str:
    """
    改写用户查询，生成更适合向量检索的查询语句
    
    改写策略：
    1. 补充上下文信息（如学校名称）
    2. 将口语化表达转为正式书面语
    3. 扩展关键词，提高召回率
    4. 保持原意不变
    
    Args:
        original_query: 用户原始问题
        
    Returns:
        str: 改写后的查询语句，用于向量检索
    """
    # 如果禁用改写，直接返回原查询
    if not settings.enable_query_rewrite:
        return original_query
    
    llm = get_rewrite_llm()
    
    # 改写提示词模板
    rewrite_prompt = """你是一个查询优化专家。请将用户的问题改写成更适合向量数据库检索的形式。

改写要求：
1. 保持原意不变，不要添加原问题中没有的信息
2. 补充必要的上下文（如提到"学校"可补充"广东工业大学"）
3. 使用更正式、更具体的书面语表达
4. 适当扩展关键词，提高检索召回率
5. 如果问题已经很清晰具体，可以不做大幅改动

用户原始问题：{query}

请直接输出改写后的查询语句，不要有任何解释："""

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个专业的查询改写助手。"),
        ("human", rewrite_prompt),
    ])
    
    # 执行改写
    chain = prompt | llm
    result = chain.invoke({"query": original_query})
    
    # 清理结果，去除多余引号和空白
    rewritten = result.content.strip().strip('"').strip("'")
    
    # 如果改写结果为空或出错，回退到原查询
    if not rewritten:
        return original_query
    
    return rewritten
