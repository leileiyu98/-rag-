"""RAG 评估模块 - 使用 RAGAS 框架评估 RAG 系统性能"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    _faithfulness as faithfulness,
    _answer_relevancy as answer_relevancy,
    _context_precision as context_precision,
    _context_recall as context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag_baseline.config import settings
from rag_baseline.qa import ask_question
from rag_baseline.embedding import get_embeddings
from rag_baseline.store import get_vector_store


def get_ragas_llm():
    """获取 RAGAS 使用的 LLM 包装器
    
    优先使用 OpenAI API（如果设置了 OPENAI_API_KEY），
    否则使用 DashScope
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    
    if openai_key:
        # 使用 OpenAI API
        llm = ChatOpenAI(
            model_name="gpt-4o-mini",  # OpenAI 模型
            api_key=openai_key,
            temperature=0.0,
        )
    else:
        # 使用 DashScope
        llm = ChatOpenAI(
            model_name=settings.llm_model,
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            temperature=0.0,
        )
    return LangchainLLMWrapper(llm)


def get_ragas_embeddings():
    """获取 RAGAS 使用的嵌入模型包装器
    
    优先使用 OpenAI API（如果设置了 OPENAI_API_KEY），
    否则使用 DashScope
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    
    if openai_key:
        # 使用 OpenAI 嵌入模型
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=openai_key,
        )
    else:
        # 使用 DashScope
        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
        )
    return LangchainEmbeddingsWrapper(embeddings)


# 默认评估指标 (RAGAS 0.4.x 版本)
DEFAULT_METRICS = [
    faithfulness,        # 忠实度：答案是否基于检索到的上下文
    answer_relevancy,    # 答案相关性：答案是否与问题相关
    context_precision,   # 上下文精确率：检索结果中相关文档的比例
    context_recall,      # 上下文召回率：相关文档被检索到的比例
]


def load_eval_dataset(file_path: str) -> List[Dict[str, Any]]:
    """
    加载评估数据集
    
    支持 JSON 或 JSONL 格式，每条记录包含：
    - question: 问题
    - ground_truth: 标准答案（可选）
    - contexts: 相关文档片段列表（可选，用于计算 context_recall）
    
    Args:
        file_path: 数据集文件路径
        
    Returns:
        评估数据列表
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"评估数据集不存在: {file_path}")
    
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            data = [json.loads(line) for line in f if line.strip()]
        else:
            data = json.load(f)
            if isinstance(data, dict):
                data = data.get("data", [data])
    
    return data


def run_rag_prediction(eval_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    运行 RAG 系统获取预测结果
    
    Args:
        eval_data: 评估数据列表，每条包含 question
        
    Returns:
        包含预测结果的数据列表
    """
    results = []
    
    for item in eval_data:
        question = item["question"]
        
        # 调用 RAG 系统
        rag_result = ask_question(question)
        
        # 提取检索到的上下文
        contexts = [doc.page_content for doc in rag_result["context"]]
        
        results.append({
            "question": question,
            "answer": rag_result["answer"],
            "contexts": contexts,
            "ground_truth": item.get("ground_truth", ""),
        })
    
    return results


def evaluate_rag(
    eval_data: List[Dict[str, Any]],
    metrics: Optional[List] = None,
) -> Dict[str, Any]:
    """
    评估 RAG 系统性能
    
    Args:
        eval_data: 评估数据列表
        metrics: 评估指标列表，默认使用 DEFAULT_METRICS
        
    Returns:
        评估结果字典
    """
    if metrics is None:
        metrics = DEFAULT_METRICS
    
    # 运行 RAG 获取预测结果
    predictions = run_rag_prediction(eval_data)
    
    # 转换为 HuggingFace Dataset 格式
    dataset = Dataset.from_list(predictions)
    
    # 运行 RAGAS 评估
    llm_wrapper = get_ragas_llm()
    embeddings_wrapper = get_ragas_embeddings()
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm_wrapper,
        embeddings=embeddings_wrapper,
    )
    
    # 转换为字典格式 (RAGAS 0.4.x 返回 EvaluationResult 对象)
    # 使用 _repr_dict 获取平均分数
    scores = {}
    if hasattr(result, '_repr_dict'):
        for metric_name, score in result._repr_dict.items():
            # 处理 nan 值
            if score != score:  # nan check
                scores[metric_name] = None
            else:
                scores[metric_name] = round(float(score), 4)
    elif hasattr(result, '_scores_dict'):
        for metric_name, score_list in result._scores_dict.items():
            # 过滤 nan 值并计算平均
            valid_scores = [s for s in score_list if s == s]  # nan check
            if valid_scores:
                scores[metric_name] = round(sum(valid_scores) / len(valid_scores), 4)
            else:
                scores[metric_name] = None
    
    return {
        "scores": scores,
        "predictions": predictions,
        "num_samples": len(eval_data),
    }


def evaluate_from_file(
    file_path: str,
    metrics: Optional[List] = None,
) -> Dict[str, Any]:
    """
    从文件加载数据并评估
    
    Args:
        file_path: 评估数据集文件路径
        metrics: 评估指标列表
        
    Returns:
        评估结果字典
    """
    eval_data = load_eval_dataset(file_path)
    return evaluate_rag(eval_data, metrics)


def generate_sample_dataset(output_path: str = "./eval_data_sample.json") -> str:
    """
    生成示例评估数据集
    
    Args:
        output_path: 输出文件路径
        
    Returns:
        生成的文件路径
    """
    sample_data = [
        {
            "question": "什么是RAG？",
            "ground_truth": "RAG（Retrieval-Augmented Generation，检索增强生成）是一种将检索系统与生成模型结合的技术，通过从外部知识库检索相关信息来增强大语言模型的回答能力。",
            "contexts": [
                "RAG（Retrieval-Augmented Generation）是一种结合了信息检索和文本生成的技术框架。",
                "它通过从外部知识库中检索相关文档，将这些文档作为上下文提供给大语言模型，从而生成更准确、更可靠的回答。"
            ]
        },
        {
            "question": "广东工业大学的校训是什么？",
            "ground_truth": "广东工业大学的校训是'团结、勤奋、求是、创新'。",
        },
        {
            "question": "学生请假需要哪些手续？",
            "ground_truth": "学生请假需要按照学校规定，向所在学院提出申请，经批准后方可离校。具体流程包括填写请假申请表、说明请假原因和期限、获得辅导员或班主任批准等。",
        },
    ]
    
    output_file = Path(output_path)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    
    return str(output_file)


def format_eval_result(result: Dict[str, Any]) -> str:
    """
    格式化评估结果为可读文本
    
    Args:
        result: 评估结果字典
        
    Returns:
        格式化后的文本
    """
    lines = []
    lines.append("=" * 50)
    lines.append("RAG 系统评估报告")
    lines.append("=" * 50)
    lines.append(f"评估样本数: {result['num_samples']}")
    lines.append("")
    
    lines.append("评估指标得分:")
    lines.append("-" * 30)
    for metric, score in result["scores"].items():
        if score is None:
            lines.append(f"  {metric:25s}: N/A")
        else:
            lines.append(f"  {metric:25s}: {score:.4f}")
    
    lines.append("")
    lines.append("=" * 50)
    
    return "\n".join(lines)


if __name__ == "__main__":
    # 生成示例数据集
    sample_file = generate_sample_dataset()
    print(f"示例数据集已生成: {sample_file}")
    
    # 运行评估
    print("\n开始评估...")
    result = evaluate_from_file(sample_file)
    print(format_eval_result(result))
