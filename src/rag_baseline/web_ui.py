"""Gradio 网页界面模块 - 提供 RAG 系统的 Web 交互界面"""

import os
import shutil
import socket
from pathlib import Path
from typing import List, Tuple

import gradio as gr
from langchain_core.documents import Document

from rag_baseline.config import settings
from rag_baseline.embedding import get_embeddings
from rag_baseline.loader import load_documents
from rag_baseline.chunking import split_documents
from rag_baseline.store import get_vector_store, add_documents, reset_collection
from rag_baseline.qa import ask_question

# 延迟导入 evaluator，避免启动时初始化
_evaluator = None

def get_evaluator():
    global _evaluator
    if _evaluator is None:
        from rag_baseline import evaluator as _evaluator
    return _evaluator


DATA_DIR = Path("./data")
SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf")


def get_vector_store_stats() -> str:
    """获取向量数据库统计信息"""
    try:
        embeddings = get_embeddings()
        vector_store = get_vector_store(embeddings)
        count = vector_store._collection.count()
        return f"当前向量库中共有 {count} 个文本块"
    except Exception as e:
        return f"获取统计信息失败: {e}"


def list_uploaded_files() -> List[str]:
    """列出已上传的文件"""
    if not DATA_DIR.exists():
        return []
    files = []
    for ext in SUPPORTED_EXTENSIONS:
        files.extend(DATA_DIR.glob(f"**/*{ext}"))
    return [str(f.relative_to(DATA_DIR)) for f in files]


def upload_files(files: List[str]) -> Tuple[str, str]:
    """
    上传文件到数据目录
    
    Args:
        files: 上传的文件路径列表
        
    Returns:
        (状态消息, 文件列表更新)
    """
    if not files:
        return "没有选择文件", "\n".join(list_uploaded_files())
    
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    uploaded_count = 0
    
    for file_path in files:
        src = Path(file_path)
        if src.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        dst = DATA_DIR / src.name
        try:
            shutil.copy2(src, dst)
            uploaded_count += 1
        except Exception as e:
            return f"上传失败: {e}", "\n".join(list_uploaded_files())
    
    msg = f"成功上传 {uploaded_count} 个文件"
    return msg, "\n".join(list_uploaded_files())


def ingest_documents() -> str:
    """
    将文档导入向量数据库
    
    Returns:
        处理结果消息
    """
    if not DATA_DIR.exists():
        return "错误: 数据目录不存在，请先上传文件"
    
    try:
        # 加载文档
        documents = load_documents(DATA_DIR)
        if not documents:
            return "警告: 数据目录中没有找到支持的文档"
        
        doc_count = len(documents)
        
        # 切分文档
        chunks = split_documents(documents)
        chunk_count = len(chunks)
        
        # 存储到向量数据库
        embeddings = get_embeddings()
        vector_store = get_vector_store(embeddings)
        add_documents(vector_store, chunks)
        
        return f"文档入库完成！\n加载了 {doc_count} 个文档，生成 {chunk_count} 个文本块"
    except Exception as e:
        return f"处理失败: {e}"


def clear_data() -> Tuple[str, str]:
    """
    清空所有数据（文件和向量库）
    
    Returns:
        (状态消息, 文件列表更新)
    """
    try:
        # 清空向量库
        reset_collection()
        
        # 删除数据目录中的文件
        if DATA_DIR.exists():
            for file_path in DATA_DIR.iterdir():
                if file_path.is_file():
                    file_path.unlink()
                elif file_path.is_dir():
                    shutil.rmtree(file_path)
        
        return "已清空所有数据", ""
    except Exception as e:
        return f"清空失败: {e}", "\n".join(list_uploaded_files())


def respond(message: str, chat_history: list) -> tuple:
    """
    处理用户消息并返回回答
    
    Args:
        message: 用户输入的消息
        chat_history: 聊天历史记录
        
    Returns:
        (清空输入框, 更新后的聊天记录, 引用来源, 状态信息)
    """
    if not message.strip():
        return "", chat_history, "请输入问题", get_vector_store_stats()
    
    try:
        # 调用 RAG 问答
        result = ask_question(message)
        answer = result["answer"]
        
        # 格式化引用来源
        sources = []
        for i, doc in enumerate(result["context"], 1):
            source = doc.metadata.get("source", "未知来源")
            content = doc.page_content[:200].replace("\n", " ")
            sources.append(f"[{i}] 来源: {source}\n{content}...")
        sources_text = "\n\n".join(sources) if sources else "无引用来源"
        
        # 更新聊天记录 - 使用正确的格式
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": answer})
        
        return "", chat_history, sources_text, get_vector_store_stats()
    except Exception as e:
        error_msg = f"回答问题时出错: {e}"
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": error_msg})
        return "", chat_history, error_msg, get_vector_store_stats()


def create_ui() -> gr.Blocks:
    """创建 Gradio 界面"""
    
    with gr.Blocks(title="RAG 智能问答系统") as demo:
        gr.Markdown("# 🤖 RAG 智能问答系统")
        gr.Markdown("基于 LangChain + DashScope 的检索增强生成系统")
        
        with gr.Tabs():
            # ========== 问答页面 ==========
            with gr.TabItem("💬 智能问答"):
                gr.Markdown("### 与文档进行对话")
                
                # 使用 State 存储聊天记录
                chat_state = gr.State([])
                
                with gr.Row():
                    with gr.Column(scale=2):
                        # 聊天显示区域
                        chatbot = gr.Chatbot(
                            label="对话历史",
                            height=400,
                        )
                        
                        with gr.Row():
                            msg_input = gr.Textbox(
                                label="输入问题",
                                placeholder="请输入您的问题...",
                                lines=2,
                                scale=4,
                            )
                            submit_btn = gr.Button("发送", variant="primary", scale=1)
                        
                        with gr.Row():
                            clear_btn = gr.Button("清空对话")
                    
                    with gr.Column(scale=1):
                        sources_output = gr.Textbox(
                            label="引用来源",
                            lines=15,
                            interactive=False,
                            value="发送消息后将显示引用来源",
                        )
                        stats_text = gr.Textbox(
                            label="向量库状态",
                            value=get_vector_store_stats(),
                            interactive=False,
                        )
                        refresh_btn = gr.Button("刷新状态")
                
                # 绑定事件
                submit_btn.click(
                    fn=respond,
                    inputs=[msg_input, chat_state],
                    outputs=[msg_input, chatbot, sources_output, stats_text],
                )
                
                msg_input.submit(
                    fn=respond,
                    inputs=[msg_input, chat_state],
                    outputs=[msg_input, chatbot, sources_output, stats_text],
                )
                
                clear_btn.click(
                    fn=lambda: ([], [], "已清空", get_vector_store_stats()),
                    outputs=[chatbot, chat_state, sources_output, stats_text],
                )
                
                refresh_btn.click(
                    fn=get_vector_store_stats,
                    outputs=stats_text,
                )
            
            # ========== 文档管理页面 ==========
            with gr.TabItem("📁 文档管理"):
                gr.Markdown("### 上传和管理文档")
                
                with gr.Row():
                    with gr.Column():
                        file_upload = gr.File(
                            label="上传文档",
                            file_count="multiple",
                            file_types=[".txt", ".md", ".pdf"],
                        )
                        upload_btn = gr.Button("上传文件", variant="primary")
                        upload_status = gr.Textbox(label="上传状态", interactive=False)
                    
                    with gr.Column():
                        file_list = gr.Textbox(
                            label="已上传文件",
                            value="\n".join(list_uploaded_files()),
                            lines=10,
                            interactive=False,
                        )
                
                with gr.Row():
                    ingest_btn = gr.Button("🚀 导入向量数据库", variant="primary")
                    clear_data_btn = gr.Button("🗑️ 清空所有数据", variant="stop")
                
                ingest_status = gr.Textbox(label="处理状态", interactive=False)
                
                # 事件绑定
                upload_btn.click(
                    upload_files,
                    inputs=file_upload,
                    outputs=[upload_status, file_list],
                )
                
                ingest_btn.click(
                    ingest_documents,
                    outputs=ingest_status,
                )
                
                clear_data_btn.click(
                    clear_data,
                    outputs=[ingest_status, file_list],
                )
            
            # ========== 评估页面 ==========
            with gr.TabItem("📊 系统评估"):
                gr.Markdown("### RAG 系统性能评估 (基于 RAGAS)")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### 评估数据集")
                        eval_file = gr.File(
                            label="上传评估数据集 (JSON/JSONL)",
                            file_types=[".json", ".jsonl"],
                        )
                        with gr.Row():
                            load_sample_btn = gr.Button("生成示例数据集")
                            run_eval_btn = gr.Button("🚀 运行评估", variant="primary")
                    
                    with gr.Column():
                        gr.Markdown("#### 评估指标说明")
                        gr.Markdown("""
- **Faithfulness**: 忠实度 - 答案是否基于检索到的上下文
- **Answer Relevancy**: 答案相关性 - 答案是否与问题相关  
- **Context Relevancy**: 上下文相关性 - 检索到的文档是否与问题相关
- **Context Precision**: 上下文精确率 - 检索结果中相关文档的比例
- **Context Recall**: 上下文召回率 - 相关文档被检索到的比例
                        """)
                
                eval_status = gr.Textbox(label="评估状态", interactive=False)
                
                with gr.Row():
                    eval_result = gr.Textbox(
                        label="评估结果",
                        lines=20,
                        interactive=False,
                    )
                    eval_details = gr.JSON(
                        label="详细数据",
                    )
                
                def on_generate_sample():
                    """生成示例数据集"""
                    try:
                        ev = get_evaluator()
                        file_path = ev.generate_sample_dataset("./eval_data_sample.json")
                        return f"示例数据集已生成: {file_path}"
                    except Exception as e:
                        return f"生成失败: {e}"
                
                def on_run_eval(file_obj):
                    """运行评估"""
                    if file_obj is None:
                        # 如果没有上传文件，使用示例数据集
                        sample_path = Path("./eval_data_sample.json")
                        if not sample_path.exists():
                            ev = get_evaluator()
                            ev.generate_sample_dataset("./eval_data_sample.json")
                        eval_file_path = "./eval_data_sample.json"
                    else:
                        eval_file_path = file_obj.name if hasattr(file_obj, 'name') else str(file_obj)
                    
                    try:
                        ev = get_evaluator()
                        result = ev.evaluate_from_file(eval_file_path)
                        formatted = ev.format_eval_result(result)
                        return formatted, result, "评估完成"
                    except Exception as e:
                        return f"评估失败: {e}", {}, f"错误: {e}"
                
                load_sample_btn.click(
                    on_generate_sample,
                    outputs=eval_status,
                )
                
                run_eval_btn.click(
                    on_run_eval,
                    inputs=eval_file,
                    outputs=[eval_result, eval_details, eval_status],
                )
            
            # ========== 配置页面 ==========
            with gr.TabItem("⚙️ 系统配置"):
                gr.Markdown("### 当前配置信息")
                
                config_info = f"""
**模型配置:**
- LLM 模型: {settings.llm_model}
- 嵌入模型: {settings.embedding_model}

**检索配置:**
- 检索数量 (top_k): {settings.top_k}
- 检索模式: {settings.retrieval_mode}
- 混合检索: {'启用' if settings.enable_hybrid_retrieval else '禁用'}

**文本切分配置:**
- 块大小: {settings.chunk_size}
- 重叠大小: {settings.chunk_overlap}

**查询改写:**
- 状态: {'启用' if settings.enable_query_rewrite else '禁用'}
                """
                
                gr.Markdown(config_info)
                
                gr.Markdown("""
---
**提示:** 如需修改配置，请编辑项目根目录下的 `.env` 文件，然后重启应用。
                """)
        
        gr.Markdown("---")
        gr.Markdown("📝 Powered by LangChain + DashScope + Gradio")
    
    return demo


def find_free_port(start_port=7860, max_port=7870):
    """查找可用端口"""
    for port in range(start_port, max_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 7860


def main():
    """启动 Gradio 应用"""
    port = find_free_port()
    print(f"启动服务器，端口: {port}")
    demo = create_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
    )


if __name__ == "__main__":
    main()
