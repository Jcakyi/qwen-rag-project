from typing import TypedDict, List
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
import dashscope
from http import HTTPStatus

from config import (
    CHROMA_PERSIST_DIR, COLLECTION_NAME,
    TOP_K_RECALL, TOP_K_RERANK,
    EMBEDDING_MODEL, DASHSCOPE_API_KEY, LLM_MODEL, RERANK_MODEL
)
from utils.embeddings import QwenDashScopeEmbeddings
from utils.reranker import QwenDashScopeReranker


# ===== 1. 定义 State =====
class RAGState(TypedDict):
    question: str
    documents: List[Document]
    reranked_documents: List[Document]
    answer: str


# ===== 2. 初始化向量库 =====
embeddings = QwenDashScopeEmbeddings(
    api_key=DASHSCOPE_API_KEY,
    model=EMBEDDING_MODEL
)
vectorstore = Chroma(
    persist_directory=CHROMA_PERSIST_DIR,
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RECALL})


# ===== 3. 定义节点函数 =====
def retrieve(state: RAGState) -> RAGState:
    """检索节点：粗召回 top_k_recall 条"""
    docs = retriever.invoke(state["question"])
    return {"documents": docs}


def rerank(state: RAGState) -> RAGState:
    """重排序节点：对召回的文档进行精排"""
    if not state["documents"]:
        return {"reranked_documents": []}

    reranker = QwenDashScopeReranker(
        api_key=DASHSCOPE_API_KEY,
        model=RERANK_MODEL
    )
    reranked = reranker.rerank(
        query=state["question"],
        documents=state["documents"],
        top_n=TOP_K_RERANK
    )
    return {"reranked_documents": reranked}


def generate(state: RAGState) -> RAGState:
    """生成节点：基于重排序后的文档生成答案"""
    docs = state.get("reranked_documents", [])
    if not docs:
        return {"answer": "未找到相关知识。"}

    context = "\n\n---\n\n".join([doc.page_content for doc in docs])

    dashscope.api_key = DASHSCOPE_API_KEY
    messages = [
        {"role": "system", "content": "你是一个专业的问答助手，请基于提供的上下文回答问题。如果上下文中没有相关信息，请明确告知用户。"},
        {"role": "user", "content": f"上下文：\n{context}\n\n问题：{state['question']}"}
    ]

    response = dashscope.Generation.call(
        model=LLM_MODEL,
        messages=messages,
        result_format="message"
    )

    if response.status_code == HTTPStatus.OK:
        answer = response.output.choices[0].message.content
    else:
        answer = f"生成失败: {response.message}"

    return {"answer": answer}


# ===== 4. 构建 LangGraph 工作流 =====
def build_graph():
    workflow = StateGraph(RAGState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("rerank", rerank)
    workflow.add_node("generate", generate)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


# ===== 5. 运行 =====
if __name__ == "__main__":
    graph = build_graph()

    question = input("请输入您的问题: ")
    result = graph.invoke({"question": question})

    print("\n" + "=" * 50)
    print(f"📝 问题: {question}")
    print(f"📚 粗召回 {len(result.get('documents', []))} 个 → 精排保留 {len(result.get('reranked_documents', []))} 个")
    print(f"💡 答案:\n{result['answer']}")
    print("=" * 50)

    print("\n📖 精排后的引用来源:")
    for i, doc in enumerate(result.get("reranked_documents", []), 1):
        print(f"  [{i}] {doc.page_content[:100]}...")