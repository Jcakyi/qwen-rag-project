from typing import TypedDict, List
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
import dashscope
from http import HTTPStatus

from config import (
    CHROMA_PERSIST_DIR, COLLECTION_NAME, TOP_K,
    EMBEDDING_MODEL, DASHSCOPE_API_KEY, LLM_MODEL
)
from utils.embeddings import QwenDashScopeEmbeddings


# ===== 1. 定义 State =====
class RAGState(TypedDict):
    question: str
    documents: List[Document]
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
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})


# ===== 3. 定义节点函数 =====
def retrieve(state: RAGState) -> RAGState:
    """检索节点：根据问题从向量库中检索相关文档"""
    docs = retriever.invoke(state["question"])
    return {"documents": docs}


def generate(state: RAGState) -> RAGState:
    """生成节点：基于检索到的文档生成答案"""
    if not state["documents"]:
        return {"answer": "未找到相关知识。"}

    # 构建上下文
    context = "\n\n---\n\n".join([doc.page_content for doc in state["documents"]])

    # 调用 Qwen LLM（通过 DashScope）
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

    # 添加节点
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)

    # 添加边
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


# ===== 5. 运行 =====
if __name__ == "__main__":
    graph = build_graph()

    question = input("请输入您的问题: ")
    result = graph.invoke({"question": question})

    print("\n" + "=" * 50)
    print(f"📝 问题: {question}")
    print(f"📚 检索到 {len(result['documents'])} 个文档片段")
    print(f"💡 答案:\n{result['answer']}")
    print("=" * 50)

    # 打印引用来源
    print("\n📖 引用来源:")
    for i, doc in enumerate(result["documents"], 1):
        print(f"  [{i}] {doc.page_content[:100]}...")