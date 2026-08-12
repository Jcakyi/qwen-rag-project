# utils/reranker.py
from typing import List
from langchain_core.documents import Document
import dashscope
from http import HTTPStatus


class QwenDashScopeReranker:
    """基于阿里云 DashScope 的 Qwen Rerank 模型封装"""

    def __init__(self, api_key: str, model: str = "qwen3-rerank"):
        self.api_key = api_key
        self.model = model
        dashscope.api_key = api_key

    def rerank(self, query: str, documents: List[Document], top_n: int = 4) -> List[Document]:
        if not documents:
            return []

        doc_texts = [doc.page_content for doc in documents]

        # 正确的调用方式是 dashscope.TextReRank.call()
        response = dashscope.TextReRank.call(
            model=self.model,
            query=query,
            documents=doc_texts,
            top_n=top_n
        )

        if response.status_code != HTTPStatus.OK:
            raise RuntimeError(f"Rerank API 调用失败: {response.message}")

        reranked_docs = []
        for result in response.output.results:
            idx = result["index"]
            reranked_docs.append(documents[idx])

        return reranked_docs