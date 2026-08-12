from typing import List
from langchain_core.embeddings import Embeddings
import dashscope
from dashscope import TextEmbedding


class QwenDashScopeEmbeddings(Embeddings):
    """基于阿里云 DashScope 的 Qwen Embedding 封装"""

    def __init__(self, api_key: str, model: str = "text-embedding-v4"):
        self.api_key = api_key
        self.model = model
        dashscope.api_key = api_key

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量将文档转为向量"""
        resp = TextEmbedding.call(
            model=self.model,
            input=texts
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Embedding API 调用失败: {resp.message}")
        return [item["embedding"] for item in resp.output["embeddings"]]

    def embed_query(self, text: str) -> List[float]:
        """将单个查询转为向量"""
        resp = TextEmbedding.call(
            model=self.model,
            input=[text]
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Embedding API 调用失败: {resp.message}")
        return resp.output["embeddings"][0]["embedding"]