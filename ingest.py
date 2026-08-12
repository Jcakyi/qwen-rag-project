import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma

from config import (
    CHROMA_PERSIST_DIR, COLLECTION_NAME, EMBEDDING_MODEL, DASHSCOPE_API_KEY
)
from utils.embeddings import QwenDashScopeEmbeddings


def ingest_documents():
    # 1. 初始化 Embedding
    embeddings = QwenDashScopeEmbeddings(
        api_key=DASHSCOPE_API_KEY,
        model=EMBEDDING_MODEL
    )

    # 2. 加载文档
    docs_dir = "./data/documents"
    all_docs = []
    for filename in os.listdir(docs_dir):
        if filename.endswith((".txt", ".md")):
            loader = TextLoader(os.path.join(docs_dir, filename), encoding="utf-8")
            all_docs.extend(loader.load())

    if not all_docs:
        print("⚠️ 未找到任何文档，请将知识文件放入 ./data/documents/")
        return

    # 3. 分块
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    chunks = splitter.split_documents(all_docs)
    print(f"✅ 共加载 {len(all_docs)} 个文档，切分为 {len(chunks)} 个文本块")

    # 4. 存入 Chroma
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name=COLLECTION_NAME
    )
    # Chroma 会自动持久化
    print(f"✅ 向量库已保存至: {CHROMA_PERSIST_DIR}")
    print(f"✅ Collection: {COLLECTION_NAME}")


if __name__ == "__main__":
    ingest_documents()