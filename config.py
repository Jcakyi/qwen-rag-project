import os
from dotenv import load_dotenv

load_dotenv()

# ===== DashScope API 配置（Qwen Embedding & Rerank）=====
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
# Qwen Embedding 模型（通过 DashScope 调用）
EMBEDDING_MODEL = "text-embedding-v4"          # 阿里云百炼的 embedding 模型[reference:0]
# Qwen Rerank 模型
RERANK_MODEL = "qwen3-rerank"                  # 通义千问重排序模型[reference:1]

# ===== Chroma 配置 =====
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "qwen_knowledge"

# ===== 检索配置 =====
# 无 Rerank：直接返回 top_k 条
TOP_K = 4
# 有 Rerank：先召回 top_k_recall 条，再 Rerank 后取 top_k_rerank 条
TOP_K_RECALL = 20      # 粗召回数量[reference:2][reference:3]
TOP_K_RERANK = 4       # 精排后保留数量[reference:4]

# ===== LLM 生成配置 =====
# 使用 Qwen 模型生成答案（通过 DashScope 或本地部署）
LLM_MODEL = "qwen-max"           # 或 "qwen-plus" / "qwen-turbo"