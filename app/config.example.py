"""
配置模板：复制一份改名为 config.py，把 API_KEY 换成自己的即可。
（config.py 已被 .gitignore 排除，真实密钥不会进仓库）
"""

import os

# ===== 模型 =====
API_KEY = os.getenv("RAG_API_KEY", "在这里填你的 API Key")
BASE_URL = os.getenv("RAG_BASE_URL", "https://api.deepseek.com/v1")
MODEL_NAME = os.getenv("RAG_MODEL_NAME", "deepseek-flash")

# ===== 向量库 =====
CHROMA_DIR = os.getenv("RAG_CHROMA_DIR", "./data/chroma_db")

# ===== 检索参数 =====
TOP_K = 3                # 每次取最相关的几段
CACHE_ENABLED = True     # 开启问答缓存，省重复调用模型

# 相关度门槛（余弦相似度，0~1）：检索到的最相关片段低于它，就直接回答"资料里没有"，
# 不把不相关内容丢给大模型，避免硬编答案。中文向量模型经验值 0.30~0.45。
SIM_THRESHOLD = float(os.getenv("RAG_SIM_THRESHOLD", "0.35"))

# 多轮对话：每次最多带最近几轮问答进 prompt
MAX_HISTORY_TURNS = int(os.getenv("RAG_MAX_HISTORY_TURNS", "3"))

# ===== 向量化（embedding）=====
# auto   ：有本地模型目录或镜像能连上就用真模型，连不上自动降级为内置离线算法
# local  ：强制用本地中文 embedding 模型（首次需联网下载）
# offline：强制用内置离线算法（不联网、秒启动，语义精度略低）
EMBEDDING_MODE = os.getenv("RAG_EMBEDDING_MODE", "auto")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "shibing624/text2vec-base-chinese")
EMBEDDING_LOCAL_DIR = os.getenv("RAG_EMBEDDING_DIR", "./models/text2vec-base-chinese")
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
