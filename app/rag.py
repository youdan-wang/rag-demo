"""
RAG 核心逻辑：文档入库、检索、带资料问答

改动说明（在原工程基础上做了兼容性修复 + 两项功能增强）：
1. langchain 新版已拆包，切分器改从 langchain_text_splitters 导入；
2. DocxLoader 在 langchain_community 里不存在，改用 Docx2txtLoader；
3. embedding 支持三级降级：本地模型目录 -> 镜像下载 -> 内置离线算法，
   保证没网也能把整套流程跑通；
4. 按 embedding 方式分开建 collection，避免不同向量维度冲突；
5. 【新增】检索相关度门槛：最相关片段都低于阈值时，不调用大模型，
   直接回答"资料里没有"，避免硬编（幻觉）；
6. 【新增】流式输出：答案逐字返回，首字延迟从数秒降到 1 秒内。
"""

import hashlib
import math
import re
from typing import Dict, Iterator, List

from openai import OpenAI

from app import config
from langchain_chroma import Chroma

# ===== 大模型客户端（兼容 OpenAI 协议的接口都能接）=====
client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)


# ===== 向量化方案 A：内置离线算法（无需联网）=====
class OfflineHashEmbeddings:
    """纯本地的字符 n-gram 哈希向量。

    原理：把中文句子切成单字和相邻字组合，按稳定哈希散到固定维度里，
    再做 L2 归一化，用余弦相似度检索。不联网、不装模型、秒启动，
    中文短文本检索够用，适合兜底；追求语义精度可换 text2vec / bge 真模型。
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> List[str]:
        text = re.sub(r"\s+", "", text or "")
        chars = list(text)
        tokens = list(chars)
        tokens += [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
        tokens += [chars[i] + chars[i + 1] + chars[i + 2] for i in range(len(chars) - 2)]
        return tokens

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for tok in self._tokens(text):
            h = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "big") % self.dim
            sign = 1.0 if h[4] % 2 == 0 else -1.0
            weight = 1.0 + 0.5 * (len(tok) - 1)  # 词越长信息量越大，给点权重
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    # 兼容 langchain Embeddings 接口
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


# ===== 向量化方案 B：真模型（本地目录或镜像）=====
def _build_embeddings():
    """按配置选 embedding，返回 (embedding对象, 标签)"""
    mode = config.EMBEDDING_MODE.lower()

    def _hf(local_only: bool):
        import os

        os.environ.setdefault("HF_ENDPOINT", config.HF_ENDPOINT)
        if local_only:
            # 用本地模型目录时彻底断网加载，避免每次启动都去镜像查版本被限流
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from langchain_huggingface import HuggingFaceEmbeddings

        target = config.EMBEDDING_LOCAL_DIR if local_only else config.EMBEDDING_MODEL
        return HuggingFaceEmbeddings(
            model_name=target,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    if mode == "offline":
        return OfflineHashEmbeddings(), "offline"

    # 有本地模型目录就直接用，省掉下载
    try:
        import os

        if os.path.isdir(config.EMBEDDING_LOCAL_DIR) and os.listdir(config.EMBEDDING_LOCAL_DIR):
            return _hf(local_only=True), "hf-local"
    except Exception:
        pass

    if mode == "local":
        return _hf(local_only=False), "hf"

    # auto：先试镜像下载，失败自动降级
    try:
        return _hf(local_only=False), "hf"
    except Exception as e:  # noqa: BLE001
        print(f"[RAG] 中文 embedding 模型加载失败，改用内置离线算法：{e}")
        return OfflineHashEmbeddings(), "offline"


embedding, EMBEDDING_TAG = _build_embeddings()

# ===== 向量库 =====
vector_db = Chroma(
    collection_name=f"kb_{EMBEDDING_TAG}",
    persist_directory=config.CHROMA_DIR,
    embedding_function=embedding,
)

# 简单内存缓存：相同问题不重复调模型
_answer_cache: Dict[str, Dict] = {}

SYSTEM_PROMPT = "你是严谨的企业知识库助手，回答需基于给定资料。"

USER_PROMPT_TMPL = (
    "你是企业知识库助手。请严格根据下面提供的资料回答问题；"
    '资料中没有依据的内容，直接回答"根据现有资料无法回答"，不要编造。\n'
    "{history_block}"
    "资料：\n{context}\n\n"
    "问题：{question}"
)

# 多轮对话：只带最近几轮，太长会稀释资料、也浪费 token
MAX_HISTORY_TURNS = int(config.MAX_HISTORY_TURNS)


def _norm_history(history) -> List[Dict]:
    """把前端传来的历史规整成 [{"role":"user"/"assistant","content":...}]，只留最近几轮"""
    if not history:
        return []
    cleaned = []
    for turn in history:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", "")).lower()
        content = str(turn.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content})
    return cleaned[-MAX_HISTORY_TURNS * 2 :]


def _retrieval_query(question: str, history: List[Dict]) -> str:
    """检索用的查询词。

    追问经常只说半句（“那第二种呢”），单拿这半句去检索基本抓不到东西。
    做法：把上一轮用户的问题拼在前面一起检索，指代就有上下文了。
    拼起来的串只用于检索，不用于生成，不会污染答案。
    """
    if not history:
        return question
    last_user = ""
    for turn in reversed(history):
        if turn["role"] == "user":
            last_user = turn["content"]
            break
    if not last_user or last_user in question:
        return question
    return f"{last_user} {question}"


def _history_block(history: List[Dict]) -> str:
    """把历史拼成 prompt 里的一段；只在有历史时出现"""
    if not history:
        return ""
    lines = ["历史对话（仅用于理解指代关系，其中的数字和结论不作为回答依据）："]
    for turn in history:
        who = "用户" if turn["role"] == "user" else "助手"
        text = re.sub(r"\s+", " ", turn["content"]).strip()
        if len(text) > 200:
            text = text[:200] + "…"
        lines.append(f"{who}：{text}")
    return "\n".join(lines) + "\n\n"


def _split_text(text: str) -> List[str]:
    """文本切分：按段落和长度切，保留少量重叠"""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=180,
        chunk_overlap=30,
        separators=["\n\n", "\n", "。", "；", " ", ""],
    )
    return [c for c in splitter.split_text(text) if c.strip()]


def add_document(file_path: str, source_name: str) -> int:
    """读取文档（TXT/PDF/Word），切分后写入向量库，返回入库片段数"""
    from langchain_community.document_loaders import (
        Docx2txtLoader,
        PyPDFLoader,
        TextLoader,
    )

    lower = file_path.lower()
    if lower.endswith(".pdf"):
        docs = PyPDFLoader(file_path).load()
    elif lower.endswith(".docx"):
        docs = Docx2txtLoader(file_path).load()
    else:
        docs = TextLoader(file_path, encoding="utf-8").load()

    text = "\n".join([d.page_content for d in docs])
    chunks = _split_text(text)
    if not chunks:
        return 0

    metadatas = [{"source": source_name} for _ in chunks]
    # 同一份文档重复上传时，先删掉旧片段，避免知识库里堆重复内容
    try:
        vector_db._collection.delete(where={"source": source_name})
    except Exception:
        pass
    vector_db.add_texts(chunks, metadatas=metadatas)
    return len(chunks)


def _threshold() -> float:
    """当前相关度门槛。离线哈希向量整体分数偏低，门槛相应下调。"""
    t = float(config.SIM_THRESHOLD)
    if EMBEDDING_TAG == "offline":
        t = min(t, 0.15)
    return t


def _dot(a: List[float], b: List[float]) -> float:
    """归一化向量的点积即余弦相似度（-1 ~ 1，越高越相关）"""
    return sum(x * y for x, y in zip(a, b))


def _retrieve(question: str) -> List[Dict]:
    """检索最相关片段，返回内容 + 来源 + 相关度分数（已按分数降序）"""
    results = vector_db.similarity_search(question, k=config.TOP_K)
    if not results:
        return []

    # 自己算一遍余弦相似度：不依赖向量库的距离换算，分数含义统一、可解释
    qv = embedding.embed_query(question)
    dvs = embedding.embed_documents([r.page_content for r in results])
    hits = []
    for r, dv in zip(results, dvs):
        hits.append(
            {
                "content": r.page_content,
                "source": r.metadata.get("source", "未知"),
                "score": round(_dot(qv, dv), 4),
            }
        )
    hits.sort(key=lambda x: -x["score"])
    return hits


def _no_answer(top_score: float, threshold: float) -> Dict:
    """资料不足时的标准回复：不调模型，直接说没有"""
    return {
        "answer": (
            "知识库里没有找到足够相关的内容，所以我不能凭猜测回答。\n"
            f"（最相关片段的相似度 {top_score:.2f}，低于阈值 {threshold:.2f}）\n"
            "你可以：换个说法再问，或者先上传相关资料。"
        ),
        "sources": [],
        "cache_hit": False,
        "grounded": False,
        "top_score": top_score,
        "threshold": float(threshold),
    }


def _prepare(question: str, history=None):
    """公共前置逻辑：校验 Key -> 查缓存 -> 检索 -> 判定是否有依据

    返回 (结果字典, None) 表示可以直接返回；
    返回 (None, 上下文数据) 表示需要继续调用大模型。
    """
    if not config.API_KEY or config.API_KEY == "你的API_KEY":
        raise RuntimeError(
            "还没有填写大模型 API_KEY。打开 app/config.py 填 API_KEY / BASE_URL / MODEL_NAME，"
            "或设置环境变量 RAG_API_KEY、RAG_BASE_URL、RAG_MODEL_NAME 后重启服务。"
        )

    hist = _norm_history(history)

    # 缓存键要带上历史：同一个问题在不同上下文里答案可能不同，不能共用缓存
    seed = "\n".join([f"{t['role']}:{t['content']}" for t in hist] + [question.strip()])
    cache_key = hashlib.md5(seed.encode()).hexdigest()
    if config.CACHE_ENABLED and cache_key in _answer_cache:
        return {**_answer_cache[cache_key], "cache_hit": True}, None

    relevant = _retrieve(_retrieval_query(question, hist))
    if not relevant:
        return {
            "answer": "知识库里还没有内容，请先上传文档。",
            "sources": [],
            "cache_hit": False,
            "grounded": False,
            "top_score": 0.0,
            "threshold": _threshold(),
        }, None

    threshold = _threshold()
    kept = [r for r in relevant if r["score"] >= threshold]
    top_score = relevant[0]["score"]
    if not kept:
        # 关键一步：检索不到就到此为止，不把不相关内容喂给模型
        return _no_answer(top_score, threshold), None

    context = "\n".join(f"[来源 {r['source']}] {r['content']}" for r in kept)
    return None, {
        "cache_key": cache_key,
        "sources": kept,
        "top_score": top_score,
        "threshold": threshold,
        "prompt": USER_PROMPT_TMPL.format(
            history_block=_history_block(hist), context=context, question=question
        ),
    }


def ask(question: str, history=None) -> Dict:
    """根据知识库问答（一次性返回），返回答案和引用来源"""
    early, ctx = _prepare(question, history)
    if early is not None:
        return early

    resp = client.chat.completions.create(
        model=config.MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ctx["prompt"]},
        ],
        temperature=0.2,
    )
    result = {
        "answer": resp.choices[0].message.content,
        "sources": ctx["sources"],
        "cache_hit": False,
        "grounded": True,
        "top_score": ctx["top_score"],
        "threshold": ctx["threshold"],
    }
    if config.CACHE_ENABLED:
        _answer_cache[ctx["cache_key"]] = result
    return result


def ask_stream(question: str, history=None) -> Iterator[Dict]:
    """根据知识库问答（流式），逐段吐出事件：

    {"type":"meta", "sources":[...], "threshold":0.35, "top_score":0.62}
    {"type":"delta","text":"..."}
    {"type":"done", "answer":"完整答案", "cache_hit":false, "grounded":true}
    """
    early, ctx = _prepare(question, history)
    if early is not None:
        yield {"type": "meta", "sources": [], "threshold": early.get("threshold", 0.0),
               "top_score": early.get("top_score", 0.0), "grounded": False}
        yield {"type": "delta", "text": early["answer"]}
        yield {"type": "done", "answer": early["answer"], "sources": [],
               "cache_hit": early.get("cache_hit", False), "grounded": False}
        return

    yield {
        "type": "meta",
        "sources": ctx["sources"],
        "threshold": ctx["threshold"],
        "top_score": ctx["top_score"],
        "grounded": True,
    }

    parts: List[str] = []
    try:
        stream = client.chat.completions.create(
            model=config.MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ctx["prompt"]},
            ],
            temperature=0.2,
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            piece = chunk.choices[0].delta.content
            if piece:
                parts.append(piece)
                yield {"type": "delta", "text": piece}
    except Exception as e:  # noqa: BLE001
        # 服务端不支持流式时退回一次性请求，保证功能不中断
        if not parts:
            resp = client.chat.completions.create(
                model=config.MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ctx["prompt"]},
                ],
                temperature=0.2,
            )
            text = resp.choices[0].message.content or ""
            parts.append(text)
            yield {"type": "delta", "text": text}
        else:
            yield {"type": "error", "message": f"流式中断：{e}"}

    answer = "".join(parts)
    result = {
        "answer": answer,
        "sources": ctx["sources"],
        "cache_hit": False,
        "grounded": True,
        "top_score": ctx["top_score"],
        "threshold": ctx["threshold"],
    }
    if config.CACHE_ENABLED:
        _answer_cache[ctx["cache_key"]] = result
    yield {"type": "done", **result}
