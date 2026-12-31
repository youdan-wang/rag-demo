"""
私有化部署替代示例：用本地 Ollama 跑开源模型，替换 rag.py 里的 OpenAI 客户端。
先安装：pip install ollama
先拉模型：ollama pull qwen2.5:7b

把 rag.py 中调用 client.chat.completions.create 的部分替换为下面写法即可。
"""

import ollama

def ask_local(question: str, context: str) -> str:
    prompt = (
        "你是企业知识库助手，严格根据资料回答，资料没有就说无法回答。\n\n"
        f"资料：\n{context}\n\n问题：{question}"
    )
    resp = ollama.chat(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": prompt}]
    )
    return resp["message"]["content"]
