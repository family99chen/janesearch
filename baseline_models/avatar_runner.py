# baseline_models/avatar_runner.py
from typing import List
from dspy.predict.avatar import Tool, Avatar
import asyncio

# 复用你现有的三个检索函数
from baseline_models.bm25 import retrieve_bm25
from baseline_models.cos import retrieve_cos
from baseline_models.hybrid import retrieve_hybrid

def _rows_to_text(rows: List[dict], top_k: int) -> str:
    # 将检索结果 top_k 条的 text 拼成一个上下文字符串
    texts: List[str] = []
    for r in (rows or [])[:top_k]:
        txt = r.get("text") or r.get("content") or ""
        if isinstance(txt, str) and txt:
            texts.append(txt)
    return "\n\n".join(texts)

def tool_bm25(query: str, top_k: int = 5, collection: str = "default") -> str:
    rows = asyncio.run(retrieve_bm25(query, top_k=top_k, collection=collection))
    return _rows_to_text(rows, top_k)

def tool_cos(query: str, top_k: int = 5, collection: str = "default") -> str:
    rows = asyncio.run(retrieve_cos(query, top_k=top_k, collection=collection))
    return _rows_to_text(rows, top_k)

def tool_hybrid(query: str, top_k: int = 5, collection: str = "default") -> str:
    rows = asyncio.run(retrieve_hybrid(query, top_k=top_k, collection=collection))
    return _rows_to_text(rows, top_k)

def build_avatar(mode: str = "all") -> Avatar:
    tools = []
    if mode in ("all", "bm25"):
        tools.append(Tool(tool=tool_bm25, name="BM25", desc="关键词精确匹配，适合字段明确的事实检索。"))
    if mode in ("all", "cos"):
        tools.append(Tool(tool=tool_cos, name="DENSE", desc="语义相似检索，适合表述差异较大时。"))
    if mode in ("all", "hybrid"):
        tools.append(Tool(tool=tool_hybrid, name="HYBRID", desc="BM25+向量混合，稳健覆盖。"))
    # 任务签名：输入 question，输出 answer
    return Avatar(tools=tools, signature="question->answer", verbose=True)

def run_avatar(question: str, *, mode: str = "all", top_k: int = 5, collection: str = "default") -> str:
    # 可在问题中嵌入 top_k/collection 的约束提示；或把这些参数绑定在 Tool 的默认值上
    agent = build_avatar(mode=mode)
    # 直接把 question 作为输入，工具被代理在思考-行动中多轮调用
    return agent(question)