import asyncio
from pathlib import Path
from typing import List, Optional, Any, Dict
import numpy as np


try:
    from jane_augment_model.milvusclient import AsyncMilvusClient
    from jane_augment_model.embedding import embed_text
    from jane_augment_model.logger import get_logger
    from jane_retrieve_model.generator import generate_answer
except Exception:
    # 兜底导入，允许脚本直跑
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.milvusclient import AsyncMilvusClient  # type: ignore
    from jane_augment_model.embedding import embed_text  # type: ignore
    from jane_augment_model.logger import get_logger  # type: ignore
    from jane_retrieve_model.generator import generate_answer  # type: ignore


LOGGER = get_logger("baseline_pipeline")


def _extract_texts_with_ids(rows, top_k: int) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    try:
        rows = list(rows or [])
    except Exception:
        rows = []
    for r in rows[:top_k]:
        text = None
        source_doc_id = None
        if isinstance(r, (list, tuple)):
            text = r[0] if len(r) >= 1 else None
            meta = r[2] if len(r) >= 3 else {}
            if isinstance(meta, dict):
                source_doc_id = meta.get("source_doc_id")
        elif isinstance(r, dict):
            text = r.get("text") or r.get("content")
            meta = r.get("meta") or {}
            if isinstance(meta, dict):
                source_doc_id = meta.get("source_doc_id")
        if isinstance(text, str) and text:
            items.append({"text": text, "source_doc_id": source_doc_id})
    return items


async def _retrieve(
    client: AsyncMilvusClient,
    method: str,
    query: str,
    *,
    top_k: int,
    collection: str,
):
    m = (method or "").lower()
    if m in {"cos", "cosine", "embedding", "vector"}:
        q_emb = np.array(embed_text(query), dtype=float)
        return await client.search(query_embedding=q_emb, top_k=top_k, collection_name=collection)
    if m in {"bm25", "sparse"}:
        return await client.search_sparse_fulltext(query_text=query, top_k=top_k, collection_name=collection)
    if m in {"hybrid", "bm25+cos", "mix", "weighted"}:
        q_emb = np.array(embed_text(query), dtype=float)
        return await client.hybrid_search(
            query_text=query,
            query_embedding=q_emb,
            tags_query_embedding=q_emb,
            top_k=top_k,
            collection_name=collection,
        )
    # 默认回退到向量
    q_emb = np.array(embed_text(query), dtype=float)
    return await client.search(query_embedding=q_emb, top_k=top_k, collection_name=collection)


async def run_baseline_pipeline(
    query: str,
    *,
    retriever: str = "cos",
    top_k: int = 5,
    collection: str = "default",
    timeout: float = 30.0,
    return_texts: bool = False,
) -> "str | list[str]":
    """基线流水线：使用指定检索器检索上下文，拼接后调用统一的 generator。

    - retriever: "cos" | "bm25" | "hybrid"（或其同义写法）
    - 返回：生成的答案字符串
    """
    LOGGER.info("baseline 开始：retriever=%s top_k=%d collection=%s", retriever, top_k, collection)
    client = AsyncMilvusClient()

    rows = await _retrieve(client, retriever, query, top_k=top_k, collection=collection)
    items = _extract_texts_with_ids(rows, top_k=top_k)

    # 仅检索模式：直接返回文本列表（用于召回评测等场景）
    if return_texts:
        return items

    # 聚合上下文
    for idx, it in enumerate(items, 1):
        try:
            preview = (it.get("text") or "").replace("\n", " ")[:100]
        except Exception:
            preview = ""
        LOGGER.info("baseline 检索预览 #%d: %s", idx, preview)
    final_context = "\n\n".join([it.get("text") or "" for it in items])
    LOGGER.info("baseline 上下文条数=%d 长度=%d", len(items), len(final_context))

    # 统一调用 jane 的 generator
    answer = await generate_answer(query, final_context, timeout=timeout)
    LOGGER.info("baseline 生成完成，答案长度：%d", len(answer or ""))
    return answer or ""


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Baseline pipeline: retrieve (cos/bm25/hybrid) -> [texts|generate]")
    parser.add_argument("query", nargs="?", help="input query; omit to use default financebench question")
    parser.add_argument("--retriever", default="cos", choices=["cos", "bm25", "hybrid"])
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--collection", default="default")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retrieve-only", action="store_true", help="only retrieve and output texts (JSON)")
    args = parser.parse_args()

    async def _run():
        q = args.query
        if q is None:
            q = (
                "What is the FY2018 capital expenditure amount (in USD millions) for 3M? "
                "Give a response to the question by relying on the details shown in the cash flow statement."
            )
        out = await run_baseline_pipeline(
            q,
            retriever=args.retriever,
            top_k=args.top_k,
            collection=args.collection,
            timeout=args.timeout,
            return_texts=args.retrieve_only,
        )
        if args.retrieve_only:
            import json as _json
            print(_json.dumps(out, ensure_ascii=False))
        else:
            print(out)

    asyncio.run(_run())


