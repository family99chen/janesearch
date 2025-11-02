from pathlib import Path
from typing import List, Any, Dict
import numpy as np


try:
    from jane_augment_model.milvusclient import AsyncMilvusClient
    from jane_augment_model.embedding import embed_text
    from jane_augment_model.logger import get_logger
except Exception:
    # 兜底导入，允许脚本直跑
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.milvusclient import AsyncMilvusClient  # type: ignore
    from jane_augment_model.embedding import embed_text  # type: ignore
    from jane_augment_model.logger import get_logger  # type: ignore


LOGGER = get_logger("baseline_hybrid")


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


async def retrieve_hybrid(
    query: str,
    *,
    top_k: int = 5,
    collection: str = "default",
    sparse_weight: float = 0.5,
    content_weight: float = 0.5,
) -> List[Dict[str, Any]]:
    """混合检索：BM25 + 语义相似度（不使用 tags，设置 tags_weight=0）。返回 text 与 source_doc_id。"""
    client = AsyncMilvusClient()
    q_emb = np.array(embed_text(query), dtype=float)
    rows = await client.hybrid_search(
        query_text=query,
        query_embedding=q_emb,
        tags_query_embedding=None,
        top_k=top_k,
        tags_weight=0.0,
        sparse_weight=sparse_weight,
        content_weight=content_weight,
        collection_name=collection,
    )
    items = _extract_texts_with_ids(rows, top_k=top_k)
    LOGGER.info("hybrid 检索条数=%d (weights sparse=%.2f content=%.2f)", len(items), sparse_weight, content_weight)
    return items


__all__ = ["retrieve_hybrid"]


