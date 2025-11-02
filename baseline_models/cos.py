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


LOGGER = get_logger("baseline_cos")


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


async def retrieve_cos(
    query: str,
    *,
    top_k: int = 5,
    collection: str = "default",
) -> List[Dict[str, Any]]:
    """使用本地 BGE 计算 query 向量，走 Milvus content（embedding）相似度检索。返回 text 与 source_doc_id。"""
    client = AsyncMilvusClient()
    q_emb = np.array(embed_text(query), dtype=float)
    rows = await client.search(query_embedding=q_emb, top_k=top_k, collection_name=collection)
    items = _extract_texts_with_ids(rows, top_k=top_k)
    LOGGER.info("cos 检索条数=%d", len(items))
    return items


__all__ = ["retrieve_cos"]


