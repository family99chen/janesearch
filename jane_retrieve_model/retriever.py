import asyncio
import json
from typing import Any, List
import numpy as np


try:
    from jane_augment_model.milvusclient import AsyncMilvusClient
    from jane_augment_model.embedding import embed_text, embed_texts
    from jane_augment_model.logger import get_logger
except Exception:
    # 脚本直跑回退
    from pathlib import Path
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT / "jane_augment_model") not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.milvusclient import AsyncMilvusClient  # type: ignore
    from jane_augment_model.embedding import embed_text, embed_texts  # type: ignore
    from jane_augment_model.logger import get_logger  # type: ignore


LOGGER = get_logger("retriever")


# 新增：从检索结果中提取 {text, source_doc_id, chunk_id}
def extract_texts_with_ids(rows: Any, top_k: int = 5) -> List[dict]:
    items: List[dict] = []
    try:
        rows = list(rows or [])
    except Exception:
        rows = []
    for r in rows[:top_k]:
        text = None
        source_doc_id = None
        chunk_id = None
        if isinstance(r, (list, tuple)):
            text = r[0] if len(r) >= 1 else None
            meta = r[2] if len(r) >= 3 else {}
            if isinstance(meta, dict):
                source_doc_id = meta.get("source_doc_id")
                chunk_id = meta.get("id")
        elif isinstance(r, dict):
            text = r.get("text") or r.get("content")
            meta = r.get("meta") or {}
            if isinstance(meta, dict):
                source_doc_id = meta.get("source_doc_id")
                chunk_id = meta.get("id")
        if isinstance(text, str) and text:
            # 统一将 chunk_id 转为字符串，便于 JSON 序列化与集合去重
            cid = None
            if chunk_id is not None:
                try:
                    cid = str(chunk_id)
                except Exception:
                    cid = None
            items.append({"text": text, "source_doc_id": source_doc_id or "", "chunk_id": cid})
    return items


class TwoLevelHybridSearcher:
    def __init__(self, embedding_model, db_client: AsyncMilvusClient):
        self.embedding_model = embedding_model
        self.db = db_client

    def _score_from_distance(self, d):
        try:
            val = float(d)
        except Exception:
            return None
        return 1.0 / (1.0 + val)

    def _print_first_level(self, title: str, rows, limit: int = 5, max_text: int = 100):
        try:
            rows = list(rows or [])
        except Exception:
            rows = []
        print(title)
        for i, r in enumerate(rows[:limit], 1):
            if isinstance(r, (list, tuple)):
                text = r[0] if len(r) > 0 else ""
                dist = r[1] if len(r) > 1 else None
                meta = r[2] if len(r) > 2 else {}
            elif isinstance(r, dict):
                text = r.get("text") or r.get("content") or ""
                dist = r.get("distance")
                meta = r.get("meta") or {}
            else:
                text, dist, meta = str(r), None, {}
            score = self._score_from_distance(dist)
            rid = meta.get("id") if isinstance(meta, dict) else None
            if isinstance(text, str) and len(text) > max_text:
                text = text[:max_text]
            dist_str = f"{float(dist):.4f}" if isinstance(dist, (int, float)) else str(dist)
            score_str = f"{float(score):.4f}" if isinstance(score, float) else str(score)
            print(f"[{i}] score={score_str} distance={dist_str} id={rid} text={text}")
            print()

    async def search(
        self,
        query: str,
        top_k: int = 5,
        collection_name: str = "default",
        enable_sparse: bool = True,
    ):
        # 准备向量
        q_emb = self._encode(query)

        # 第一级：粗筛（tags: top_k*3；sparse: 2）
        tags_results = await self.db.search_by_tags_similarity(q_emb, top_k=top_k * 3, collection_name=collection_name)
        sparse_results = []
        if enable_sparse:
            try:
                _sparse_topk = int(top_k * 0.4)
                sparse_results = await self.db.search_sparse_fulltext(query_text=query, top_k=_sparse_topk, collection_name=collection_name)
            except Exception:
                sparse_results = []

        # 打印第一层粗筛数量
        try:
            print(f"[TWO_LEVEL][COARSE] tags={len(tags_results)} sparse={len(sparse_results)}")
        except Exception:
            pass
        LOGGER.info("两级检索粗筛：tags=%d sparse=%d", len(tags_results or []), len(sparse_results or []))

        # 显示第一层实际文档及得分（各最多前5条）
        self._print_first_level("[TWO_LEVEL][COARSE_TAGS]", tags_results, limit=50, max_text=100)
        self._print_first_level("[TWO_LEVEL][COARSE_SPARSE]", sparse_results, limit=5, max_text=100)

        coarse = self._merge_dedupe(tags_results, sparse_results)
        if not coarse:
            return []

        # 提取候选 id 列表
        candidate_ids = []
        for item in coarse:
            meta = item[2] if isinstance(item, (list, tuple)) and len(item) > 2 else {}
            if isinstance(meta, dict):
                cid = meta.get("id")
                if cid:
                    candidate_ids.append(f'"{cid}"')
        if not candidate_ids:
            return coarse[:top_k]

        ids_expr = f"id in [{','.join(candidate_ids)}]" if len(candidate_ids) > 1 else f"id == {candidate_ids[0]}"

        # 第二级：候选集混合细筛（tags/sparse/content权重传入；底层已支持 text 字段）
        refined = await self.db.hybrid_search_with_filter(
            query_text=query,
            query_embedding=q_emb,
            tags_query_embedding=q_emb,
            top_k=min(top_k, len(candidate_ids)),
            tags_weight=0.25,
            sparse_weight=0.5,
            content_weight=0.25,
            collection_name=collection_name,
            expr_filter=ids_expr,
        )
        return refined

    def _merge_dedupe(self, tags_rows, sparse_rows):
        seen = set()
        out = []
        def key_of(r):
            if isinstance(r, (list, tuple)) and r:
                return (r[2] or {}).get("id") if isinstance(r[2], dict) else r[0][:100]
            if isinstance(r, dict):
                meta = r.get("meta") or {}
                return meta.get("id") if isinstance(meta, dict) else (r.get("text") or "")[:100]
            return str(r)[:100]
        for r in (tags_rows or []):
            k = key_of(r)
            if k and k not in seen:
                seen.add(k)
                out.append(r)
        for r in (sparse_rows or []):
            k = key_of(r)
            if k and k not in seen:
                seen.add(k)
                out.append(r)
        return out

    def _encode(self, text: str) -> np.ndarray:
        vec = self.embedding_model.encode(text)
        if isinstance(vec, np.ndarray):
            return vec if vec.ndim == 2 else vec.reshape(1, -1)
        # 兼容 list
        arr = np.array(vec, dtype=float)
        return arr if arr.ndim == 2 else arr.reshape(1, -1)

async def demo(collection: str = "default") -> None:
    client = AsyncMilvusClient()
    query = "JP Morgan report China"
    LOGGER.info("检索测试：query=%s collection=%s", query, collection)

    # 向量准备
    q_emb_list = embed_text(query)  # List[float]
    q_emb = np.array(q_emb_list, dtype=float)

    def to_jsonable(obj: Any) -> Any:
        try:
            json.dumps(obj)
            return obj
        except Exception:
            if isinstance(obj, tuple):
                return [to_jsonable(x) for x in obj]
            if isinstance(obj, list):
                return [to_jsonable(x) for x in obj]
            if isinstance(obj, dict):
                return {k: to_jsonable(v) for k, v in obj.items()}
            try:
                return str(obj)
            except Exception:
                return None

    def format_results(rows: Any, limit: int = 3, max_text: int = 100) -> List[dict]:
        safe_rows: List[Any] = []
        try:
            rows = list(rows or [])
        except Exception:
            rows = []
        for r in rows[:limit]:
            # 期望结构： (text, distance, metadata)
            if isinstance(r, (list, tuple)):
                text = r[0] if len(r) > 0 else ""
                if isinstance(text, str) and len(text) > max_text:
                    text = text[:max_text]
                item = {
                    "text": text,
                    "distance": r[1] if len(r) > 1 else None,
                    "meta": r[2] if len(r) > 2 else None,
                }
                safe_rows.append(to_jsonable(item))
            elif isinstance(r, dict):
                text = r.get("text") or r.get("content") or ""
                if isinstance(text, str) and len(text) > max_text:
                    text = text[:max_text]
                item = dict(r)
                item["text"] = text
                safe_rows.append(to_jsonable(item))
            else:
                safe_rows.append(to_jsonable(r))
        return safe_rows

    def score_from_distance(d: Any) -> Any:
        try:
            val = float(d)
        except Exception:
            return None
        # 通用得分：1/(1+distance)（对 L2 越小越好、BM25 越大越好的情况都单调）
        return 1.0 / (1.0 + val)

    def print_results(title: str, rows: Any, limit: int = 3, max_text: int = 100) -> None:
        items = format_results(rows, limit, max_text)
        print(f"{title}")
        for i, it in enumerate(items, 1):
            dist = it.get("distance")
            score = score_from_distance(dist)
            meta = it.get("meta") or {}
            rid = meta.get("id") if isinstance(meta, dict) else None
            text = it.get("text")
            if isinstance(text, str) and len(text) > max_text:
                text = text[:max_text]
            if isinstance(dist, (int, float)):
                dist_str = f"{dist:.4f}"
            else:
                dist_str = str(dist)
            score_str = f"{score:.4f}" if isinstance(score, float) else str(score)
            print(f"[{i}] score={score_str} distance={dist_str} id={rid} text={text}")
            print()

    # 1) tags 搜索（用 tags_embedding）
    tags_only = await client.search_by_tags_similarity(
        query_embedding=q_emb,
        top_k=5,
        collection_name=collection,
    )
    print_results("[TAGS]", tags_only, 5, 100)

    # 2) sparse 全文搜索（BM25）
    sparse_only = await client.search_sparse_fulltext(
        query_text=query,
        top_k=5,
        collection_name=collection,
    )
    print_results("[SPARSE]", sparse_only, 5, 100)

    # 3) content 语义搜索（embedding）
    content_only = await client.search(
        query_embedding=q_emb,
        top_k=5,
        collection_name=collection,
    )
    print_results("[CONTENT]", content_only, 5, 100)

    # 4) 混合搜索（tags=0.25, sparse=0.5, content=0.25）
    hybrid = await client.hybrid_search(
        query_text=query,
        query_embedding=q_emb,
        tags_query_embedding=q_emb,
        top_k=5,
        collection_name=collection,
    )
    print_results("[HYBRID]", hybrid, 5, 100)

    # 5) 两级混合搜索
    from jane_augment_model.embedding import get_model
    embed_model = get_model()
    searcher = TwoLevelHybridSearcher(embed_model, client)
    two_level = await searcher.search(query=query, top_k=5, collection_name=collection)
    print_results("[TWO_LEVEL]", two_level, 5, 100)


if __name__ == "__main__":
    asyncio.run(demo())


__all__ = ["TwoLevelHybridSearcher", "extract_texts_with_ids", "demo"]


