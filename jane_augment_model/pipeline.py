import asyncio
import os
from pathlib import Path
import json
import uuid
from typing import List, Optional, Sequence, Tuple, Dict, Any

import numpy as np
from pathlib import Path

try:
    from jane_augment_model.logger import get_logger
    from jane_augment_model.mastertags import generate_tags as generate_master_tags, DEFAULT_DEBUG_TEXT
    from jane_augment_model.chunking import chunk_text, chunk_text_by_rule
    from jane_augment_model.paragraphtags import generate_paragraph_tags
    from jane_augment_model.embedding import embed_texts
    from jane_augment_model.milvusclient import AsyncMilvusClient
except Exception:
    try:
        from .logger import get_logger
        from .mastertags import generate_tags as generate_master_tags, DEFAULT_DEBUG_TEXT
        from .chunking import chunk_text, chunk_text_by_rule
        from .paragraphtags import generate_paragraph_tags
        from .embedding import embed_texts
        from .milvusclient import AsyncMilvusClient
    except Exception:
        # fallback when running as a plain script in the same directory
        from logger import get_logger
        from mastertags import generate_tags as generate_master_tags, DEFAULT_DEBUG_TEXT
        from chunking import chunk_text, chunk_text_by_rule
        from paragraphtags import generate_paragraph_tags
        from embedding import embed_texts
        from milvusclient import AsyncMilvusClient


LOGGER = get_logger("pipeline")
def _load_chunking_config() -> bool:
    """返回是否启用规则切块（仅由配置控制）。"""
    use_rule = False
    try:
        cfg_path = Path(__file__).with_name("config.yaml")
        if cfg_path.exists():
            try:
                import yaml  # type: ignore
                data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                if isinstance(data, dict):
                    v = data.get("use_rule_chunking")
                    if isinstance(v, bool):
                        use_rule = v
            except Exception:
                # 行级兜底解析
                for line in cfg_path.read_text(encoding="utf-8").splitlines():
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    k = k.strip()
                    vv = v.strip().strip('"').strip("'")
                    if k == "use_rule_chunking":
                        use_rule = vv.lower() in {"1", "true", "yes", "on"}
    except Exception:
        pass
    return use_rule



async def _gather_paragraph_tags(chunks: Sequence[str], max_concurrency: int = 8, timeout: float = 30.0) -> List[List[str]]:
    semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))

    async def worker(text: str) -> List[str]:
        async with semaphore:
            return await generate_paragraph_tags(text, timeout=timeout)

    tasks = [asyncio.create_task(worker(c)) for c in chunks]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    final: List[List[str]] = []
    for r in results:
        if isinstance(r, Exception):
            final.append([])
        else:
            final.append(r)
    return final


async def _run_embed_texts(texts: Sequence[str]) -> List[List[float]]:
    # 限制并发的 GPU 编码，避免多次并发初始化/显存争用
    # 可通过环境变量 BGE_EMBED_CONCURRENCY 调整（默认 1）
    global _EMBED_SEMAPHORE
    try:
        _EMBED_SEMAPHORE
    except NameError:
        _EMBED_SEMAPHORE = asyncio.Semaphore(max(1, int(os.environ.get("BGE_EMBED_CONCURRENCY", "1"))))
    async with _EMBED_SEMAPHORE:
        # 预热模型，避免并发首次初始化（带多重回退导入）
        try:
            from jane_augment_model.embedding import get_model  # type: ignore
        except Exception:
            try:
                from .embedding import get_model  # type: ignore
            except Exception:  # pragma: no cover
                from embedding import get_model  # type: ignore
        try:
            get_model()
        except Exception:
            pass
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, embed_texts, list(texts))


def _merge_and_deduplicate_tags(*tag_lists: Sequence[str]) -> List[str]:
    merged: List[str] = []
    seen: set = set()
    for tag_list in tag_lists:
        for t in tag_list:
            if not t:
                continue
            s = str(t).strip()
            if not s:
                continue
            if s in seen:
                continue
            seen.add(s)
            merged.append(s)
    return merged


def _average_vectors(vectors: Sequence[Sequence[float]]) -> List[float]:
    if not vectors:
        return []
    arr = np.array(vectors, dtype=float)
    if arr.ndim == 1:
        return arr.tolist()
    centroid = arr.mean(axis=0)
    return centroid.tolist()


async def process_document(
    text: str,
    extra_tags: Optional[Sequence[str]] = None,
    *,
    # 语义切块超参
    buffer_size: int = 1,
    breakpoint_percentile_threshold: int = 95,
    # 其他参数
    max_master_tags: int = 8,
    paragraph_timeout: float = 30.0,
    paragraph_concurrency: int = 8,
    collection_name: str = "default",
    # 源文档追踪
    source_doc_id: Optional[str] = None,
    source_doc_name: Optional[str] = None,
    source_company: Optional[str] = None,
    # 规则切块（覆盖 config）
    rule_chunk_size: Optional[int] = None,
    rule_chunk_overlap: Optional[int] = None,
) -> Dict[str, Any]:
    """处理单个文本：生成全文与段落标签，计算嵌入，并批量写入 Milvus。

    Returns a dict summary: {inserted: int, num_chunks: int}
    """
    extra_tags = list(extra_tags or [])

    # 全文标签
    LOGGER.info("开始处理文档：长度=%d 字符", len(text))
    master_tags = await generate_master_tags(text, max_tags=max_master_tags)
    LOGGER.info("生成全文标签完成：数量=%d，内容=%s", len(master_tags), json.dumps(master_tags, ensure_ascii=False))

    # 切块：优先使用配置/参数指定的规则切块；否则走语义切块
    use_rule_cfg = _load_chunking_config()
    do_rule = bool(use_rule_cfg)
    if do_rule:
        # 规则切块仅由配置开关控制；尺寸/重叠由调用方默认值控制
        size = int(rule_chunk_size) if isinstance(rule_chunk_size, int) else 2000
        ov = int(rule_chunk_overlap) if isinstance(rule_chunk_overlap, int) else 0
        chunks = chunk_text_by_rule(text, chunk_size=size, overlap=ov)
        LOGGER.info("使用规则切块 size=%d overlap=%d（threshold/buffer 参数被忽略）", size, ov)
    else:
        chunks = chunk_text(text, buffer_size=buffer_size, breakpoint_percentile_threshold=breakpoint_percentile_threshold)
    if not chunks:
        chunks = [text]
    LOGGER.info(
        "切块完成：块数=%d",
        len(chunks),
    )

    # 段落标签（并发）
    paragraph_tags_list = await _gather_paragraph_tags(chunks, max_concurrency=paragraph_concurrency, timeout=paragraph_timeout)
    for i, pt in enumerate(paragraph_tags_list):
        LOGGER.info("段落[%d] 初始段落标签=%s", i, json.dumps(pt, ensure_ascii=False))

    # 内容向量（一次性批量）
    content_embeddings = await _run_embed_texts(chunks)
    emb_dim = len(content_embeddings[0]) if content_embeddings else 0
    LOGGER.info("段落文本向量生成完成：条数=%d，维度=%d", len(content_embeddings), emb_dim)

    # 每段计算 tags 合并与 tags embedding 中点
    all_tags_per_chunk: List[List[str]] = []
    tags_centroids: List[List[float]] = []

    for idx, para_tags in enumerate(paragraph_tags_list):
        merged = _merge_and_deduplicate_tags(para_tags, master_tags, extra_tags)
        all_tags_per_chunk.append(merged)
        LOGGER.info("段落[%d] 合并后的最终标签=%s", idx, json.dumps(merged, ensure_ascii=False))
        if merged:
            tag_vecs = await _run_embed_texts(merged)
            centroid = _average_vectors(tag_vecs)
        else:
            centroid = [0.0] * emb_dim if emb_dim > 0 else []
        tags_centroids.append(centroid)

    # 构造元数据并批量写入 Milvus
    metadatas: List[Dict[str, Any]] = []
    for i, chunk in enumerate(chunks):
        metadatas.append({
            "chunk_index": i,
            "chunk_len": len(chunk),
            "total_chunks": len(chunks),
            # 源文档追踪字段（用于后续召回/溯源）
            "source_doc_id": (source_doc_id or ""),
            "source_doc_name": (source_doc_name or ""),
            "source_company": (source_company or ""),
        })

    client = AsyncMilvusClient(dim=emb_dim or 1024, metric_type="L2", default_collection=collection_name)
    LOGGER.info("Milvus 客户端已初始化：collection=%s，维度=%d", collection_name, emb_dim or 1024)

    inserted_ok = await client.insert(
        texts=list(chunks),
        embeddings=np.array(content_embeddings, dtype=float),
        metadatas=metadatas,
        ids=[str(uuid.uuid4()) for _ in chunks],
        tags=all_tags_per_chunk,
        tags_embeddings=np.array(tags_centroids, dtype=float),
        collection_name=collection_name,
    )
    LOGGER.info("Milvus 写入完成：成功=%s，写入条数=%d", bool(inserted_ok), len(chunks))

    return {
        # 若成功，返回切块后文档数量；失败为0
        "inserted": int(bool(inserted_ok)) * len(chunks),
        "num_chunks": len(chunks),
        "num_master_tags": len(master_tags),
    }


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Document processing pipeline: chunk, tag, embed, and insert to Milvus")
    parser.add_argument("text", nargs="?", help="Input text. If omitted, read from stdin or use default debug text")
    parser.add_argument("--tag", action="append", default=[], help="Extra tag; repeatable. Alternatively, use --tags CSV")
    parser.add_argument("--tags", type=str, default="", help="Extra tags as CSV, e.g. finance,earning")
    parser.add_argument("--collection", type=str, default="default", help="Milvus collection name")
    parser.add_argument("--buffer_size", type=int, default=1, help="语义切块 buffer_size")
    parser.add_argument(
        "--threshold", type=int, default=95, help="语义切块 breakpoint_percentile_threshold"
    )
    parser.add_argument("--max_master_tags", type=int, default=8, help="Max master tags")
    parser.add_argument("--concurrency", type=int, default=8, help="Paragraph tag concurrency")
    parser.add_argument("--timeout", type=float, default=30.0, help="Paragraph tag timeout")
    args = parser.parse_args()

    used_fallback_file = False
    if args.text is not None:
        input_text = args.text
    else:
        if sys.stdin.isatty():
            # Prefer test_doc.txt if available, otherwise use DEFAULT_DEBUG_TEXT
            test_path = (Path(__file__).resolve().parent / "test_doc.txt").resolve()
            if test_path.exists():
                input_text = test_path.read_text(encoding="utf-8")
                used_fallback_file = True
            else:
                input_text = DEFAULT_DEBUG_TEXT
        else:
            _stdin = sys.stdin.read()
            if _stdin.strip():
                input_text = _stdin
            else:
                test_path = (Path(__file__).resolve().parent / "test_doc.txt").resolve()
                if test_path.exists():
                    input_text = test_path.read_text(encoding="utf-8")
                    used_fallback_file = True
                else:
                    input_text = DEFAULT_DEBUG_TEXT

    extra_tags: List[str] = list(args.tag or [])
    if args.tags:
        extra_tags.extend([t.strip() for t in args.tags.split(",") if t.strip()])
    # If using fallback test file and user didn't pass any extra tags, default to Adobe
    if used_fallback_file and not extra_tags:
        extra_tags.append("Adobe")

    async def _run() -> None:
        result = await process_document(
            input_text,
            extra_tags,
            buffer_size=args.buffer_size,
            breakpoint_percentile_threshold=args.threshold,
            max_master_tags=args.max_master_tags,
            paragraph_timeout=args.timeout,
            paragraph_concurrency=args.concurrency,
            collection_name=args.collection,
        )
        print(json.dumps(result, ensure_ascii=False))

    asyncio.run(_run())


