import asyncio
import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


try:
    from jane_augment_model.logger import get_logger
    from jane_augment_model.milvusclient import AsyncMilvusClient
    from jane_augment_model.embedding import get_model
    from jane_retrieve_model.retriever import TwoLevelHybridSearcher, extract_texts_with_ids
    from jane_retrieve_model.queryexpansion import expand_query
except Exception:
    import sys
    # 将仓库根目录加入 sys.path，确保脚本直跑时可用包导入
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.logger import get_logger  # type: ignore
    from jane_augment_model.milvusclient import AsyncMilvusClient  # type: ignore
    from jane_augment_model.embedding import get_model  # type: ignore
    from jane_retrieve_model.retriever import TwoLevelHybridSearcher, extract_texts_with_ids  # type: ignore
    try:
        from jane_retrieve_model.queryexpansion import expand_query  # type: ignore
    except Exception:
        # 兜底同目录导入
        from pathlib import Path as _Path  # type: ignore
        import sys as _Sys  # type: ignore
        _ROOT = _Path(__file__).resolve().parents[1]
        if str(_ROOT) not in _Sys.path:
            _Sys.path.insert(0, str(_ROOT))
        from queryexpansion import expand_query  # type: ignore


LOGGER = get_logger("js_financebench_recall")


def _read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                LOGGER.error("JSONL 第 %d 行解析失败，已跳过", idx)
            if limit is not None and len(rows) >= limit:
                break
    return rows


async def _retrieve_ids_only(searcher: TwoLevelHybridSearcher, query: str, *, top_k: int, collection: str) -> List[dict]:
    rows = await searcher.search(query=query, top_k=top_k, collection_name=collection)
    return extract_texts_with_ids(rows, top_k=top_k)


async def retrieve_predictions(
    items: Sequence[Dict[str, Any]],
    *,
    concurrency: int,
    top_k: int,
    collection: str,
    enable_expansion: bool,
) -> List[List[dict]]:
    client = AsyncMilvusClient()
    embed_model = get_model()
    searcher = TwoLevelHybridSearcher(embed_model, client)

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _task(obj: Dict[str, Any]) -> List[dict]:
        q = str(obj.get("question") or obj.get("query") or "").strip()
        if not q:
            return []
        async with sem:
            if not enable_expansion:
                return await _retrieve_ids_only(searcher, q, top_k=top_k, collection=collection)
            # 开启 expansion：获取子查询并逐个检索，合并为 n*k 文档
            try:
                subqueries = await expand_query(q)
            except Exception:
                subqueries = []
            if not subqueries:
                subqueries = [q]
            merged: List[dict] = []
            for sq in subqueries:
                try:
                    res = await _retrieve_ids_only(searcher, sq, top_k=top_k, collection=collection)
                except Exception:
                    res = []
                if isinstance(res, list):
                    merged.extend([it for it in res if isinstance(it, dict)])
            return merged

    tasks = [asyncio.create_task(_task(o)) for o in items]
    return await asyncio.gather(*tasks)


def _append_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False))
            f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="JaneSearch Recall Evaluate FinanceBench (TwoLevel retriever)")
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parents[2] / "financebench" / "financebench_train_clean_nl.jsonl"))
    parser.add_argument("--output_report", default=str(Path(__file__).with_name("financebench_recall_report.jsonl")))
    parser.add_argument("--output_summary", default=str(Path(__file__).with_name("financebench_recall_summary.json")))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--collection", default="default")
    parser.add_argument("--enable_expansion", action="store_true", help="开启子查询扩展：对每个子查询检索 top_k，合并为 n*k 文档")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    ds_path = Path(args.dataset)
    if not ds_path.exists():
        raise SystemExit(f"数据集不存在: {ds_path}")

    LOGGER.info("读取数据集：%s", str(ds_path))
    items = _read_jsonl(ds_path, limit=(args.limit or None))
    total = len(items)
    LOGGER.info("样本数：%d", total)
    if total == 0:
        raise SystemExit("数据为空，退出")

    out_report = Path(args.output_report)
    out_summary = Path(args.output_summary)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text("", encoding="utf-8")

    eval_bs = max(1, args.eval_batch_size)
    num_batches = (total + eval_bs - 1) // eval_bs
    processed = 0
    hit = 0
    start_all = time.monotonic()
    # 线索覆盖率：匹配上的文档数 / 检索返回的文档总数（跨样本汇总）
    total_retrieved_docs = 0
    total_matched_docs = 0
    # 去重线索覆盖率：基于 chunk 唯一 id（Milvus 的 id 字段）
    unique_retrieved_chunk_ids = set()
    unique_matched_chunk_ids = set()
    # 汇总每个 query 的检索 id 与命中详情（写入 summary）
    retrieved_ids_by_query: List[Dict[str, Any]] = []

    for bidx, s in enumerate(range(0, total, eval_bs), 1):
        e = min(total, s + eval_bs)
        batch_items = items[s:e]

        LOGGER.info(
            "[recall-js] 开始批次 %d/%d：范围=[%d,%d) 并发=%d top_k=%d collection=%s",
            bidx,
            num_batches,
            s,
            e,
            args.concurrency,
            args.top_k,
            args.collection,
        )

        batch_results: List[List[dict]] = asyncio.run(
            retrieve_predictions(
                batch_items,
                concurrency=args.concurrency,
                top_k=args.top_k,
                collection=args.collection,
                enable_expansion=bool(args.enable_expansion),
            )
        )

        rows: List[Dict[str, Any]] = []
        for obj, retrieved in zip(batch_items, batch_results):
            qid = str(obj.get("financebench_id") or obj.get("id") or "")
            q = str(obj.get("question") or obj.get("query") or "")

            matched_idx: List[int] = []
            retrieved_ids: List[str] = []
            retrieved_chunk_ids: List[str] = []
            for i, it in enumerate(retrieved):
                sid = (it.get("source_doc_id") or "") if isinstance(it, dict) else ""
                cid_raw = (it.get("chunk_id") if isinstance(it, dict) else None)
                cid = None
                if cid_raw is not None:
                    try:
                        cid = str(cid_raw)
                    except Exception:
                        cid = None
                if sid:
                    retrieved_ids.append(str(sid))
                if cid:
                    retrieved_chunk_ids.append(cid)
                if sid and (qid in sid or sid in qid):
                    matched_idx.append(i)
            matched_ids = [retrieved_ids[i] for i in matched_idx if 0 <= i < len(retrieved_ids)]
            matched_chunk_ids = [retrieved_chunk_ids[i] for i in matched_idx if 0 <= i < len(retrieved_chunk_ids)]

            # per-query 覆盖率（未去重 / 去重）
            denom_nd = float(len(retrieved)) if len(retrieved) > 0 else 0.0
            clue_cov_nd = (len(matched_idx) / denom_nd) if denom_nd > 0 else 0.0
            retrieved_chunk_ids_dedup = sorted(list(set([c for c in retrieved_chunk_ids if isinstance(c, str) and c])))
            matched_chunk_ids_dedup = sorted(list(set([c for c in matched_chunk_ids if isinstance(c, str) and c])))
            denom_dd = float(len(retrieved_chunk_ids_dedup)) if len(retrieved_chunk_ids_dedup) > 0 else 0.0
            clue_cov_dd = (len(matched_chunk_ids_dedup) / denom_dd) if denom_dd > 0 else 0.0

            success = 1 if matched_idx else 0
            hit += success
            processed += 1
            total_retrieved_docs += len(retrieved)
            total_matched_docs += len(matched_idx)
            # 去重全局集合（基于 chunk_id）
            for cid in retrieved_chunk_ids:
                if isinstance(cid, str) and cid:
                    unique_retrieved_chunk_ids.add(cid)
            for cid in matched_chunk_ids:
                if isinstance(cid, str) and cid:
                    unique_matched_chunk_ids.add(cid)

            rows.append(
                {
                    "financebench_id": qid,
                    "question": q,
                    "retrieved_count": len(retrieved),
                    "matched_count_by_id": len(matched_idx),
                    "matched_indices_by_id": matched_idx,
                    "clue_coverage": clue_cov_nd,
                    "clue_coverage_dedup": clue_cov_dd,
                    "success": success,
                }
            )
            # 记录到 summary 详情
            retrieved_ids_by_query.append(
                {
                    "financebench_id": qid,
                    "retrieved_ids": retrieved_ids,
                    "matched_indices_by_id": matched_idx,
                    "matched_ids_by_id": matched_ids,
                    # 额外记录用于去重 coverage 的 chunk 唯一 id 列表
                    "retrieved_chunk_ids": retrieved_chunk_ids,
                    "retrieved_chunk_ids_dedup": retrieved_chunk_ids_dedup,
                    "matched_chunk_ids_by_id": matched_chunk_ids,
                    "matched_chunk_ids_dedup_by_id": matched_chunk_ids_dedup,
                    "clue_coverage_per_query": clue_cov_nd,
                    "clue_coverage_dedup_per_query": clue_cov_dd,
                    "success": success,
                }
            )

        _append_jsonl(out_report, rows)
        LOGGER.info("[recall-js] 批次 %d/%d 完成：累计 %d/%d，召回率=%.4f", bidx, num_batches, processed, total, (hit / processed) if processed else 0.0)

    recall = (hit / processed) if processed else 0.0
    # 覆盖率（宏平均）：按 query 计算后再平均（不去重与去重）
    macro_nd_vals = [float(rec.get("clue_coverage_per_query") or 0.0) for rec in retrieved_ids_by_query]
    clue_coverage = (sum(macro_nd_vals) / len(macro_nd_vals)) if macro_nd_vals else 0.0
    macro_dd_vals = [float(rec.get("clue_coverage_dedup_per_query") or 0.0) for rec in retrieved_ids_by_query]
    clue_coverage_dedup = (sum(macro_dd_vals) / len(macro_dd_vals)) if macro_dd_vals else 0.0
    # 覆盖率（语料级/全局）：之前的统计口径（不去重与去重）
    clue_coverage_corpus = (total_matched_docs / total_retrieved_docs) if total_retrieved_docs > 0 else 0.0
    denom_dedup = len(unique_retrieved_chunk_ids)
    clue_coverage_dedup_corpus = (len(unique_matched_chunk_ids) / denom_dedup) if denom_dedup > 0 else 0.0
    LOGGER.info(
        "[recall-js] 覆盖率：macro(non-dedup)=%.4f macro(dedup)=%.4f | corpus(non-dedup)=%.4f corpus(dedup)=%.4f",
        clue_coverage,
        clue_coverage_dedup,
        clue_coverage_corpus,
        clue_coverage_dedup_corpus,
    )
    duration_ms = int((time.monotonic() - start_all) * 1000)
    out_summary.write_text(
        json.dumps(
            {
                "total": processed,
                "hit": hit,
                "recall": recall,
                "clue_coverage": clue_coverage,
                "clue_coverage_dedup": clue_coverage_dedup,
                # 追加语料级（全局）覆盖率，恢复之前的口径
                "clue_coverage_corpus": clue_coverage_corpus,
                "clue_coverage_dedup_corpus": clue_coverage_dedup_corpus,
                "duration_ms": duration_ms,
                "top_k": args.top_k,
                "collection": args.collection,
                "unique_retrieved_chunk_ids_count": len(unique_retrieved_chunk_ids),
                "unique_matched_chunk_ids_count": len(unique_matched_chunk_ids),
                "retrieved_ids_by_query": retrieved_ids_by_query,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    LOGGER.info("[recall-js] 汇总写出：%s", str(out_summary))


if __name__ == "__main__":
    main()


