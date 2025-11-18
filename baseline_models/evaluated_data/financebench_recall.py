import asyncio
import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


try:
    from jane_augment_model.logger import get_logger
    from baseline_models.pipeline import run_baseline_pipeline
except Exception:
    import sys
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.logger import get_logger  # type: ignore
    from baseline_models.pipeline import run_baseline_pipeline  # type: ignore


LOGGER = get_logger("baseline_financebench_recall")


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


def _norm_text(s: str) -> str:
    return " ".join((s or "").replace("\n", " ").split()).lower()


def _extract_target_text(example: Dict[str, Any]) -> str:
    ev = example.get("evidence") or []
    parts: List[str] = []
    if isinstance(ev, list):
        for item in ev:
            if not isinstance(item, dict):
                continue
            txt = item.get("evidence_text_full_page") or item.get("evidence_text") or ""
            if isinstance(txt, str) and txt.strip():
                parts.append(txt)
    if not parts:
        # 回退：使用 justification
        j = example.get("justification") or ""
        if isinstance(j, str):
            parts.append(j)
    return "\n\n".join(parts)


async def _retrieve_only(
    query: str,
    *,
    retriever: str,
    top_k: int,
    collection: str,
    timeout: float,
) -> List[dict]:
    try:
        out = await run_baseline_pipeline(
            query,
            retriever=retriever,
            top_k=top_k,
            collection=collection,
            timeout=timeout,
            return_texts=True,
        )
        # 期望 out 为 [{text, source_doc_id}, ...]
        items: List[dict] = []
        for it in out:
            if isinstance(it, dict) and (it.get("text") or "").strip():
                items.append({
                    "text": it.get("text"),
                    "source_doc_id": it.get("source_doc_id") or "",
                })
        return items
    except Exception as e:
        LOGGER.error("检索失败 err=%s", repr(e))
        return []


async def retrieve_predictions(
    items: Sequence[Dict[str, Any]],
    *,
    retriever: str,
    concurrency: int,
    top_k: int,
    collection: str,
    timeout: float,
) -> List[List[dict]]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _task(obj: Dict[str, Any]) -> List[dict]:
        q = str(obj.get("question") or obj.get("query") or "").strip()
        if not q:
            return []
        async with sem:
            return await _retrieve_only(
                q,
                retriever=retriever,
                top_k=top_k,
                collection=collection,
                timeout=timeout,
            )

    tasks = [asyncio.create_task(_task(o)) for o in items]
    return await asyncio.gather(*tasks)


def _append_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False))
            f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline Recall Evaluate FinanceBench (retrieve-only)")
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parents[2] / "financebench" / "financebench_train_clean_nl.jsonl"))
    parser.add_argument("--output_report", default=str(Path(__file__).with_name("baseline_financebench_recall_report.jsonl")))
    parser.add_argument("--output_summary", default=str(Path(__file__).with_name("baseline_financebench_recall_summary.json")))
    parser.add_argument("--retriever", default="cos", choices=["cos", "bm25", "hybrid"])
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--collection", default="default")
    parser.add_argument("--timeout", type=float, default=30.0)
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
    # 收集每个 query 的检索 chunk id（source_doc_id）列表，供 summary 写出
    retrieved_ids_by_query: List[Dict[str, Any]] = []
    # 覆盖率（宏平均）：收集每条 query 的 coverage = matched/retrieved，再取平均
    per_query_coverages: List[float] = []
    # 覆盖率（语料级/全局）：不去重与去重
    total_retrieved_docs = 0
    total_matched_docs = 0
    unique_retrieved_ids = set()
    unique_matched_ids = set()

    for bidx, s in enumerate(range(0, total, eval_bs), 1):
        e = min(total, s + eval_bs)
        batch_items = items[s:e]

        LOGGER.info(
            "[recall] 开始批次 %d/%d：范围=[%d,%d) 并发=%d top_k=%d retriever=%s collection=%s",
            bidx,
            num_batches,
            s,
            e,
            args.concurrency,
            args.top_k,
            args.retriever,
            args.collection,
        )

        batch_results: List[List[str]] = asyncio.run(
            retrieve_predictions(
                batch_items,
                retriever=args.retriever,
                concurrency=args.concurrency,
                top_k=args.top_k,
                collection=args.collection,
                timeout=args.timeout,
            )
        )

        # 评估该批次召回
        rows: List[Dict[str, Any]] = []
        for obj, retrieved in zip(batch_items, batch_results):
            qid = str(obj.get("financebench_id") or obj.get("id") or "")
            q = str(obj.get("question") or obj.get("query") or "")
            # 基于 source_doc_id 的召回
            matched_indices_by_id: List[int] = []
            retrieved_ids: List[str] = []
            for i, it in enumerate(retrieved):
                sid = (it.get("source_doc_id") or "") if isinstance(it, dict) else ""
                if sid:
                    retrieved_ids.append(str(sid))
                if sid and sid == qid:
                    matched_indices_by_id.append(i)

            success = 1 if matched_indices_by_id else 0
            hit += success
            processed += 1
            # 该条 query 的不去重覆盖率
            _den = float(len(retrieved))
            _num = float(len(matched_indices_by_id))
            cov = (_num / _den) if _den > 0 else 0.0
            per_query_coverages.append(cov)
            # 全局不去重统计
            total_retrieved_docs += len(retrieved)
            total_matched_docs += len(matched_indices_by_id)
            # 全局去重统计（按 source_doc_id 去重）
            for _sid in retrieved_ids:
                if isinstance(_sid, str) and _sid:
                    unique_retrieved_ids.add(_sid)
            if success:
                # 命中时将该 query id 也计入 matched 集合（一个 query 只需记一次）
                unique_matched_ids.add(qid)

            rows.append(
                {
                    "financebench_id": qid,
                    "question": q,
                    "retrieved_count": len(retrieved),
                    "matched_count_by_id": len(matched_indices_by_id),
                    "matched_indices_by_id": matched_indices_by_id,
                    "success": success,
                }
            )
            # 记录到汇总详情
            retrieved_ids_by_query.append(
                {
                    "financebench_id": qid,
                    "retrieved_ids": retrieved_ids,
                    "matched_indices_by_id": matched_indices_by_id,
                    "clue_coverage_per_query": cov,
                    "success": success,
                }
            )

        _append_jsonl(out_report, rows)
        LOGGER.info("[recall] 批次 %d/%d 完成：累计 %d/%d，召回率=%.4f", bidx, num_batches, processed, total, (hit / processed) if processed else 0.0)

    recall = (hit / processed) if processed else 0.0
    # 覆盖率（宏平均）：对每条 query 的覆盖率取平均
    clue_coverage = (sum(per_query_coverages) / len(per_query_coverages)) if per_query_coverages else 0.0
    # 覆盖率（语料级/全局）：不去重与去重
    clue_coverage_corpus = (total_matched_docs / total_retrieved_docs) if total_retrieved_docs > 0 else 0.0
    denom_dedup = len(unique_retrieved_ids)
    clue_coverage_dedup_corpus = (len(unique_matched_ids) / denom_dedup) if denom_dedup > 0 else 0.0
    duration_ms = int((time.monotonic() - start_all) * 1000)
    out_summary.write_text(
        json.dumps(
            {
                "total": processed,
                "hit": hit,
                "recall": recall,
                "clue_coverage": clue_coverage,
                # 追加语料级（全局）覆盖率：不去重/去重
                "clue_coverage_corpus": clue_coverage_corpus,
                "clue_coverage_dedup_corpus": clue_coverage_dedup_corpus,
                "duration_ms": duration_ms,
                "top_k": args.top_k,
                "retriever": args.retriever,
                "collection": args.collection,
                "retrieved_ids_by_query": retrieved_ids_by_query,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    LOGGER.info("[recall] 汇总写出：%s", str(out_summary))


if __name__ == "__main__":
    main()


