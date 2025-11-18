import asyncio
import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


try:
    from jane_augment_model.logger import get_logger
    from baseline_models.ReAct import run_react
except Exception:
    import sys
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.logger import get_logger  # type: ignore
    from baseline_models.ReAct import run_react  # type: ignore
    # 兜底导入 metrics
    try:
        from baseline_models.DeepSieve.utils.metrics import evaluate_all_metrics  # type: ignore
    except Exception:
        evaluate_all_metrics = None  # type: ignore
else:
    try:
        from baseline_models.DeepSieve.utils.metrics import evaluate_all_metrics  # type: ignore
    except Exception:
        evaluate_all_metrics = None  # type: ignore

# Align semantic similarity with JaneSearch (BGE embeddings cosine)
def _semantic_sim_bge(prediction: str, ground_truth: str) -> float:
    try:
        from jane_augment_model.embedding import embed_texts  # type: ignore
    except Exception:
        try:
            import sys  # type: ignore
            ROOT = Path(__file__).resolve().parents[2]
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from jane_augment_model.embedding import embed_texts  # type: ignore
        except Exception:
            return 0.0
    try:
        import numpy as np  # type: ignore
    except Exception:
        return 0.0
    try:
        vecs = embed_texts([prediction or "", ground_truth or ""])
        v_pred = np.array(vecs[0], dtype=float)
        v_gold = np.array(vecs[1], dtype=float)
        if v_pred.shape != v_gold.shape or v_pred.size == 0:
            return 0.0
        sim = float((v_pred * v_gold).sum())
        # If not normalized, fall back to explicit cosine
        if not (-1.0 <= sim <= 1.0):
            denom = float(np.linalg.norm(v_pred) * np.linalg.norm(v_gold)) or 1.0
            sim = float(v_pred.dot(v_gold) / denom)
        return sim
    except Exception:
        return 0.0


LOGGER = get_logger("react_financebench_recall")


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


async def retrieve_predictions(
    items: Sequence[Dict[str, Any]],
    *,
    collection: str,
    search_mode: str,
    concurrency: int,
    top_k_search: int,
    top_k_lookup: int,
    timeout: float,
) -> List[Dict[str, Any]]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _task(obj: Dict[str, Any]) -> Dict[str, Any]:
        q = str(obj.get("question") or obj.get("query") or "").strip()
        qid = str(obj.get("financebench_id") or obj.get("id") or "").strip()
        if not q:
            return {"financebench_id": qid, "retrieved": []}
        async with sem:
            last_err = None
            for attempt in range(3):
                try:
                    res = await run_react(
                        q,
                        collection=collection,
                        search_mode=search_mode,
                        top_k_search=top_k_search,
                        top_k_lookup=top_k_lookup,
                        max_steps=6,
                        temperature=0.0,
                        timeout=timeout,
                    )
                    return {
                        "financebench_id": qid,
                        "retrieved": res.get("retrieved") or [],
                        "answer": res.get("answer") or "",
                    }
                except Exception as e:
                    last_err = e
                    try:
                        await asyncio.sleep(0.2 * (attempt + 1))
                    except Exception:
                        pass
            LOGGER.error("ReAct 重试失败：%s", repr(last_err))
            return {"financebench_id": qid, "retrieved": [], "answer": ""}

    tasks = [asyncio.create_task(_task(o)) for o in items]
    return await asyncio.gather(*tasks)


def _append_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False))
            f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="ReAct Recall Evaluate FinanceBench (retrieve-only, per-query macro coverages)")
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parents[2] / "financebench" / "financebench_train_clean_nl.jsonl"))
    parser.add_argument("--output_report", default=str(Path(__file__).with_name("react_financebench_recall_report.jsonl")))
    parser.add_argument("--output_summary", default=str(Path(__file__).with_name("react_financebench_recall_summary.json")))

    parser.add_argument("--collection", default="default")
    parser.add_argument("--search_mode", default="bm25", choices=["bm25", "cos", "hybrid"])
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--top_k_search", type=int, default=5)
    parser.add_argument("--top_k_lookup", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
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
            j = example.get("justification") or ""
            if isinstance(j, str):
                parts.append(j)
        return "\n\n".join(parts)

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

    # 宏平均覆盖率（不去重/去重）
    per_query_cov: List[float] = []
    per_query_cov_dedup: List[float] = []
    # 答案质量指标（宏平均）- 与 JaneSearch 对齐
    sum_p = 0.0
    sum_r = 0.0
    sum_f = 0.0
    sum_rougeL = 0.0
    all_meteor: List[float] = []
    all_bleu: List[float] = []
    all_sem: List[float] = []

    # 详情写出
    retrieved_ids_by_query: List[Dict[str, Any]] = []

    for bidx, s in enumerate(range(0, total, eval_bs), 1):
        e = min(total, s + eval_bs)
        batch_items = items[s:e]

        LOGGER.info(
            "[react-recall] 开始批次 %d/%d：范围=[%d,%d) 并发=%d top_k_search=%d top_k_lookup=%d mode=%s collection=%s",
            bidx,
            num_batches,
            s,
            e,
            args.concurrency,
            args.top_k_search,
            args.top_k_lookup,
            args.search_mode,
            args.collection,
        )

        batch_results = asyncio.run(
            retrieve_predictions(
                batch_items,
                collection=args.collection,
                search_mode=args.search_mode,
                concurrency=args.concurrency,
                top_k_search=args.top_k_search,
                top_k_lookup=args.top_k_lookup,
                timeout=args.timeout,
            )
        )

        # 先计算该批次的答案质量指标（与 JaneSearch 对齐的批处理方式）
        batch_refs: List[str] = []
        batch_qids: List[str] = []
        batch_answers: List[str] = []
        for obj, rec in zip(batch_items, batch_results):
            batch_qids.append(str(obj.get("financebench_id") or obj.get("id") or "").strip())
            # gold
            batch_refs.append(_extract_target_text(obj))
            batch_answers.append(str(rec.get("answer") or ""))

        # 批量指标计算
        try:
            from jane_retrieve_model.evaluated_data.financebench import (  # type: ignore
                _compute_rouge_l_batch,
                _compute_meteor_batch,
                _compute_bleu_batch,
                _compute_semantic_sim_batch,
                compute_bertscore_multi_gpu,
            )
        except Exception:
            pass
        rougeL_batch = _compute_rouge_l_batch(batch_refs, batch_answers)
        bert_scores_batch = compute_bertscore_multi_gpu(
            batch_answers,
            batch_refs,
            num_gpus=1,
            model_type="roberta-large",
            lang="en",
            batch_size=32,
        )
        meteor_batch = _compute_meteor_batch(batch_refs, batch_answers)
        bleu_batch = _compute_bleu_batch(batch_refs, batch_answers)
        semantic_batch = _compute_semantic_sim_batch(batch_refs, batch_answers)

        rows: List[Dict[str, Any]] = []
        for obj, rec in zip(batch_items, batch_results):
            qid = str(obj.get("financebench_id") or obj.get("id") or "").strip()
            q = str(obj.get("question") or obj.get("query") or "").strip()
            gold = _extract_target_text(obj)

            retrieved = rec.get("retrieved") or []
            answer = rec.get("answer") or ""
            # 构造 id 与 chunk_id 列表
            retrieved_ids: List[str] = []
            retrieved_chunk_ids: List[str] = []
            for it in retrieved:
                sid = (it.get("source_doc_id") or "").strip() if isinstance(it, dict) else ""
                cid = (it.get("chunk_id") or "").strip() if isinstance(it, dict) else ""
                if sid:
                    retrieved_ids.append(sid)
                if cid:
                    retrieved_chunk_ids.append(cid)

            # 基于 doc id 的命中
            matched_idx: List[int] = []
            for i, sid in enumerate(retrieved_ids):
                if sid and sid == qid:
                    matched_idx.append(i)

            success = 1 if matched_idx else 0
            hit += success
            processed += 1

            # 不去重覆盖率
            den_nd = float(len(retrieved_ids))
            num_nd = float(len(matched_idx))
            cov_nd = (num_nd / den_nd) if den_nd > 0 else 0.0
            per_query_cov.append(cov_nd)

            # 去重覆盖率（按 chunk_id 去重）
            retrieved_chunk_ids_dedup = sorted(list(set([c for c in retrieved_chunk_ids if c])))
            # 命中的 chunk（与 doc id 命中的位置索引一致时才计入）
            matched_chunk_ids = []
            for i in matched_idx:
                if 0 <= i < len(retrieved_chunk_ids):
                    cid = retrieved_chunk_ids[i]
                    if cid:
                        matched_chunk_ids.append(cid)
            matched_chunk_ids_dedup = sorted(list(set([c for c in matched_chunk_ids if c])))
            den_dd = float(len(retrieved_chunk_ids_dedup))
            num_dd = float(len(matched_chunk_ids_dedup))
            cov_dd = (num_dd / den_dd) if den_dd > 0 else 0.0
            per_query_cov_dedup.append(cov_dd)

            # 从批量结果中取该条指标
            idx_local = batch_qids.index(qid) if qid in batch_qids else -1
            if idx_local >= 0:
                p, r, f = bert_scores_batch[idx_local]
                rougeL_val = float(rougeL_batch[idx_local])
                meteor_val = float(meteor_batch[idx_local])
                bleu_val = float(bleu_batch[idx_local])
                sem_val = float(semantic_batch[idx_local])
            else:
                p = r = f = 0.0
                rougeL_val = meteor_val = bleu_val = sem_val = 0.0
            # 累加用于宏平均
            sum_p += p
            sum_r += r
            sum_f += f
            sum_rougeL += rougeL_val
            all_meteor.append(meteor_val)
            all_bleu.append(bleu_val)
            all_sem.append(sem_val)

            rows.append(
                {
                    "financebench_id": qid,
                    "question": q,
                    "answer": answer,
                    "retrieved_count": len(retrieved_ids),
                    "matched_count_by_id": len(matched_idx),
                    "matched_indices_by_id": matched_idx,
                    "clue_coverage": cov_nd,
                    "clue_coverage_dedup": cov_dd,
                    "bertscore": {"precision": p, "recall": r, "f1": f},
                    "rougeL_f1": rougeL_val,
                    "meteor": meteor_val,
                    "bleu": bleu_val,
                    "semantic_sim": sem_val,
                    "success": success,
                }
            )
            retrieved_ids_by_query.append(
                {
                    "financebench_id": qid,
                    "retrieved_ids": retrieved_ids,
                    "retrieved_chunk_ids": retrieved_chunk_ids,
                    "retrieved_chunk_ids_dedup": retrieved_chunk_ids_dedup,
                    "matched_indices_by_id": matched_idx,
                    "matched_chunk_ids_by_id": matched_chunk_ids,
                    "matched_chunk_ids_dedup_by_id": matched_chunk_ids_dedup,
                    "clue_coverage_per_query": cov_nd,
                    "clue_coverage_dedup_per_query": cov_dd,
                    "success": success,
                }
            )

        _append_jsonl(out_report, rows)
        LOGGER.info("[react-recall] 批次 %d/%d 完成：累计 %d/%d，召回率=%.4f", bidx, num_batches, processed, total, (hit / processed) if processed else 0.0)

    recall = (hit / processed) if processed else 0.0
    # 宏平均覆盖率
    clue_coverage = (sum(per_query_cov) / len(per_query_cov)) if per_query_cov else 0.0
    clue_coverage_dedup = (sum(per_query_cov_dedup) / len(per_query_cov_dedup)) if per_query_cov_dedup else 0.0
    # 答案宏平均（与 JaneSearch 对齐）
    avg_p = (sum_p / processed) if processed else 0.0
    avg_r = (sum_r / processed) if processed else 0.0
    avg_f = (sum_f / processed) if processed else 0.0
    avg_rougeL = (sum_rougeL / processed) if processed else 0.0
    avg_meteor = (sum(all_meteor) / len(all_meteor)) if all_meteor else 0.0
    avg_bleu = (sum(all_bleu) / len(all_bleu)) if all_bleu else 0.0
    avg_sem_sim = (sum(all_sem) / len(all_sem)) if all_sem else 0.0

    duration_ms = int((time.monotonic() - start_all) * 1000)
    out_summary.write_text(
        json.dumps(
            {
                "total": processed,
                "hit": hit,
                "recall": recall,
                "clue_coverage": clue_coverage,
                "clue_coverage_dedup": clue_coverage_dedup,
                "avg_bertscore_precision": avg_p,
                "avg_bertscore_recall": avg_r,
                "avg_bertscore_f1": avg_f,
                "avg_rougeL_f1": avg_rougeL,
                "avg_meteor": avg_meteor,
                "avg_bleu": avg_bleu,
                "avg_semantic_sim": avg_sem_sim,
                "duration_ms": duration_ms,
                "collection": args.collection,
                "search_mode": args.search_mode,
                "top_k_search": args.top_k_search,
                "top_k_lookup": args.top_k_lookup,
                "retrieved_ids_by_query": retrieved_ids_by_query,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    LOGGER.info("[react-recall] 汇总写出：%s", str(out_summary))


if __name__ == "__main__":
    main()


