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

# 直接复用 JaneSearch 的指标实现（BERTScore/ROUGE/BLEU/语义相似度-BGE）
try:
    from jane_retrieve_model.evaluated_data.financebench import (  # type: ignore
        _compute_rouge_l_batch,
        _compute_meteor_batch,
        _compute_bleu_batch,
        _compute_semantic_sim_batch,
        compute_bertscore_multi_gpu,
    )
except Exception:
    def _compute_rouge_l_batch(refs, hyps): return [0.0 for _ in refs]
    def _compute_meteor_batch(refs, hyps): return [0.0 for _ in refs]
    def _compute_bleu_batch(refs, hyps): return [0.0 for _ in refs]
    def _compute_semantic_sim_batch(refs, hyps): return [0.0 for _ in refs]
    def compute_bertscore_multi_gpu(cands, refs, *, num_gpus, model_type, lang, batch_size):
        return [(0.0, 0.0, 0.0) for _ in cands]


LOGGER = get_logger("react_miniwiki_eval")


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


async def retrieve_answers(
    items: Sequence[Dict[str, Any]],
    *,
    collection: str,
    search_mode: str,
    concurrency: int,
    top_k_search: int,
    top_k_lookup: int,
    timeout: float,
) -> List[str]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _task(obj: Dict[str, Any]) -> str:
        q = str(obj.get("question") or obj.get("query") or "").strip()
        if not q:
            return ""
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
                    return str(res.get("answer") or "") if isinstance(res, dict) else str(res or "")
                except Exception as e:
                    last_err = e
                    try:
                        await asyncio.sleep(0.2 * (attempt + 1))
                    except Exception:
                        pass
            LOGGER.error("ReAct 重试失败：%s", repr(last_err))
            return ""

    tasks = [asyncio.create_task(_task(o)) for o in items]
    return await asyncio.gather(*tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="ReAct Evaluate MiniWiki (answer quality metrics only)")
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parents[2] / "miniwiki" / "rag_mini_wikipedia_qa.jsonl"))
    parser.add_argument("--output_report", default=str(Path(__file__).with_name("react_miniwiki_report.jsonl")))
    parser.add_argument("--output_summary", default=str(Path(__file__).with_name("react_miniwiki_summary.json")))

    parser.add_argument("--collection", default="default")
    parser.add_argument("--search_mode", default="bm25", choices=["bm25", "cos", "hybrid"])
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--top_k_search", type=int, default=5)
    parser.add_argument("--top_k_lookup", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0, help="随机采样评测条数，0 表示不采样")
    parser.add_argument("--seed", type=int, default=42, help="采样随机种子")
    args = parser.parse_args()

    ds_path = Path(args.dataset)
    if not ds_path.exists():
        raise SystemExit(f"数据集不存在: {ds_path}")

    LOGGER.info("读取数据集：%s", str(ds_path))
    items = _read_jsonl(ds_path, limit=(args.limit or None))
    total = len(items)
    LOGGER.info("样本数：%d", total)
    # 采样（在 limit 之后执行）
    if args.sample and args.sample > 0 and args.sample < total:
        try:
            import random as _random
            rng = _random.Random(int(args.seed))
            indices = rng.sample(range(total), int(args.sample))
            items = [items[i] for i in indices]
            LOGGER.info("采样：原始=%d -> 采样=%d seed=%d", total, len(items), args.seed)
            total = len(items)
        except Exception:
            LOGGER.error("采样失败，已忽略（将使用完整数据）")
    if total == 0:
        raise SystemExit("数据为空，退出")

    out_report = Path(args.output_report)
    out_summary = Path(args.output_summary)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text("", encoding="utf-8")

    eval_bs = max(1, args.eval_batch_size)
    num_batches = (total + eval_bs - 1) // eval_bs
    start_all = time.monotonic()

    # 答案质量宏平均
    sum_p = 0.0
    sum_r = 0.0
    sum_f = 0.0
    sum_rougeL = 0.0
    all_meteor: List[float] = []
    all_bleu: List[float] = []
    all_sem: List[float] = []

    processed = 0

    for bidx, s in enumerate(range(0, total, eval_bs), 1):
        e = min(total, s + eval_bs)
        batch_items = items[s:e]

        LOGGER.info(
            "[react-miniwiki] 批次 %d/%d：范围=[%d,%d) 并发=%d top_k_search=%d top_k_lookup=%d mode=%s collection=%s",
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

        batch_answers: List[str] = asyncio.run(
            retrieve_answers(
                batch_items,
                collection=args.collection,
                search_mode=args.search_mode,
                concurrency=args.concurrency,
                top_k_search=args.top_k_search,
                top_k_lookup=args.top_k_lookup,
                timeout=args.timeout,
            )
        )

        # 参考答案与字段
        batch_refs: List[str] = []
        batch_qids: List[str] = []
        batch_questions: List[str] = []
        for obj in batch_items:
            batch_qids.append(str(obj.get("id") or obj.get("qid") or ""))
            batch_questions.append(str(obj.get("question") or obj.get("query") or ""))
            batch_refs.append(str(obj.get("answer") or obj.get("gold") or ""))

        # 计算指标
        rougeL_batch = _compute_rouge_l_batch(batch_refs, batch_answers)
        meteor_batch = _compute_meteor_batch(batch_refs, batch_answers)
        bleu_batch = _compute_bleu_batch(batch_refs, batch_answers)
        semantic_batch = _compute_semantic_sim_batch(batch_refs, batch_answers)
        try:
            from bert_score import score as _  # noqa: F401
        except Exception:
            bert_scores_batch = [(0.0, 0.0, 0.0) for _ in batch_answers]
        else:
            bert_scores_batch = compute_bertscore_multi_gpu(
                batch_answers,
                batch_refs,
                num_gpus=1,
                model_type="roberta-large",
                lang="en",
                batch_size=32,
            )

        rows: List[Dict[str, Any]] = []
        for i in range(len(batch_items)):
            p, r, f = bert_scores_batch[i]
            rougeL = float(rougeL_batch[i])
            meteor = float(meteor_batch[i])
            bleu = float(bleu_batch[i])
            sem = float(semantic_batch[i])
            rows.append(
                {
                    "id": batch_qids[i],
                    "question": batch_questions[i],
                    "gold_answer": batch_refs[i],
                    "pred_answer": batch_answers[i],
                    "bertscore": {"precision": p, "recall": r, "f1": f},
                    "rougeL_f1": rougeL,
                    "meteor": meteor,
                    "bleu": bleu,
                    "semantic_sim": sem,
                }
            )
            sum_p += p
            sum_r += r
            sum_f += f
            sum_rougeL += rougeL
            all_meteor.append(meteor)
            all_bleu.append(bleu)
            all_sem.append(sem)
        with out_report.open("a", encoding="utf-8") as f:
            for obj in rows:
                f.write(json.dumps(obj, ensure_ascii=False))
                f.write("\n")

        processed += len(batch_items)
        LOGGER.info(
            "[react-miniwiki] 批次 %d/%d 完成，累计 %d/%d",
            bidx,
            num_batches,
            processed,
            total,
        )

    # 汇总（宏平均）
    avg_p = (sum_p / processed) if processed else 0.0
    avg_r = (sum_r / processed) if processed else 0.0
    avg_f = (sum_f / processed) if processed else 0.0
    avg_rougeL = (sum_rougeL / processed) if processed else 0.0
    avg_meteor = (sum(all_meteor) / len(all_meteor)) if all_meteor else 0.0
    avg_bleu = (sum(all_bleu) / len(all_bleu)) if all_bleu else 0.0
    avg_sem = (sum(all_sem) / len(all_sem)) if all_sem else 0.0

    summary = {
        "total": processed,
        "avg_bertscore_precision": avg_p,
        "avg_bertscore_recall": avg_r,
        "avg_bertscore_f1": avg_f,
        "avg_rougeL_f1": avg_rougeL,
        "avg_meteor": avg_meteor,
        "avg_bleu": avg_bleu,
        "avg_semantic_sim": avg_sem,
        "gen_duration_ms": int((time.monotonic() - start_all) * 1000),
        "collection": args.collection,
        "search_mode": args.search_mode,
        "top_k_search": args.top_k_search,
        "top_k_lookup": args.top_k_lookup,
        "eval_batch_size": eval_bs,
    }
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("[react-miniwiki] 汇总写出：%s", str(out_summary))


if __name__ == "__main__":
    main()


