import asyncio
import argparse
import json
import time
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


try:
    from jane_augment_model.logger import get_logger
    from jane_retrieve_model.pipeline import run_pipeline
except Exception:
    # 兜底导入：支持直接运行该脚本
    import sys
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.logger import get_logger  # type: ignore
    from jane_retrieve_model.pipeline import run_pipeline  # type: ignore


LOGGER = get_logger("miniwiki_eval")


def _read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except Exception:
                LOGGER.error("JSONL 第 %d 行解析失败，已跳过", idx)
            if limit is not None and len(records) >= limit:
                break
    return records


def _normalize(s: str) -> str:
    return (s or "").strip().lower()


def _normalize_yesno(s: str) -> Optional[str]:
    v = _normalize(s)
    if v in {"yes", "y", "true", "1"}:
        return "yes"
    if v in {"no", "n", "false", "0"}:
        return "no"
    return None


async def _generate_one(query: str, *, top_k: int, collection: str, timeout: float) -> str:
    try:
        result = await run_pipeline(
            query,
            top_k=top_k,
            collection=collection,
            enable_expansion=None,
            enable_pruning=None,
            timeout=timeout,
        )
        if isinstance(result, list):
            # 若生成器未启用，则拼接返回
            return "\n\n".join([t for t in result if isinstance(t, str) and t])
        return result or ""
    except Exception as e:
        LOGGER.error("生成失败 err=%s", repr(e))
        return ""


async def generate_predictions(
    items: Sequence[Dict[str, Any]],
    *,
    concurrency: int,
    top_k: int,
    collection: str,
    timeout: float,
) -> List[str]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _task(obj: Dict[str, Any]) -> str:
        q = str(obj.get("question") or obj.get("query") or "").strip()
        if not q:
            return ""
        async with sem:
            return await _generate_one(q, top_k=top_k, collection=collection, timeout=timeout)

    tasks = [asyncio.create_task(_task(o)) for o in items]
    return await asyncio.gather(*tasks)


def _compute_rouge_l_batch(refs: Sequence[str], hyps: Sequence[str]) -> List[float]:
    try:
        from rouge_score.rouge_scorer import RougeScorer
    except Exception as e:
        LOGGER.error("缺少依赖 rouge-score，请先安装：pip install rouge-score；err=%s", repr(e))
        return [0.0 for _ in refs]

    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    scores: List[float] = []
    for ref, hyp in zip(refs, hyps):
        try:
            s = scorer.score(ref, hyp)["rougeL"].fmeasure
        except Exception:
            s = 0.0
        scores.append(float(s))
    return scores


def _compute_meteor_batch(refs: Sequence[str], hyps: Sequence[str]) -> List[float]:
    scores: List[float] = []
    try:
        from nltk.translate.meteor_score import meteor_score  # type: ignore
    except Exception as e:
        LOGGER.error("缺少依赖 nltk（meteor），请先安装：pip install nltk；err=%s", repr(e))
        return [0.0 for _ in refs]
    for ref, hyp in zip(refs, hyps):
        try:
            s = float(meteor_score([ref or ""], hyp or ""))
        except Exception:
            s = 0.0
        scores.append(s)
    return scores


def _compute_bleu_batch(refs: Sequence[str], hyps: Sequence[str]) -> List[float]:
    scores: List[float] = []
    try:
        import sacrebleu  # type: ignore
        use_sacre = True
    except Exception:
        use_sacre = False
    if use_sacre:
        for ref, hyp in zip(refs, hyps):
            try:
                s = float(sacrebleu.sentence_bleu(hyp or "", [ref or ""]).score) / 100.0
            except Exception:
                s = 0.0
            scores.append(s)
        return scores
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction  # type: ignore
    except Exception as e:
        LOGGER.error("缺少依赖 sacrebleu/nltk，请安装其中之一：pip install sacrebleu 或 pip install nltk；err=%s", repr(e))
        return [0.0 for _ in refs]
    smooth = SmoothingFunction().method1
    for ref, hyp in zip(refs, hyps):
        try:
            r = (ref or "").split()
            h = (hyp or "").split()
            s = float(sentence_bleu([r], h, smoothing_function=smooth))
        except Exception:
            s = 0.0
        scores.append(s)
    return scores


def _compute_semantic_sim_batch(refs: Sequence[str], hyps: Sequence[str]) -> List[float]:
    """使用本地 BGE 模型计算答案与参考的语义相似度（余弦）。"""
    try:
        from jane_augment_model.embedding import embed_texts  # type: ignore
    except Exception:
        try:
            # 兜底导入
            import sys
            ROOT = Path(__file__).resolve().parents[2]
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from jane_augment_model.embedding import embed_texts  # type: ignore
        except Exception as e:
            LOGGER.error("缺少本地嵌入依赖，无法计算语义相似度；err=%s", repr(e))
            return [0.0 for _ in refs]

    try:
        import numpy as np  # type: ignore
    except Exception as e:
        LOGGER.error("缺少 numpy 依赖；err=%s", repr(e))
        return [0.0 for _ in refs]

    try:
        ref_vecs = embed_texts(list(refs))
        hyp_vecs = embed_texts(list(hyps))
    except Exception as e:
        LOGGER.error("语义相似度编码失败；err=%s", repr(e))
        return [0.0 for _ in refs]

    sims: List[float] = []
    for rv, hv in zip(ref_vecs, hyp_vecs):
        try:
            r = np.array(rv, dtype=float)
            h = np.array(hv, dtype=float)
            if r.shape != h.shape or r.size == 0:
                sims.append(0.0)
                continue
            # embed_texts 默认已归一化，可直接点积；否则回退为显式余弦
            s = float((r * h).sum())
            if not (-1.0 <= s <= 1.0):
                denom = float(np.linalg.norm(r) * np.linalg.norm(h)) or 1.0
                s = float(r.dot(h) / denom)
            sims.append(s)
        except Exception:
            sims.append(0.0)
    return sims


def _bertscore_chunk(
    cands: Sequence[str],
    refs: Sequence[str],
    *,
    device: str,
    model_type: str,
    lang: str,
    batch_size: int,
) -> List[Tuple[float, float, float]]:
    # 该函数需顶层定义，供多进程调用
    from bert_score import score as bertscore_score  # type: ignore

    P, R, F = bertscore_score(
        list(cands),
        list(refs),
        lang=lang,
        model_type=model_type,
        device=device,
        batch_size=batch_size,
        rescale_with_baseline=False,
    )
    out: List[Tuple[float, float, float]] = []
    for p, r, f in zip(P, R, F):
        out.append((float(p), float(r), float(f)))
    return out


def _split_indices(n: int, parts: int) -> List[Tuple[int, int]]:
    parts = max(1, parts)
    base = n // parts
    rem = n % parts
    bounds: List[Tuple[int, int]] = []
    start = 0
    for i in range(parts):
        size = base + (1 if i < rem else 0)
        end = start + size
        if start < end:
            bounds.append((start, end))
        start = end
    return bounds


def compute_bertscore_multi_gpu(
    cands: Sequence[str],
    refs: Sequence[str],
    *,
    num_gpus: int,
    model_type: str,
    lang: str,
    batch_size: int,
) -> List[Tuple[float, float, float]]:
    try:
        import torch  # type: ignore
    except Exception as e:
        LOGGER.error("缺少依赖 torch，请先安装；err=%s", repr(e))
        return [(0.0, 0.0, 0.0) for _ in cands]

    total = len(cands)
    if total == 0:
        return []

    if not torch.cuda.is_available():
        LOGGER.warning("CUDA 不可用，BERTScore 将在 CPU 上运行")
        return _bertscore_chunk(cands, refs, device="cpu", model_type=model_type, lang=lang, batch_size=batch_size)

    available = torch.cuda.device_count()
    g = max(1, min(num_gpus, available))
    if g == 1:
        device = "cuda:0"
        return _bertscore_chunk(cands, refs, device=device, model_type=model_type, lang=lang, batch_size=batch_size)

    bounds = _split_indices(total, g)
    results: List[Tuple[int, List[Tuple[float, float, float]]]] = []

    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=g) as ex:
        futures = []
        for i, (s, e) in enumerate(bounds):
            sub_cands = list(cands[s:e])
            sub_refs = list(refs[s:e])
            device = f"cuda:{i}"
            fut = ex.submit(
                _bertscore_chunk,
                sub_cands,
                sub_refs,
                device=device,
                model_type=model_type,
                lang=lang,
                batch_size=batch_size,
            )
            futures.append((s, fut))

        for s, fut in futures:
            vals = fut.result()
            results.append((s, vals))

    # 合并回原顺序
    merged: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * total
    for s, vals in results:
        for i, v in enumerate(vals):
            merged[s + i] = v
    return merged


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False))
            f.write("\n")


def _append_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False))
            f.write("\n")


def _write_summary(path: Path, summary: Dict[str, Any]) -> None:
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _avg(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    return float(sum(xs) / len(xs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MiniWiki via RAG pipeline with BERTScore & ROUGE-L & more")
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parents[2] / "miniwiki" / "rag_mini_wikipedia_qa.jsonl"))
    parser.add_argument("--output_report", default=str(Path(__file__).with_name("miniwiki_report.jsonl")))
    parser.add_argument("--output_summary", default=str(Path(__file__).with_name("miniwiki_summary.json")))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--collection", default="default")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--limit", type=int, default=0, help="仅评测前 N 条，0 表示全部")
    parser.add_argument("--sample", type=int, default=0, help="随机采样评测条数，0 表示不采样")
    parser.add_argument("--seed", type=int, default=42, help="采样随机种子")
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--bertscore_model", default="roberta-large")
    parser.add_argument("--bertscore_lang", default="en")
    parser.add_argument("--bertscore_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=32, help="评估批大小（按批次增量写报告与日志）")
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
        rng = random.Random(args.seed)
        indices = rng.sample(range(total), args.sample)
        items = [items[i] for i in indices]
        LOGGER.info("采样：原始=%d -> 采样=%d seed=%d", total, len(items), args.seed)
        total = len(items)
    if total == 0:
        raise SystemExit("数据为空，退出")

    out_report = Path(args.output_report)
    out_summary = Path(args.output_summary)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text("", encoding="utf-8")

    # 批次评估与增量写入（对齐 FinanceBench）
    eval_bs = max(1, args.eval_batch_size)
    num_batches = (total + eval_bs - 1) // eval_bs
    overall_start = time.monotonic()
    sum_p = 0.0
    sum_r = 0.0
    sum_f = 0.0
    sum_rougel = 0.0
    sum_meteor = 0.0
    sum_bleu = 0.0
    sum_sem = 0.0
    processed = 0
    correct = 0

    for bidx, s in enumerate(range(0, total, eval_bs), 1):
        e = min(total, s + eval_bs)
        batch_items = items[s:e]

        b_start = time.monotonic()
        LOGGER.info(
            "开始批次 %d/%d：范围=[%d,%d) 并发=%d top_k=%d collection=%s timeout=%.1fs",
            bidx,
            num_batches,
            s,
            e,
            args.concurrency,
            args.top_k,
            args.collection,
            args.timeout,
        )
        batch_answers: List[str] = asyncio.run(
            generate_predictions(
                batch_items,
                concurrency=args.concurrency,
                top_k=args.top_k,
                collection=args.collection,
                timeout=args.timeout,
            )
        )
        gen_ms_batch = int((time.monotonic() - b_start) * 1000)
        LOGGER.info("批次 %d/%d 生成完成，用时 %d ms", bidx, num_batches, gen_ms_batch)

        # 参考与字段
        batch_refs: List[str] = []
        batch_qids: List[str] = []
        batch_questions: List[str] = []
        for obj in batch_items:
            batch_qids.append(str(obj.get("id") or obj.get("qid") or ""))
            batch_questions.append(str(obj.get("question") or obj.get("query") or ""))
            batch_refs.append(str(obj.get("answer") or obj.get("gold") or ""))

        # BERTScore（批，多 GPU）
        try:
            from bert_score import score as _  # noqa: F401
        except Exception as e:
            LOGGER.error("缺少依赖 bert-score，请先安装：pip install bert-score；err=%s", repr(e))
            bert_scores_batch = [(0.0, 0.0, 0.0) for _ in batch_answers]
        else:
            bert_scores_batch = compute_bertscore_multi_gpu(
                batch_answers,
                batch_refs,
                num_gpus=max(1, args.num_gpus),
                model_type=args.bertscore_model,
                lang=args.bertscore_lang,
                batch_size=max(1, args.bertscore_batch_size),
            )

        # 其他文本相似度指标（批）
        rougeL_f1_batch = _compute_rouge_l_batch(batch_refs, batch_answers)
        meteor_batch_vals = _compute_meteor_batch(batch_refs, batch_answers)
        bleu_batch_vals = _compute_bleu_batch(batch_refs, batch_answers)
        semantic_batch_vals = _compute_semantic_sim_batch(batch_refs, batch_answers)

        # 逐题增量写入
        rows: List[Dict[str, Any]] = []
        for i in range(len(batch_items)):
            # 准确率（yes/no 优先，否则大小写无关 EM）
            ref = batch_refs[i]
            pred = batch_answers[i]
            ref_yesno = _normalize_yesno(ref)
            pred_yesno = _normalize_yesno(pred)
            if ref_yesno is not None:
                is_ok = (pred_yesno == ref_yesno)
            else:
                is_ok = (_normalize(ref) == _normalize(pred))
            if is_ok:
                correct += 1

            p, r, f = bert_scores_batch[i]
            rows.append(
                {
                    "id": batch_qids[i],
                    "question": batch_questions[i],
                    "gold_answer": ref,
                    "pred_answer": pred,
                    "bertscore": {"precision": p, "recall": r, "f1": f},
                    "rougeL_f1": rougeL_f1_batch[i],
                    "meteor": meteor_batch_vals[i],
                    "bleu": bleu_batch_vals[i],
                    "semantic_sim": semantic_batch_vals[i],
                    "correct": bool(is_ok),
                }
            )
            sum_p += p
            sum_r += r
            sum_f += f
            sum_rougel += float(rougeL_f1_batch[i])
            sum_meteor += float(meteor_batch_vals[i])
            sum_bleu += float(bleu_batch_vals[i])
            sum_sem += float(semantic_batch_vals[i])

        _append_jsonl(out_report, rows)

        processed += len(batch_items)
        # 批均值
        def _avg(xs: Sequence[float]) -> float:
            return float(sum(xs) / len(xs)) if xs else 0.0
        batch_avg_f = _avg([x[2] for x in bert_scores_batch])
        batch_avg_rouge = _avg(rougeL_f1_batch)
        # 累计均值
        overall_avg_f = (sum_f / processed) if processed else 0.0
        overall_avg_rouge = (sum_rougel / processed) if processed else 0.0
        LOGGER.info(
            "批次 %d/%d 指标：BERTScore_F1=%.4f ROUGE-L_F1=%.4f；累计 %d/%d，累计均值 F1=%.4f ROUGE-L=%.4f",
            bidx,
            num_batches,
            batch_avg_f,
            batch_avg_rouge,
            processed,
            total,
            overall_avg_f,
            overall_avg_rouge,
        )
        LOGGER.info("已处理 %d/%d 条 QA", processed, total)

    total_ms = int((time.monotonic() - overall_start) * 1000)

    # 汇总
    avg_p = (sum_p / processed) if processed else 0.0
    avg_r = (sum_r / processed) if processed else 0.0
    avg_f = (sum_f / processed) if processed else 0.0
    avg_rougeL = (sum_rougel / processed) if processed else 0.0
    avg_meteor = (sum_meteor / processed) if processed else 0.0
    avg_bleu = (sum_bleu / processed) if processed else 0.0
    avg_sem = (sum_sem / processed) if processed else 0.0
    acc = (correct / processed) if processed else 0.0

    summary = {
        "total": total,
        "accuracy": acc,
        "avg_bertscore_precision": avg_p,
        "avg_bertscore_recall": avg_r,
        "avg_bertscore_f1": avg_f,
        "avg_rougeL_f1": avg_rougeL,
        "avg_meteor": avg_meteor,
        "avg_bleu": avg_bleu,
        "avg_semantic_sim": avg_sem,
        "gen_duration_ms": total_ms,
        "concurrency": args.concurrency,
        "top_k": args.top_k,
        "collection": args.collection,
        "timeout": args.timeout,
        "num_gpus": args.num_gpus,
        "bertscore_model": args.bertscore_model,
        "bertscore_batch_size": args.bertscore_batch_size,
        "eval_batch_size": eval_bs,
        "dataset": str(ds_path),
        "sample": args.sample,
        "seed": args.seed,
        "report": str(out_report),
    }
    _write_summary(out_summary, summary)
    LOGGER.info(
        "评估完成：acc=%.4f BERT-F1=%.4f ROUGE-L_F1=%.4f -> %s",
        acc,
        avg_f,
        avg_rougeL,
        str(out_summary),
    )


if __name__ == "__main__":
    main()


