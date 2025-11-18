import asyncio
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


try:
    from jane_augment_model.logger import get_logger
    from baseline_models.pipeline import run_baseline_pipeline
    from baseline_models.ReAct import run_react
except Exception:
    # 兜底导入：支持直接运行该脚本
    import sys
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.logger import get_logger  # type: ignore
    from baseline_models.pipeline import run_baseline_pipeline  # type: ignore
    from baseline_models.ReAct import run_react  # type: ignore


LOGGER = get_logger("baseline_financebench_eval")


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


async def _generate_one(
    query: str,
    *,
    retriever: str,
    top_k: int,
    collection: str,
    timeout: float,
    react_top_k_lookup: int,
    react_max_steps: int,
    react_temperature: float,
    # reranker options (baseline retrievers only)
    rerank: bool,
    rerank_model: str,
    rerank_concurrency: int,
    rerank_timeout: float,
    rerank_top_k: Optional[int],
    rerank_ascending: bool,
) -> str:
    try:
        r = (retriever or "").lower()
        if r in {"cos", "bm25", "hybrid"}:
            ans = await run_baseline_pipeline(
                query,
                retriever=r,
                top_k=top_k,
                collection=collection,
                timeout=timeout,
                rerank=bool(rerank),
                rerank_model=str(rerank_model),
                rerank_concurrency=max(1, int(rerank_concurrency)),
                rerank_timeout=float(rerank_timeout),
                rerank_top_k=(rerank_top_k if isinstance(rerank_top_k, int) and rerank_top_k > 0 else None),
                rerank_ascending=bool(rerank_ascending),
            )
            return ans or ""

        # ReAct 路径：react-bm25 / react-cos / react-hybrid
        if r.startswith("react"):
            mode = "bm25"
            if r == "react-cos":
                mode = "cos"
            elif r == "react-hybrid":
                mode = "hybrid"
            res = await run_react(
                query,
                collection=collection,
                search_mode=mode,
                top_k_search=top_k,
                top_k_lookup=max(1, int(react_top_k_lookup)),
                max_steps=max(1, int(react_max_steps)),
                temperature=float(react_temperature),
                timeout=timeout,
            )
            if isinstance(res, dict):
                return str(res.get("answer") or "")
            return ""

        # 默认回退到 baseline cosine
        ans = await run_baseline_pipeline(
            query,
            retriever="cos",
            top_k=top_k,
            collection=collection,
            timeout=timeout,
        )
        return ans or ""
    except Exception as e:
        LOGGER.error("生成失败 err=%s", repr(e))
        return ""


async def generate_predictions(
    items: Sequence[Dict[str, Any]],
    *,
    retriever: str,
    concurrency: int,
    top_k: int,
    collection: str,
    timeout: float,
    react_top_k_lookup: int,
    react_max_steps: int,
    react_temperature: float,
    # reranker options
    rerank: bool,
    rerank_model: str,
    rerank_concurrency: int,
    rerank_timeout: float,
    rerank_top_k: Optional[int],
    rerank_ascending: bool,
) -> List[str]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _task(obj: Dict[str, Any]) -> str:
        q = str(obj.get("question") or obj.get("query") or "").strip()
        if not q:
            return ""
        async with sem:
            return await _generate_one(
                q,
                retriever=retriever,
                top_k=top_k,
                collection=collection,
                timeout=timeout,
                react_top_k_lookup=react_top_k_lookup,
                react_max_steps=react_max_steps,
                react_temperature=react_temperature,
                rerank=rerank,
                rerank_model=rerank_model,
                rerank_concurrency=rerank_concurrency,
                rerank_timeout=rerank_timeout,
                rerank_top_k=rerank_top_k,
                rerank_ascending=rerank_ascending,
            )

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
            s = float((r * h).sum())  # 归一化向量点积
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

    merged: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * total
    for s, vals in results:
        for i, v in enumerate(vals):
            merged[s + i] = v
    return merged


def _append_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False))
            f.write("\n")


def _avg(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    return float(sum(xs) / len(xs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline Evaluate FinanceBench with BERTScore & ROUGE-L")
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parents[2] / "financebench" / "financebench_train_clean_nl.jsonl"))
    parser.add_argument("--output_report", default=str(Path(__file__).with_name("baseline_financebench_report.jsonl")))
    parser.add_argument("--output_summary", default=str(Path(__file__).with_name("baseline_financebench_summary.json")))
    parser.add_argument("--retriever", default="cos", choices=["cos", "bm25", "hybrid", "react-bm25", "react-cos", "react-hybrid"], help="基线/或 ReAct 模式")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--collection", default="default")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--limit", type=int, default=0, help="仅评测前 N 条，0 表示全部")
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--bertscore_model", default="roberta-large")
    parser.add_argument("--bertscore_lang", default="en")
    parser.add_argument("--bertscore_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=32, help="评估批大小（按批次增量写报告与日志）")
    # ReAct 相关
    parser.add_argument("--react_max_steps", type=int, default=6)
    parser.add_argument("--react_temperature", type=float, default=0.0)
    parser.add_argument("--react_top_k_lookup", type=int, default=3)
    # LLM reranker 相关（仅 baseline 检索生效）
    parser.add_argument("--rerank", action="store_true", help="启用 LLM 重排序")
    parser.add_argument("--rerank_model", default="gpt-4o-mini")
    parser.add_argument("--rerank_concurrency", type=int, default=4)
    parser.add_argument("--rerank_timeout", type=float, default=20.0)
    parser.add_argument("--rerank_top_k", type=int, default=0, help="重排后仅保留前 K 条；0 表示保留全部")
    parser.add_argument("--rerank_ascending", action="store_true", help="按升序排序（默认降序）")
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
    overall_start = time.monotonic()
    sum_p = 0.0
    sum_r = 0.0
    sum_f = 0.0
    sum_rougel = 0.0
    processed = 0

    sum_meteor = 0.0
    sum_bleu = 0.0
    sum_sem = 0.0

    for bidx, s in enumerate(range(0, total, eval_bs), 1):
        e = min(total, s + eval_bs)
        batch_items = items[s:e]

        b_start = time.monotonic()
        LOGGER.info(
            "[baseline] 开始批次 %d/%d：范围=[%d,%d) 并发=%d top_k=%d retriever=%s collection=%s timeout=%.1fs",
            bidx,
            num_batches,
            s,
            e,
            args.concurrency,
            args.top_k,
            args.retriever,
            args.collection,
            args.timeout,
        )
        batch_answers: List[str] = asyncio.run(
            generate_predictions(
                batch_items,
                retriever=args.retriever,
                concurrency=args.concurrency,
                top_k=args.top_k,
                collection=args.collection,
                timeout=args.timeout,
                react_top_k_lookup=args.react_top_k_lookup,
                react_max_steps=args.react_max_steps,
                react_temperature=args.react_temperature,
                rerank=bool(args.rerank),
                rerank_model=str(args.rerank_model),
                rerank_concurrency=max(1, int(args.rerank_concurrency)),
                rerank_timeout=float(args.rerank_timeout),
                rerank_top_k=(int(args.rerank_top_k) if args.rerank_top_k and int(args.rerank_top_k) > 0 else None),
                rerank_ascending=bool(args.rerank_ascending),
            )
        )
        gen_ms_batch = int((time.monotonic() - b_start) * 1000)
        LOGGER.info("[baseline] 批次 %d/%d 生成完成，用时 %d ms", bidx, num_batches, gen_ms_batch)

        batch_refs: List[str] = []
        batch_qids: List[str] = []
        batch_questions: List[str] = []
        for obj in batch_items:
            batch_qids.append(str(obj.get("financebench_id") or obj.get("id") or ""))
            batch_questions.append(str(obj.get("question") or obj.get("query") or ""))
            batch_refs.append(str(obj.get("answer") or obj.get("gold") or ""))

        rougeL_f1_batch = _compute_rouge_l_batch(batch_refs, batch_answers)
        meteor_batch = _compute_meteor_batch(batch_refs, batch_answers)
        bleu_batch = _compute_bleu_batch(batch_refs, batch_answers)
        semantic_batch = _compute_semantic_sim_batch(batch_refs, batch_answers)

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

        rows: List[Dict[str, Any]] = []
        for i in range(len(batch_items)):
            p, r, f = bert_scores_batch[i]
            rows.append(
                {
                    "financebench_id": batch_qids[i],
                    "question": batch_questions[i],
                    "gold_answer": batch_refs[i],
                    "pred_answer": batch_answers[i],
                    "bertscore": {"precision": p, "recall": r, "f1": f},
                    "rougeL_f1": rougeL_f1_batch[i],
                    "meteor": meteor_batch[i],
                    "bleu": bleu_batch[i],
                    "semantic_sim": semantic_batch[i],
                }
            )
            sum_p += p
            sum_r += r
            sum_f += f
            sum_rougel += float(rougeL_f1_batch[i])
            sum_meteor += float(meteor_batch[i])
            sum_bleu += float(bleu_batch[i])
            sum_sem += float(semantic_batch[i])
        _append_jsonl(out_report, rows)

        processed += len(batch_items)
        batch_avg_f = _avg([x[2] for x in bert_scores_batch])
        batch_avg_rouge = _avg(rougeL_f1_batch)
        overall_avg_f = (sum_f / processed) if processed else 0.0
        overall_avg_rouge = (sum_rougel / processed) if processed else 0.0
        LOGGER.info(
            "[baseline] 批次 %d/%d 指标：BERTScore_F1=%.4f ROUGE-L_F1=%.4f；累计 %d/%d，累计均值 F1=%.4f ROUGE-L=%.4f",
            bidx,
            num_batches,
            batch_avg_f,
            batch_avg_rouge,
            processed,
            total,
            overall_avg_f,
            overall_avg_rouge,
        )
        LOGGER.info("[baseline] 已处理 %d/%d 条 QA", processed, total)

    total_ms = int((time.monotonic() - overall_start) * 1000)
    avg_p = (sum_p / processed) if processed else 0.0
    avg_r = (sum_r / processed) if processed else 0.0
    avg_f = (sum_f / processed) if processed else 0.0
    avg_rougeL = (sum_rougel / processed) if processed else 0.0
    summary = {
        "total": total,
        "avg_bertscore_precision": avg_p,
        "avg_bertscore_recall": avg_r,
        "avg_bertscore_f1": avg_f,
        "avg_rougeL_f1": avg_rougeL,
        "avg_meteor": (sum_meteor / processed) if processed else 0.0,
        "avg_bleu": (sum_bleu / processed) if processed else 0.0,
        "avg_semantic_sim": (sum_sem / processed) if processed else 0.0,
        "gen_duration_ms": total_ms,
        "retriever": args.retriever,
        "concurrency": args.concurrency,
        "top_k": args.top_k,
        "collection": args.collection,
        "timeout": args.timeout,
        "bertscore_model": args.bertscore_model,
        "num_gpus": args.num_gpus,
        "bertscore_batch_size": args.bertscore_batch_size,
        "eval_batch_size": eval_bs,
        "react_max_steps": (args.react_max_steps if str(args.retriever).lower().startswith("react") else 0),
    }
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("[baseline] 汇总指标已写出：%s", str(out_summary))


if __name__ == "__main__":
    main()


