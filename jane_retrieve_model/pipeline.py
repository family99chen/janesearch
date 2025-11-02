import asyncio
from pathlib import Path
from typing import List, Optional, Tuple, Union


def _load_flags_from_config() -> Tuple[bool, bool, bool]:
    enable_expansion = True
    enable_pruning = True
    enable_generator = True
    try:
        cfg = Path(__file__).with_name("config.yaml")
        if cfg.exists():
            try:
                import yaml  # type: ignore
                data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
                if isinstance(data, dict):
                    v = data.get("enable_expansion")
                    if isinstance(v, bool):
                        enable_expansion = v
                    v = data.get("enable_pruning")
                    if isinstance(v, bool):
                        enable_pruning = v
                    v = data.get("enable_generator")
                    if isinstance(v, bool):
                        enable_generator = v
            except Exception:
                # 行级兜底解析
                for line in cfg.read_text(encoding="utf-8").splitlines():
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k == "enable_expansion":
                        enable_expansion = v.lower() in {"1", "true", "yes", "on"}
                    elif k == "enable_pruning":
                        enable_pruning = v.lower() in {"1", "true", "yes", "on"}
                    elif k == "enable_generator":
                        enable_generator = v.lower() in {"1", "true", "yes", "on"}
    except Exception:
        pass
    return enable_expansion, enable_pruning, enable_generator


try:
    from .queryexpansion import expand_query
    from .pruning import prune_text
    from .generator import generate_answer
except Exception:
    # 脚本直跑兜底：把项目根目录加入 sys.path
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_retrieve_model.queryexpansion import expand_query  # type: ignore
    from jane_retrieve_model.pruning import prune_text  # type: ignore
    from jane_retrieve_model.generator import generate_answer  # type: ignore


try:
    from jane_augment_model.milvusclient import AsyncMilvusClient
    from jane_augment_model.embedding import get_model
    from jane_augment_model.logger import get_logger
    from jane_retrieve_model.retriever import TwoLevelHybridSearcher
except Exception:
    # 同目录/上级包执行兜底
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.milvusclient import AsyncMilvusClient  # type: ignore
    from jane_augment_model.embedding import get_model  # type: ignore
    from jane_augment_model.logger import get_logger  # type: ignore
    from jane_retrieve_model.retriever import TwoLevelHybridSearcher  # type: ignore


LOGGER = get_logger("pipeline")


def _extract_texts(rows, top_k: int) -> List[str]:
    texts: List[str] = []
    try:
        rows = list(rows or [])
    except Exception:
        rows = []
    for r in rows[:top_k]:
        t = None
        tags = None
        if isinstance(r, (list, tuple)) and len(r) >= 1:
            t = r[0]
            meta = r[2] if len(r) > 2 else {}
            if isinstance(meta, dict):
                tg = meta.get("tags")
                if isinstance(tg, list):
                    tags = [str(x) for x in tg if isinstance(x, (str, int, float))]
        elif isinstance(r, dict):
            t = r.get("text") or r.get("content")
            tg = r.get("tags") or (r.get("meta") or {}).get("tags")
            if isinstance(tg, list):
                tags = [str(x) for x in tg if isinstance(x, (str, int, float))]
        if isinstance(t, str) and t:
            if tags:
                tag_line = ", ".join(tags)
                # 文本后空行 + Tags 行 + 结尾空行，便于与下一个文本区分
                texts.append(f"{t}\n\nTags: {tag_line}\n")
            else:
                texts.append(t)
    return texts


def _first_n_words(text: str, n: int = 50) -> str:
    if not isinstance(text, str):
        return ""
    words = text.strip().split()
    if len(words) <= n:
        return text.strip()
    return " ".join(words[:n]) + " ..."


async def _retrieve_for_subquery(searcher: TwoLevelHybridSearcher, subq: str, *, top_k: int, collection: str) -> List[str]:
    rows = await searcher.search(query=subq, top_k=top_k, collection_name=collection)
    return _extract_texts(rows, top_k=top_k)


async def run_pipeline(
    query: str,
    *,
    top_k: int = 5,
    collection: str = "default",
    enable_expansion: Optional[bool] = None,
    enable_pruning: Optional[bool] = None,
    enable_generator: Optional[bool] = None,
    timeout: float = 30.0,
) -> Union[str, List[str]]:
    cfg_expand, cfg_prune, cfg_gen = _load_flags_from_config()
    do_expand = cfg_expand if enable_expansion is None else enable_expansion
    do_prune = cfg_prune if enable_pruning is None else enable_pruning

    LOGGER.info("流水线开始：query_len=%d expand=%s prune=%s top_k=%d collection=%s", len(query), do_expand, do_prune, top_k, collection)

    # 1) 子查询扩展
    if do_expand:
        try:
            subqueries = await expand_query(query)
        except Exception as e:
            LOGGER.error("子查询扩展失败，退化为原始查询 err=%s", repr(e))
            subqueries = []
        if not subqueries:
            subqueries = [query]
    else:
        subqueries = [query]

    LOGGER.info("子查询数量：%d", len(subqueries))
    for i, sq in enumerate(subqueries, 1):
        LOGGER.info("子查询[%d]: %s", i, sq)

    # 2) 准备检索器（共享客户端与向量模型）
    client = AsyncMilvusClient()
    embed_model = get_model()
    searcher = TwoLevelHybridSearcher(embed_model, client)

    # 3) 并发检索
    retrieve_tasks = [
        asyncio.create_task(_retrieve_for_subquery(searcher, sq, top_k=top_k, collection=collection))
        for sq in subqueries
    ]
    # 每个子查询得到的文档文本列表
    retrieved_lists: List[List[str]] = []
    if retrieve_tasks:
        results = await asyncio.gather(*retrieve_tasks, return_exceptions=True)
        for sq, res in zip(subqueries, results):
            if isinstance(res, Exception):
                LOGGER.error("检索失败 subquery='%s' err=%s", sq, repr(res))
                retrieved_lists.append([])
            else:
                retrieved_lists.append(list(res or []))
    else:
        retrieved_lists = [[]]

    # 记录检索结果预览
    for idx, (sq, docs) in enumerate(zip(subqueries, retrieved_lists), 1):
        LOGGER.info("检索结果 subquery[%d]='%s' count=%d", idx, sq, len(docs))
        for j, t in enumerate(docs, 1):
            preview = _first_n_words(t, 50)
            LOGGER.info("检索预览 subquery[%d] doc#%d: %s", idx, j, preview)

    # 4) 可选裁剪（与子查询并发）
    if do_prune:
        # 将每个子查询的文档合并为一个上下文，调用一次裁剪
        merge_texts = ["\n\n".join(lst) for lst in retrieved_lists]
        prune_tasks = [
            asyncio.create_task(prune_text(text, subquery=sq, original_query=query, timeout=timeout))
            for sq, text in zip(subqueries, merge_texts)
        ]
        pruned_per_subquery: List[str] = []
        if prune_tasks:
            presults = await asyncio.gather(*prune_tasks, return_exceptions=True)
            for sq, res in zip(subqueries, presults):
                if isinstance(res, Exception):
                    LOGGER.error("裁剪失败 subquery='%s' err=%s", sq, repr(res))
                    pruned_per_subquery.append("")
                else:
                    pruned_per_subquery.append(res or "")
        else:
            pruned_per_subquery = [""]

        # 记录裁剪结果预览
        for idx, (sq, pruned_text) in enumerate(zip(subqueries, pruned_per_subquery), 1):
            preview = _first_n_words(pruned_text or "", 50)
            LOGGER.info("裁剪预览 subquery[%d] len=%d: %s", idx, len(pruned_text or ""), preview)
    else:
        pruned_per_subquery = []  # 不裁剪时，该列表不使用

    # 5) 聚合上下文并生成回答
    # 根据是否启用生成器，返回文本列表或生成答案
    # 关闭生成器时：
    #   - 开启裁剪 -> 返回长度为子查询数的列表（每个子查询1条裁剪后的文本）
    #   - 关闭裁剪 -> 返回所有检索文档文本的平铺列表（子查询数 * top_k）
    cfg_expand, cfg_prune, cfg_gen = _load_flags_from_config()
    do_gen = cfg_gen if enable_generator is None else enable_generator
    if do_gen is False:
        if do_prune:
            return pruned_per_subquery
        flat_docs: List[str] = []
        for lst in retrieved_lists:
            flat_docs.extend([t for t in lst if isinstance(t, str) and t])
        return flat_docs

    # 启用生成器：拼接上下文后生成答案
    if do_expand:
        # 开启 expansion：将 subquery 与其对应上下文成对拼接传入生成器
        blocks: List[str] = []
        if do_prune:
            for sq, pruned in zip(subqueries, pruned_per_subquery):
                ctx = (pruned or "").strip()
                if not ctx:
                    continue
                blocks.append(f"Subquery: {sq}\n\nContext:\n{ctx}")
        else:
            for sq, docs in zip(subqueries, retrieved_lists):
                ctx = "\n\n".join([t for t in docs if isinstance(t, str) and t])
                if not ctx.strip():
                    continue
                blocks.append(f"Subquery: {sq}\n\nContext:\n{ctx}")
        final_context = "\n\n---\n\n".join(blocks)
    else:
        # 未开启 expansion：仅传合并后的上下文
        if do_prune:
            final_context = "\n\n".join([s for s in pruned_per_subquery if isinstance(s, str) and s.strip()])
        else:
            final_context_parts: List[str] = []
            for lst in retrieved_lists:
                final_context_parts.extend([t for t in lst if isinstance(t, str) and t])
            final_context = "\n\n".join(final_context_parts)
    LOGGER.info("聚合上下文长度：%d", len(final_context))
    LOGGER.info("聚合上下文预览：%s", _first_n_words(final_context, 50))

    answer = await generate_answer(query, final_context, timeout=timeout)
    LOGGER.info("生成完成，答案长度：%d", len(answer or ""))
    return answer


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="RAG Pipeline: expansion -> retrieve -> prune -> generate")
    parser.add_argument("query", nargs="?", help="user query; omit to read from stdin")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--collection", default="default")
    parser.add_argument("--no-expansion", action="store_true", dest="no_expansion")
    parser.add_argument("--no-pruning", action="store_true", dest="no_pruning")
    parser.add_argument("--no-generator", action="store_true", dest="no_generator")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    q = args.query
    if q is None:
        if sys.stdin.isatty():
            q = (
                "What is the FY2018 capital expenditure amount (in USD millions) for 3M? "
                "Give a response to the question by relying on the details shown in the cash flow statement."
            )
        else:
            data = sys.stdin.read()
            q = data.strip() if data and data.strip() else "What is the FY2018 capital expenditure for 3M?"

    async def _run():
        enable_expansion, enable_pruning, enable_generator = _load_flags_from_config()
        if args.no_expansion:
            enable_expansion = False
        if args.no_pruning:
            enable_pruning = False
        if args.no_generator:
            # 通过环境开关控制输出为列表
            # 将配置文件中的 enable_generator 设置视为 False 的运行等效
            enable_generator = False
        out = await run_pipeline(
            q,
            top_k=args.top_k,
            collection=args.collection,
            enable_expansion=enable_expansion,
            enable_pruning=enable_pruning,
            enable_generator=enable_generator,
            timeout=args.timeout,
        )
        # 若为列表，输出 JSON 便于管道处理
        if isinstance(out, list):
            import json as _json
            print(_json.dumps(out, ensure_ascii=False))
        else:
            print(out)

    asyncio.run(_run())


