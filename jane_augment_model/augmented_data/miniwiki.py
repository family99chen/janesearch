import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import sys


# 尝试包内导入；失败则将上级目录加入 sys.path 以便脚本直跑
try:
    from jane_augment_model.logger import get_logger
    from jane_augment_model.pipeline import process_document
except Exception:
    try:
        from ..logger import get_logger
        from ..pipeline import process_document
    except Exception:  # pragma: no cover
        ROOT = Path(__file__).resolve().parents[1]
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from logger import get_logger  # type: ignore
        from pipeline import process_document  # type: ignore


LOGGER = get_logger("miniwiki_augment")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    items.append(obj)
            except Exception:
                continue
    return items


def _extract_passages(corpus_items: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """提取 (id, passage) 对，id 统一转为字符串。"""
    out: List[Tuple[str, str]] = []
    for obj in corpus_items:
        text = str(obj.get("passage") or "").strip()
        if not text:
            continue
        pid = obj.get("id")
        try:
            pid_s = str(pid)
        except Exception:
            pid_s = ""
        if not pid_s:
            continue
        out.append((pid_s, text))
    return out


def _build_documents_from_passages(passages: Sequence[Tuple[str, str]], group_size: int) -> List[Tuple[int, str, List[str]]]:
    """将 (id, text) 列表按组聚合，返回 (group_idx, doc_text, id_list)。"""
    docs: List[Tuple[int, str, List[str]]] = []
    gs = max(1, int(group_size))
    total = len(passages)
    for i in range(0, total, gs):
        gidx = i // gs
        chunk = passages[i : i + gs]
        ids: List[str] = [pid for (pid, _) in chunk if pid]
        texts: List[str] = [txt for (_, txt) in chunk if txt]
        doc = "\n\n".join(texts)
        if doc and ids:
            docs.append((gidx, doc, ids))
    return docs


async def _worker(
    group_idx: int,
    text: str,
    source_ids: Sequence[str],
    *,
    collection: str,
    buffer_size: int,
    threshold: int,
    rule_chunk_size: Optional[int],
    rule_chunk_overlap: Optional[int],
) -> Dict[str, Any]:
    return await process_document(
        text=text,
        extra_tags=[],
        buffer_size=buffer_size,
        breakpoint_percentile_threshold=threshold,
        collection_name=collection,
        source_doc_id=",".join(source_ids),
        source_doc_name=f"miniwiki_group_{group_idx}",
        source_company="miniwiki",
        rule_chunk_size=rule_chunk_size,
        rule_chunk_overlap=rule_chunk_overlap,
    )


async def run_miniwiki(
    corpus_jsonl_path: str,
    qa_jsonl_path: str,
    *,
    group_size: int = 75,
    batch_size: int = 8,
    collection: str = "miniwiki",
    buffer_size: int = 1,
    threshold: int = 95,
    rule_chunk_size: int = 2000,
    rule_chunk_overlap: int = 0,
) -> Dict[str, Any]:
    corpus_path = Path(corpus_jsonl_path).expanduser().resolve()
    qa_path = Path(qa_jsonl_path).expanduser().resolve()

    corpus_items = _load_jsonl(corpus_path)
    qa_items = _load_jsonl(qa_path)
    passages = _extract_passages(corpus_items)
    groups = _build_documents_from_passages(passages, group_size=group_size)

    LOGGER.info(
        "MiniWiki 加载完成：corpus=%s(%d条) qa=%s(%d条) 合并组数=%d 组大小=%d",
        str(corpus_path),
        len(corpus_items),
        str(qa_path),
        len(qa_items),
        len(groups),
        max(1, int(group_size)),
    )

    semaphore = asyncio.Semaphore(max(1, int(batch_size)))
    total_groups = len(groups)
    processed_groups = 0
    inserted_docs = 0
    failed_groups: set[int] = set()

    async def process_one(gidx: int, doc_text: str, id_list: Sequence[str]) -> None:
        nonlocal processed_groups, inserted_docs
        LOGGER.info("即将处理分组 group=%d 文本长度=%d ids=%s", gidx, len(doc_text), ",".join(list(id_list)[:5]) + ("..." if len(id_list) > 5 else ""))
        print(json.dumps({"processing_group": gidx, "ids": id_list}, ensure_ascii=False))
        try:
            res = await _worker(
                group_idx=gidx,
                text=doc_text,
                source_ids=id_list,
                collection=collection,
                buffer_size=buffer_size,
                threshold=threshold,
                rule_chunk_size=rule_chunk_size,
                rule_chunk_overlap=rule_chunk_overlap,
            )
        except Exception as e:
            failed_groups.add(gidx)
            LOGGER.error("处理失败：%s group=%d", repr(e), gidx)
            processed_groups += 1
            return
        inserted_docs += int(res.get("inserted", 0))
        processed_groups += 1

        if processed_groups % batch_size == 0 or processed_groups == total_groups:
            collection_count = _count_collection_rows(collection)
            LOGGER.info(
                "批处理进度：%d/%d，累计插入=%d，集合文档数=%s",
                processed_groups,
                total_groups,
                inserted_docs,
                collection_count,
            )
            print(
                json.dumps(
                    {
                        "progress": f"{processed_groups}/{total_groups}",
                        "inserted_docs": inserted_docs,
                        "collection_docs": collection_count,
                    },
                    ensure_ascii=False,
                )
            )

    async def submit(gidx: int, doc_text: str, id_list: Sequence[str]) -> None:
        async with semaphore:
            await process_one(gidx, doc_text, id_list)

    tasks = [asyncio.create_task(submit(g, t, ids)) for g, t, ids in groups]
    await asyncio.gather(*tasks, return_exceptions=True)

    collection_count = _count_collection_rows(collection)
    LOGGER.info(
        "MiniWiki 处理完成：组数=%d 插入段落数=%d 集合文档数=%s 失败组数=%d",
        total_groups,
        inserted_docs,
        collection_count,
        len(failed_groups),
    )
    return {
        "groups": total_groups,
        "inserted": inserted_docs,
        "collection_docs": collection_count,
        "failed_groups": sorted(list(failed_groups)),
        "qa_total": len(qa_items),
        "corpus_total": len(corpus_items),
        "group_size": max(1, int(group_size)),
    }


def _count_collection_rows(collection: str) -> int:
    try:
        from pymilvus import connections, Collection
        alias = "mw_cnt"
        if not connections.has_connection(alias):
            connections.connect(alias=alias, host="127.0.0.1", port="19530")
        coll = Collection(collection, using=alias)
        return int(coll.num_entities)
    except Exception:
        try:
            from pymilvus import MilvusClient
            c = MilvusClient(uri="http://127.0.0.1:19530")
            info = c.describe_collection(collection)
            if isinstance(info, dict):
                for key in ("num_rows", "num_entities", "row_count", "rowCount"):
                    if key in info:
                        return int(info.get(key) or 0)
        except Exception:
            return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MiniWiki 批量增强入库（corpus 每 75 条合并为一文档）")
    parser.add_argument("--corpus", required=True, help="corpus jsonl 路径（包含 passage,id）")
    parser.add_argument("--qa", required=True, help="qa jsonl 路径（包含 question,answer,id）")
    parser.add_argument("--group_size", type=int, default=75, help="合并组大小（默认75）")
    parser.add_argument("--batch-size", type=int, default=8, help="并发批大小（默认8）")
    parser.add_argument("--collection", type=str, default="miniwiki", help="Milvus 集合名")
    parser.add_argument("--buffer_size", type=int, default=1, help="语义切块 buffer_size")
    parser.add_argument("--threshold", type=int, default=95, help="语义切块 breakpoint_percentile_threshold")
    parser.add_argument("--rule-chunk-size", type=int, default=2000, help="规则切块 chunk_size（仅在配置启用时生效）")
    parser.add_argument("--rule-chunk-overlap", type=int, default=0, help="规则切块 overlap（仅在配置启用时生效）")
    args = parser.parse_args()

    async def _run():
        summary = await run_miniwiki(
            corpus_jsonl_path=args.corpus,
            qa_jsonl_path=args.qa,
            group_size=args.group_size,
            batch_size=args.batch_size,
            collection=args.collection,
            buffer_size=args.buffer_size,
            threshold=args.threshold,
            rule_chunk_size=args.rule_chunk_size,
            rule_chunk_overlap=args.rule_chunk_overlap,
        )
        print(json.dumps(summary, ensure_ascii=False))

    asyncio.run(_run())


