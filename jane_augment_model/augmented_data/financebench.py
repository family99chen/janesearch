import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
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


LOGGER = get_logger("financebench")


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


def _extract_evidences(sample: Dict[str, Any]) -> List[str]:
    evidences = sample.get("evidence") or []
    out: List[str] = []
    for ev in evidences:
        if not isinstance(ev, dict):
            continue
        text = ev.get("evidence_text_full_page") or ev.get("evidence_text") or ""
        text = str(text).strip()
        if text:
            out.append(text)
    return out


async def _worker(
    text: str,
    extra_tags: Sequence[str],
    collection: str,
    buffer_size: int,
    threshold: int,
    *,
    source_doc_id: str = "",
    source_doc_name: str = "",
    source_company: str = "",
    rule_chunk_size: Optional[int] = None,
    rule_chunk_overlap: Optional[int] = None,
) -> Dict[str, Any]:
    return await process_document(
        text=text,
        extra_tags=list(extra_tags),
        buffer_size=buffer_size,
        breakpoint_percentile_threshold=threshold,
        collection_name=collection,
        source_doc_id=source_doc_id,
        source_doc_name=source_doc_name,
        source_company=source_company,
        rule_chunk_size=rule_chunk_size,
        rule_chunk_overlap=rule_chunk_overlap,
    )


async def run_financebench(
    jsonl_path: str,
    *,
    batch_size: int = 8,
    collection: str = "default",
    buffer_size: int = 1,
    threshold: int = 95,
    rule_chunk_size: int = 2000,
    rule_chunk_overlap: int = 0,
) -> Dict[str, Any]:
    path = Path(jsonl_path).expanduser().resolve()
    samples = _load_jsonl(path)
    LOGGER.info("FinanceBench 加载完成：文件=%s 条目数=%d", str(path), len(samples))

    semaphore = asyncio.Semaphore(max(1, int(batch_size)))
    total_docs = len(samples)
    processed_docs = 0
    inserted_docs = 0
    failed_ids_set: set[str] = set()

    async def process_one(sample: Dict[str, Any]) -> None:
        nonlocal processed_docs, inserted_docs
        fid = str(sample.get("financebench_id", "unknown"))
        company = str(sample.get("company", "")).strip()
        doc_name = str(sample.get("doc_name", "")).strip()
        tags = [t for t in (company, doc_name) if t]
        evidences = _extract_evidences(sample)

        # 打印即将处理的文档id
        LOGGER.info("即将处理文档 financebench_id=%s evidences=%d company=%s doc=%s", fid, len(evidences), company, doc_name)
        print(json.dumps({"processing_id": fid}, ensure_ascii=False))

        # 顺序处理该文档的所有 evidences
        for ev_text in evidences:
            try:
                res = await _worker(
                    text=ev_text,
                    extra_tags=tags,
                    collection=collection,
                    buffer_size=buffer_size,
                    threshold=threshold,
                    source_doc_id=fid,
                    source_doc_name=doc_name,
                    source_company=company,
                    rule_chunk_size=rule_chunk_size,
                    rule_chunk_overlap=rule_chunk_overlap,
                )
            except Exception as e:
                failed_ids_set.add(fid)
                LOGGER.error("处理失败：%s financebench_id=%s", repr(e), fid)
                continue
            inserted_docs += int(res.get("inserted", 0))

        processed_docs += 1
        # 批处理进度：按文档计数
        if processed_docs % batch_size == 0 or processed_docs == total_docs:
            collection_count = _count_collection_rows(collection)
            LOGGER.info(
                "批处理进度：%d/%d，累计插入=%d，集合文档数=%s",
                processed_docs,
                total_docs,
                inserted_docs,
                collection_count,
            )
            print(
                json.dumps(
                    {
                        "progress": f"{processed_docs}/{total_docs}",
                        "inserted_docs": inserted_docs,
                        "collection_docs": collection_count,
                    },
                    ensure_ascii=False,
                )
            )

    async def submit(sample: Dict[str, Any]) -> None:
        async with semaphore:
            await process_one(sample)

    tasks = [asyncio.create_task(submit(s)) for s in samples]
    await asyncio.gather(*tasks, return_exceptions=True)

    collection_count = _count_collection_rows(collection)
    LOGGER.info(
        "FinanceBench 处理完成：文档数=%d 插入段落数=%d 集合文档数=%s 失败条数=%d",
        total_docs,
        inserted_docs,
        collection_count,
        len(failed_ids_set),
    )
    return {
        "samples": total_docs,
        "inserted": inserted_docs,
        "collection_docs": collection_count,
        "failed_ids": sorted(list(failed_ids_set)),
    }


def _count_collection_rows(collection: str) -> int:
    try:
        # 直接用 ORM 统计，避免不同版本字段差异
        from pymilvus import connections, Collection
        alias = "fb_cnt"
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

    parser = argparse.ArgumentParser(description="FinanceBench 批量增强入库")
    parser.add_argument("path", help="jsonl 数据集路径")
    parser.add_argument("--batch-size", type=int, default=8, help="并发批大小（默认8）")
    parser.add_argument("--collection", type=str, default="default", help="Milvus 集合名")
    parser.add_argument("--buffer_size", type=int, default=1, help="语义切块 buffer_size")
    parser.add_argument("--threshold", type=int, default=95, help="语义切块 breakpoint_percentile_threshold")
    parser.add_argument("--rule-chunk-size", type=int, default=2000, help="规则切块 chunk_size（仅在配置启用时生效）")
    parser.add_argument("--rule-chunk-overlap", type=int, default=0, help="规则切块 overlap（仅在配置启用时生效）")
    args = parser.parse_args()

    async def _run():
        summary = await run_financebench(
            args.path,
            batch_size=args.batch_size,
            collection=args.collection,
            buffer_size=args.buffer_size,
            threshold=args.threshold,
            rule_chunk_size=args.rule_chunk_size,
            rule_chunk_overlap=args.rule_chunk_overlap,
        )
        print(json.dumps(summary, ensure_ascii=False))

    asyncio.run(_run())


