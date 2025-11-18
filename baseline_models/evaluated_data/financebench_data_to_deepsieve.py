#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    """读取 JSONL，逐条产出字典。"""
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except Exception:
                print(f"[warn] 第 {idx} 行 JSON 解析失败，已跳过")


def extract_qa(records: Iterable[Dict[str, Any]]) -> List[Dict[str, str]]:
    """抽取 QA 列表，输出 [{'question':..., 'answer':...}, ...]"""
    out: List[Dict[str, str]] = []
    for obj in records:
        q = str(obj.get("question") or obj.get("query") or "").strip()
        a = str(obj.get("answer") or obj.get("gold") or "").strip()
        if not q or not a:
            continue
        qid = str(
            obj.get("financebench_id")
            or obj.get("id")
            or obj.get("qid")
            or obj.get("uid")
            or obj.get("question_id")
            or ""
        ).strip()
        out.append({"question": q, "answer": a, "id": qid})
    return out


def _normalize_text(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n")
    s = "\n".join([t.strip() for t in s.split("\n") if t.strip()])
    return s.strip()


def aggregate_corpus(records: Iterable[Dict[str, Any]]) -> List[Dict[str, str]]:
    """从多种可能的字段聚合出 {title, text} 语料文档。
    默认按“文档级去重与合并”，因此 QA>1 指向同一 doc_name/title 时会合并到更少的文档数。
    支持来源：
      1) 直接文档：{'title','text'} 或 {'doc_name','text'/'doc_text'} 或 {'title','content'}
      2) QA 的 evidence：evidence[*].doc_name + evidence_text_full_page/evidence_text/passages
      3) 其他常见：{'title', 'passages': [str,...]} / {'title','contexts': [...]}
    """
    doc_texts: Dict[str, List[str]] = {}

    def add_piece(title: str, text: str) -> None:
        t = (title or "").strip()
        x = _normalize_text(text or "")
        if not t or not x:
            return
        bucket = doc_texts.setdefault(t, [])
        bucket.append(x)

    # 第一遍：直接语料或 evidence 聚合
    for obj in records:
        # 直接文档
        if "title" in obj and ("text" in obj or "content" in obj):
            add_piece(str(obj.get("title") or ""), str(obj.get("text") or obj.get("content") or ""))
            continue
        if "doc_name" in obj and ("text" in obj or "doc_text" in obj):
            add_piece(str(obj.get("doc_name") or ""), str(obj.get("text") or obj.get("doc_text") or ""))
            continue
        # passages/contexts
        if "title" in obj and ("passages" in obj or "contexts" in obj):
            arr = obj.get("passages") or obj.get("contexts") or []
            if isinstance(arr, list):
                add_piece(str(obj.get("title") or ""), "\n".join([str(x or "") for x in arr]))
            continue
        # 从 QA 的 evidence 聚合
        evs = obj.get("evidence")
        if isinstance(evs, list) and evs:
            for ev in evs:
                if not isinstance(ev, dict):
                    continue
                title = str(ev.get("doc_name") or ev.get("title") or "").strip()
                text = str(ev.get("evidence_text_full_page") or ev.get("evidence_text") or "").strip()
                if not text and "passages" in ev and isinstance(ev["passages"], list):
                    text = "\n".join([str(x or "") for x in ev["passages"]])
                add_piece(title, text)

    # 合并去重
    merged: List[Dict[str, str]] = []
    for title, pieces in doc_texts.items():
        # 去重并合并（同一文档名下的多段文本合并）
        uniq = []
        seen = set()
        for p in pieces:
            if p in seen:
                continue
            seen.add(p)
            uniq.append(p)
        merged_text = _normalize_text("\n\n".join(uniq))
        if merged_text:
            merged.append({"title": title, "text": merged_text})
    return merged


def _extract_text_from_obj(obj: Dict[str, Any]) -> str:
    """尽可能从一条记录中抽出可用正文文本。优先顺序：
    text/doc_text/content > evidence_text_full_page > evidence_text > passages/contexts
    """
    val = str(obj.get("text") or obj.get("doc_text") or obj.get("content") or "").strip()
    if val:
        return _normalize_text(val)
    evs = obj.get("evidence")
    if isinstance(evs, list) and evs:
        # 优先整页
        for ev in evs:
            if isinstance(ev, dict) and ev.get("evidence_text_full_page"):
                return _normalize_text(str(ev["evidence_text_full_page"]))
        for ev in evs:
            if isinstance(ev, dict) and ev.get("evidence_text"):
                return _normalize_text(str(ev["evidence_text"]))
        # passages 兜底
        for ev in evs:
            if isinstance(ev, dict) and isinstance(ev.get("passages"), list):
                return _normalize_text("\n".join([str(x or "") for x in ev["passages"]]))
    # 进一步兜底：顶层 passages/contexts
    for key in ("passages", "contexts"):
        arr = obj.get(key)
        if isinstance(arr, list) and arr:
            return _normalize_text("\n".join([str(x or "") for x in arr]))
    return ""


def build_corpus(records: List[Dict[str, Any]], granularity: str) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """按粒度构建语料。
    granularity:
      - 'doc'（默认）：按文档合并（同 title/doc_name 合并，文档数通常 < QA 数）
      - 'qa'：每条 QA 产出 1 个文档（可确保与 QA 数接近/相等）
      - 'evidence'：每条 evidence 产出 1 个文档（文档数可能 > QA 数）
    返回 (corpus, stats)
    """
    stats = {
        "total_records": len(records),
        "docs_built": 0,
        "skipped_empty_text": 0
    }
    if granularity == "doc":
        corpus = aggregate_corpus(records)
        stats["docs_built"] = len(corpus)
        return corpus, stats

    corpus: List[Dict[str, str]] = []
    if granularity == "qa":
        for i, obj in enumerate(records):
            text = _extract_text_from_obj(obj)
            if not text:
                stats["skipped_empty_text"] += 1
                continue
            base_title = str(obj.get("doc_name") or obj.get("title") or "doc").strip() or "doc"
            qid = str(obj.get("financebench_id") or obj.get("id") or f"idx{i}")
            title = f"{base_title}#qa#{qid}"
            corpus.append({"title": title, "text": text})
        stats["docs_built"] = len(corpus)
        return corpus, stats

    if granularity == "evidence":
        for i, obj in enumerate(records):
            evs = obj.get("evidence")
            if not isinstance(evs, list) or not evs:
                # 没有 evidence 时回退到整条文本
                text = _extract_text_from_obj(obj)
                if not text:
                    stats["skipped_empty_text"] += 1
                    continue
                base_title = str(obj.get("doc_name") or obj.get("title") or "doc").strip() or "doc"
                qid = str(obj.get("financebench_id") or obj.get("id") or f"idx{i}")
                title = f"{base_title}#qa#{qid}"
                corpus.append({"title": title, "text": text})
                continue
            # 每条 evidence 单独产出
            qid = str(obj.get("financebench_id") or obj.get("id") or f"idx{i}")
            base_doc = str(obj.get("doc_name") or obj.get("title") or "doc").strip() or "doc"
            made_any = False
            for j, ev in enumerate(evs):
                if not isinstance(ev, dict):
                    continue
                text = str(ev.get("evidence_text_full_page") or ev.get("evidence_text") or "").strip()
                if not text and isinstance(ev.get("passages"), list):
                    text = "\n".join([str(x or "") for x in ev["passages"]])
                text = _normalize_text(text)
                if not text:
                    continue
                page = str(ev.get("evidence_page_num") or ev.get("page") or "")
                title = f"{base_doc}#p{page}#ev{j}#qa{qid}"
                corpus.append({"title": title, "text": text})
                made_any = True
            if not made_any:
                stats["skipped_empty_text"] += 1
        stats["docs_built"] = len(corpus)
        return corpus, stats

    # 未知粒度时回退 doc
    corpus = aggregate_corpus(records)
    stats["docs_built"] = len(corpus)
    return corpus, stats


def _parse_metadata(meta_val: Any) -> Dict[str, Any]:
    """将 metadata 字段解析为字典（支持字符串/字典/None）。"""
    if isinstance(meta_val, dict):
        return meta_val
    if isinstance(meta_val, str):
        try:
            obj = json.loads(meta_val)
            if isinstance(obj, dict):
                return obj
        except Exception:
            return {"_raw": meta_val}
    return {}


def read_corpus_from_milvus(
    *,
    host: str,
    port: int,
    uri: str,
    token: str,
    collection: str,
    limit: int = 0,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """从 Milvus 读取语料：
    - 文本字段：text
    - 标题：metadata.source_doc_id（若缺失，回退 metadata.source_doc_name / 'doc_{i}'）
    - 返回 (corpus, stats)
    """
    stats = {
        "milvus_connected": 0,
        "milvus_total": 0,
        "docs_built": 0,
        "skipped_empty_text": 0
    }
    try:
        try:
            from pymilvus import connections, Collection  # type: ignore
        except Exception:
            raise RuntimeError("缺少依赖 pymilvus，请先安装：pip install pymilvus")

        # 建立连接（支持 host/port 或 uri/token）
        alias = "ds_fb_conv"
        if uri:
            connections.connect(alias=alias, uri=uri, token=(token or None))
        else:
            connections.connect(alias=alias, host=host or "127.0.0.1", port=str(port or 19530), token=(token or None))
        stats["milvus_connected"] = 1

        col = Collection(collection, using=alias)
        col.load()
        try:
            total = col.num_entities
        except Exception:
            total = 0
        stats["milvus_total"] = int(total or 0)

        # 读取数据：输出 text 与 metadata 字段
        out_fields = ["text", "metadata"]
        # limit=0 表示读取尽可能多（设置一个较大的上限，或用户显式 --milvus_limit）
        max_rows = int(limit) if int(limit) > 0 else max(1, int(total or 200000))
        rows = col.query(expr="", output_fields=out_fields, limit=max_rows)  # type: ignore

        corpus: List[Dict[str, str]] = []
        for i, row in enumerate(rows):
            txt = str(row.get("text") or "").strip()
            if not txt:
                stats["skipped_empty_text"] += 1
                continue
            meta = _parse_metadata(row.get("metadata"))
            title = str(meta.get("source_doc_id") or meta.get("source_doc_name") or f"doc_{i}")
            corpus.append({"title": title, "text": _normalize_text(txt)})
        stats["docs_built"] = len(corpus)
        return corpus, stats
    except Exception as e:
        raise SystemExit(f"[milvus] 读取失败：{e}")


def write_deepsieve_files(
    out_dir: Path,
    dataset_name: str,
    qa: List[Dict[str, str]],
    corpus: List[Dict[str, str]],
    local_profile: str,
    global_profile: str,
) -> Tuple[Path, Path, Path, Path]:
    # 为语料补充稳定的 doc_id（从 1 开始，按写入顺序）
    corpus_with_ids: List[Dict[str, Any]] = []
    for i, doc in enumerate(corpus):
        item: Dict[str, Any] = dict(doc)
        item["doc_id"] = int(i + 1)
        corpus_with_ids.append(item)

    out_dir.mkdir(parents=True, exist_ok=True)
    qa_path = out_dir / f"{dataset_name}.json"
    local_path = out_dir / f"{dataset_name}_corpus_local.json"
    global_path = out_dir / f"{dataset_name}_corpus_global.json"
    profiles_path = out_dir / f"{dataset_name}_corpus_profiles.json"

    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    local_path.write_text(json.dumps(corpus_with_ids, ensure_ascii=False, indent=2), encoding="utf-8")
    global_path.write_text(json.dumps(corpus_with_ids, ensure_ascii=False, indent=2), encoding="utf-8")
    profiles = {"local_profile": local_profile, "global_profile": global_profile}
    profiles_path.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    return qa_path, local_path, global_path, profiles_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FinanceBench JSONL (QA+Corpus) to DeepSieve 4 files")
    parser.add_argument("--input", required=True, help="包含 QA 与语料/证据的 JSONL 文件路径（若 --corpus_source=milvus，则仅用于抽取 QA）")
    parser.add_argument("--dataset", default="finance_bench", help="DeepSieve 数据集名前缀")
    parser.add_argument("--granularity", choices=["doc", "qa", "evidence"], default="doc", help="语料生成粒度")
    parser.add_argument("--corpus_source", choices=["jsonl", "milvus"], default="jsonl", help="语料来源：从 JSONL 提取或从 Milvus 读取")
    parser.add_argument(
        "--outdir",
        default=str(Path(__file__).resolve().parents[1] / "DeepSieve" / "data" / "rag"),
        help="输出目录（默认写入 DeepSieve/data/rag）",
    )
    parser.add_argument(
        "--local_profile",
        default="Local FinanceBench corpus: company filings, 10-K, balance sheets, cash flow statements. Prefer precise extraction.",
        help="local_profile 描述",
    )
    parser.add_argument(
        "--global_profile",
        default="Global knowledge mirrors local corpus in this task. Use local documents; no external sources required.",
        help="global_profile 描述",
    )
    # Milvus 相关
    parser.add_argument("--milvus_collection", default="", help="Milvus collection 名称（当 --corpus_source=milvus 时必填）")
    parser.add_argument("--milvus_host", default="127.0.0.1", help="Milvus 主机（与 --milvus_uri 二选一）")
    parser.add_argument("--milvus_port", type=int, default=19530, help="Milvus 端口")
    parser.add_argument("--milvus_uri", default="", help="Milvus 连接 URI（优先于 host/port）")
    parser.add_argument("--milvus_token", default="", help="Milvus Token（如使用 cloud/鉴权）")
    parser.add_argument("--milvus_limit", type=int, default=0, help="最多读取多少条（0 表示尽可能多）")
    args = parser.parse_args()

    in_path = Path(args.input).resolve()
    out_dir = Path(args.outdir).resolve()
    if not in_path.exists():
        raise SystemExit(f"输入文件不存在: {in_path}")

    # 读取两遍：一遍抽取 QA，一遍聚合语料
    records = list(read_jsonl(in_path))
    qa = extract_qa(records)
    if not qa:
        print("[warn] 未抽取到 QA（question/answer），请检查输入格式")
    if args.corpus_source == "milvus":
        if not args.milvus_collection:
            raise SystemExit("当 --corpus_source=milvus 时，必须指定 --milvus_collection")
        corpus, stats = read_corpus_from_milvus(
            host=args.milvus_host,
            port=args.milvus_port,
            uri=args.milvus_uri,
            token=args.milvus_token,
            collection=args.milvus_collection,
            limit=args.milvus_limit,
        )
    else:
        corpus, stats = build_corpus(records, args.granularity)
    if not corpus:
        print("[warn] 未构建到语料，将使用空列表")

    qa_path, local_path, global_path, profiles_path = write_deepsieve_files(
        out_dir=out_dir,
        dataset_name=args.dataset,
        qa=qa,
        corpus=corpus,
        local_profile=str(args.local_profile),
        global_profile=str(args.global_profile),
    )

    print("[ok] 已写出：")
    print(f"  - {qa_path}")
    print(f"  - {local_path}")
    print(f"  - {global_path}")
    print(f"  - {profiles_path}")
    print("\n[stats] 统计信息：")
    print(f"  - 输入记录数：{stats.get('total_records', 0)}")
    if args.corpus_source == "milvus":
        print("  - 语料来源：Milvus")
        print(f"  - 已连接：{stats.get('milvus_connected', 0)}  总条数估计：{stats.get('milvus_total', 0)}")
    else:
        print("  - 语料来源：JSONL")
        print(f"  - 语料粒度：{args.granularity}")
    print(f"  - 生成语料数：{stats.get('docs_built', 0)}")
    print(f"  - 跳过（空文本）：{stats.get('skipped_empty_text', 0)}")
    print("\n现在可运行 DeepSieve：")
    print(f"  python {Path(__file__).resolve().parents[1] / 'DeepSieve' / 'runner' / 'main_rag_only.py'} "
          f"--dataset {args.dataset} --sample_size 100 --decompose --use_routing --use_reflection")


if __name__ == "__main__":
    main()


