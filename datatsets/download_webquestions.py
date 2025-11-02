import argparse
import json
import os
import sys
import importlib.util
from typing import List, Dict, Any, Set

from datasets import load_dataset


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def write_jsonl(records: List[Dict[str, Any]], output_path: str) -> None:
    ensure_parent_dir(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def import_freebase_module(module_path: str):
    spec = importlib.util.spec_from_file_location("freebase_to_corpus", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块：{module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["freebase_to_corpus"] = module
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "下载 stanfordnlp/web_questions 训练集，并基于 Freebase URL 生成 TopK 语料"
        )
    )
    parser.add_argument(
        "--out-corpus",
        type=str,
        default="/home/cz/janesearch/miniwiki/webquestions_train_corpus.jsonl",
        help="导出的语料 JSONL 路径",
    )
    parser.add_argument(
        "--save-train",
        type=str,
        default=None,
        help="可选：将 WebQuestions 训练集另存为 JSONL（包含 url, question, answers）",
    )
    parser.add_argument(
        "--freebase-module",
        type=str,
        default="/home/cz/janesearch/datatsets/freebase_to_corpus.py",
        help="freebase_to_corpus.py 的路径（用于解析 URL -> 文本）",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        default="/home/cz/janesearch/miniwiki/rag_mini_wikipedia_corpus.jsonl",
        help="被检索的本地语料 JSONL（字段为 passage 或 text）",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="每条 URL 提取的 TopK 文本",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="仅处理前 N 条训练样本（调试用）",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=str,
        default=None,
        help="可选：HuggingFace 数据缓存目录",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1) 下载 WebQuestions 训练集
    ds = load_dataset(
        "stanfordnlp/web_questions",
        split="train",
        cache_dir=args.hf_cache_dir,
    )
    if args.limit is not None:
        ds = ds.select(range(min(args.limit, len(ds))))

    # 可选：另存训练集 JSONL
    if args.save_train:
        train_records = [
            {"url": ex.get("url"), "question": ex.get("question"), "answers": ex.get("answers")}
            for ex in ds
        ]
        write_jsonl(train_records, args.save_train)

    # 2) 导入 freebase_to_corpus 模块，并预加载语料
    fb_module = import_freebase_module(os.path.abspath(args.freebase_module))
    load_jsonl = getattr(fb_module, "load_jsonl")
    freebase_key_from_url = getattr(fb_module, "freebase_key_from_url")
    generate_aliases_from_key = getattr(fb_module, "generate_aliases_from_key")
    search_corpus_for_entity = getattr(fb_module, "search_corpus_for_entity")

    corpus_records = load_jsonl(os.path.abspath(args.corpus))

    # 3) 遍历训练集 URL，检索 TopK 文本，做全局去重
    seen_texts: Set[str] = set()
    out_records: List[Dict[str, Any]] = []
    total_examples = len(ds)
    matched_examples = 0

    for idx, ex in enumerate(ds):
        url = ex.get("url") or ""
        key = freebase_key_from_url(url)
        if not key:
            continue
        aliases = generate_aliases_from_key(key)
        top = search_corpus_for_entity(corpus_records, aliases, args.topk)
        if not top:
            continue
        matched_examples += 1
        for rank, (_, rec) in enumerate(top, start=1):
            text = rec.get("passage") or rec.get("text") or ""
            norm = text.strip()
            if not norm or norm in seen_texts:
                continue
            seen_texts.add(norm)
            out_records.append({
                "passage": text,
                "source_url": url,
                "rank": rank,
            })

    # 4) 写出语料
    write_jsonl(out_records, args.out_corpus)
    print(
        f"完成：总样本 {total_examples}，命中 {matched_examples}，输出唯一语料 {len(out_records)} 条 -> {args.out_corpus}"
    )


if __name__ == "__main__":
    main()


