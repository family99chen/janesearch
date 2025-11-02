import argparse
import json
import os
from typing import Iterable, List

from datasets import Dataset, load_dataset


def fetch_qa_dataset(cache_dir: str | None = None) -> Dataset:
    """Load the question-answer subset (split: test)."""
    return load_dataset(
        "rag-datasets/rag-mini-wikipedia",
        "question-answer",
        split="test",
        cache_dir=cache_dir,
    )


def fetch_corpus_dataset(cache_dir: str | None = None) -> Dataset:
    """Load the text-corpus subset (split: passages)."""
    return load_dataset(
        "rag-datasets/rag-mini-wikipedia",
        "text-corpus",
        split="passages",
        cache_dir=cache_dir,
    )


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def write_jsonl(records: Iterable[dict], output_path: str) -> None:
    ensure_parent_dir(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def dataset_to_records(dataset: Dataset, fields: List[str], limit: int | None) -> Iterable[dict]:
    if limit is not None:
        limit = max(0, min(limit, len(dataset)))
        dataset = dataset.select(range(limit))
    for example in dataset:
        yield {key: example.get(key) for key in fields}


def export_qa(output_path: str, limit: int | None, cache_dir: str | None) -> int:
    ds = fetch_qa_dataset(cache_dir)
    fields = ["question", "answer", "id"]
    records = dataset_to_records(ds, fields, limit)
    write_jsonl(records, output_path)
    return len(ds) if limit is None else min(limit, len(ds))


def export_corpus(output_path: str, limit: int | None, cache_dir: str | None) -> int:
    ds = fetch_corpus_dataset(cache_dir)
    fields = ["passage", "id"]
    records = dataset_to_records(ds, fields, limit)
    write_jsonl(records, output_path)
    return len(ds) if limit is None else min(limit, len(ds))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "下载 HuggingFace rag-datasets/rag-mini-wikipedia 的 QA 与语料库子集，并导出为 JSONL"
        )
    )
    parser.add_argument(
        "--subset",
        choices=["qa", "corpus", "both"],
        default="both",
        help="选择要下载的子集：qa、corpus 或 both",
    )
    parser.add_argument(
        "--out-qa",
        default="rag_mini_wikipedia_qa.jsonl",
        help="QA 子集导出的 JSONL 路径",
    )
    parser.add_argument(
        "--out-corpus",
        default="rag_mini_wikipedia_corpus.jsonl",
        help="语料库子集导出的 JSONL 路径",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="可选，仅导出前 N 条（不填则导出全部）",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="可选，HF datasets 缓存目录",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.subset in ("qa", "both"):
        exported = export_qa(args["out_qa"] if isinstance(args, dict) else args.out_qa, args.limit, args.cache_dir)
        print(f"QA 导出完成：{exported} 条 -> {args.out_qa}")

    if args.subset in ("corpus", "both"):
        exported = export_corpus(
            args["out_corpus"] if isinstance(args, dict) else args.out_corpus,
            args.limit,
            args.cache_dir,
        )
        print(f"语料库导出完成：{exported} 条 -> {args.out_corpus}")


if __name__ == "__main__":
    main()


