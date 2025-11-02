#!/usr/bin/env python3
"""
通用 QA 数据下载脚本（首批支持：Natural Questions、WebQuestions）。

特性：
- 统一 CLI：选择数据集、分割、样本数、输出格式（jsonl/parquet）、输出目录
- 多数据源回退：优先直接数据集，其次使用常见镜像/派生（如 KILT 版本）
- 统一 Schema 输出：{id, question, answers[list[str]], dataset, source_split, meta}
- 可扩展：新增数据集只需实现 Downloader 子类并注册

依赖：datasets, numpy（将自动提示安装）
"""

import argparse
import os
import sys
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def ensure_packages():
    try:
        import datasets  # noqa: F401
        import numpy  # noqa: F401
    except Exception:
        print("[INFO] 正在安装依赖: datasets numpy pyarrow", file=sys.stderr)
        try:
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets", "numpy", "pyarrow"])  # noqa: S603,S607
        except Exception as exc:
            print("[ERROR] 自动安装依赖失败，请手动执行: pip install datasets numpy pyarrow", file=sys.stderr)
            print(f"[DETAIL] {exc}", file=sys.stderr)
            sys.exit(1)


ensure_packages()
from datasets import Dataset, DatasetDict, IterableDataset, load_dataset  # type: ignore


# =============== 工具函数 ===============

def to_list_str(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        result: List[str] = []
        for v in value:
            if isinstance(v, str):
                result.append(v)
            elif isinstance(v, dict):
                # 常见: {"text": [..]} 或 {"answer": ".."}
                if "text" in v and isinstance(v["text"], (list, tuple)):
                    result.extend([str(x) for x in v["text"]])
                elif "answer" in v:
                    result.append(str(v["answer"]))
            else:
                result.append(str(v))
        # 去重保序
        seen = set()
        uniq = []
        for x in result:
            if x not in seen:
                seen.add(x)
                uniq.append(x)
        return uniq
    if isinstance(value, dict):
        if "text" in value and isinstance(value["text"], (list, tuple)):
            return [str(x) for x in value["text"]]
        if "answers" in value:
            return to_list_str(value["answers"])  # type: ignore[index]
        if "answer" in value:
            return [str(value["answer"])]
    return [str(value)]


def save_jsonl(records: Iterable[Dict[str, Any]], path: str) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for obj in records:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            count += 1
    return count


def save_parquet(ds: Dataset, path: str) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds.to_parquet(path)
    return ds.num_rows


# =============== 抽象下载器 ===============

@dataclass
class LoadAttempt:
    dataset_id: str
    subset: Optional[str] = None


class BaseDownloader:
    key: str = "base"
    attempts: Sequence[LoadAttempt] = ()

    def load(self, split: str) -> Dataset | IterableDataset:
        last_exc: Optional[Exception] = None
        for attempt in self.attempts:
            try:
                if attempt.subset:
                    return load_dataset(attempt.dataset_id, attempt.subset, split=split)  # type: ignore[return-value]
                return load_dataset(attempt.dataset_id, split=split)  # type: ignore[return-value]
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        raise RuntimeError(f"加载失败（{self.key}）：{last_exc}")

    def standardize(self, example: Dict[str, Any], split: str) -> Dict[str, Any]:
        raise NotImplementedError

    def postprocess(self, ds: Dataset | IterableDataset, split: str) -> Dataset | IterableDataset:
        return ds


# =============== 数据集实现 ===============

class NaturalQuestionsDownloader(BaseDownloader):
    key = "nq"
    # 按常见可用顺序尝试：
    attempts = (
        LoadAttempt("natural_questions", None),            # 直接 NQ（若可用）
        LoadAttempt("natural_questions_open", None),       # NQ-Open 变体
        LoadAttempt("kilt_tasks", "nq"),                  # KILT 版本
    )

    def standardize(self, example: Dict[str, Any], split: str) -> Dict[str, Any]:
        q = example.get("question") or example.get("input") or example.get("title") or ""
        # 常见字段名：answers / answer / annotations / output
        answers = (
            example.get("answers")
            or example.get("answer")
            or example.get("annotations")
            or example.get("output")
            or []
        )
        ans_list = to_list_str(answers)
        ex_id = (
            example.get("id")
            or example.get("_id")
            or example.get("example_id")
            or example.get("qid")
            or example.get("question_id")
        )
        # meta 保留原始字段，避免信息丢失
        meta = {k: v for k, v in example.items() if k not in {"question", "answers", "answer"}}
        return {
            "id": str(ex_id) if ex_id is not None else "",
            "question": str(q),
            "answers": ans_list,
            "dataset": self.key,
            "source_split": split,
            "meta": meta,
        }


class WebQuestionsDownloader(BaseDownloader):
    key = "webquestions"
    attempts = (
        LoadAttempt("web_questions", None),                # 直接 WebQuestions
        LoadAttempt("kilt_tasks", "wq"),                   # KILT 版本（又名 WebQuestions）
    )

    def standardize(self, example: Dict[str, Any], split: str) -> Dict[str, Any]:
        q = example.get("question") or example.get("input") or example.get("utterance") or ""
        answers = example.get("answers") or example.get("answer") or example.get("targetValue") or example.get("output") or []
        ans_list = to_list_str(answers)
        ex_id = example.get("id") or example.get("_id") or example.get("question_id") or example.get("qid")
        meta = {k: v for k, v in example.items() if k not in {"question", "answers", "answer"}}
        return {
            "id": str(ex_id) if ex_id is not None else "",
            "question": str(q),
            "answers": ans_list,
            "dataset": self.key,
            "source_split": split,
            "meta": meta,
        }


DOWNLOADER_REGISTRY: Dict[str, BaseDownloader] = {
    NaturalQuestionsDownloader.key: NaturalQuestionsDownloader(),
    WebQuestionsDownloader.key: WebQuestionsDownloader(),
}


# ---- rag-datasets/rag-mini-wikipedia（含 QA 与 Corpus 两个子集） ----

class RagMiniWikipediaQADownloader(BaseDownloader):
    """QA 子集：subset='question-answer'，常见只有 test split。

    字段：question, answer, id
    参考数据集卡片: https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia
    """

    key = "rag_mini_wikipedia_qa"
    attempts = (
        LoadAttempt("rag-datasets/rag-mini-wikipedia", "question-answer"),
    )

    def standardize(self, example: Dict[str, Any], split: str) -> Dict[str, Any]:
        q = example.get("question") or example.get("input") or ""
        answers = example.get("answer") or example.get("answers") or []
        ans_list = to_list_str(answers)
        ex_id = example.get("id")
        meta = {k: v for k, v in example.items() if k not in {"question", "answer", "answers", "id"}}
        return {
            "id": str(ex_id) if ex_id is not None else "",
            "question": str(q),
            "answers": ans_list,
            "dataset": self.key,
            "source_split": split,
            "meta": meta,
        }


class RagMiniWikipediaCorpusDownloader(BaseDownloader):
    """Corpus 子集：subset='text-corpus'，常见只有 test split。

    字段：text, id（可能还有 title 等）。
    输出 Schema：{id, text, dataset, source_split, meta}
    """

    key = "rag_mini_wikipedia_corpus"
    attempts = (
        LoadAttempt("rag-datasets/rag-mini-wikipedia", "text-corpus"),
    )

    def load(self, split: str) -> Dataset | IterableDataset:
        """该子集实际可用 split 为 'passages'。
        若用户传入 train/validation/test，则自动映射为 passages。
        """
        try:
            return super().load(split)
        except Exception as exc:
            if split in {"train", "validation", "test"}:
                try:
                    return load_dataset(self.attempts[0].dataset_id, self.attempts[0].subset, split="passages")  # type: ignore[return-value]
                except Exception as exc2:  # noqa: BLE001
                    raise RuntimeError(f"加载失败（{self.key}）：{exc2}")
            raise RuntimeError(f"加载失败（{self.key}）：{exc}")

    def standardize(self, example: Dict[str, Any], split: str) -> Dict[str, Any]:
        text = example.get("text") or ""
        ex_id = example.get("id")
        meta = {k: v for k, v in example.items() if k not in {"text", "id"}}
        return {
            "id": str(ex_id) if ex_id is not None else "",
            "text": str(text),
            "dataset": self.key,
            "source_split": split,
            "meta": meta,
        }


# 注册新数据集
DOWNLOADER_REGISTRY.update({
    RagMiniWikipediaQADownloader.key: RagMiniWikipediaQADownloader(),
    RagMiniWikipediaCorpusDownloader.key: RagMiniWikipediaCorpusDownloader(),
})


def list_available_keys() -> List[str]:
    return list(DOWNLOADER_REGISTRY.keys()) + ["all"]


def get_splits(user_splits: Optional[str]) -> List[str]:
    if not user_splits:
        return ["train", "validation", "test"]
    return [s.strip() for s in user_splits.split(",") if s.strip()]


def maybe_select_sample(ds: Dataset | IterableDataset, sample_size: Optional[int]) -> Dataset | IterableDataset:
    if not sample_size or sample_size <= 0:
        return ds
    # 仅对非流式数据集裁剪
    if isinstance(ds, Dataset):
        n = min(sample_size, ds.num_rows)
        return ds.select(range(n))
    # 流式：手动截断
    from itertools import islice
    return IterableDataset.from_generator(lambda: islice(ds, sample_size))  # type: ignore[arg-type]


def export_split(
    downloader: BaseDownloader,
    split: str,
    out_dir: str,
    fmt: str,
    sample_size: Optional[int],
    overwrite: bool,
) -> Tuple[str, int]:
    ds = downloader.load(split)
    ds = downloader.postprocess(ds, split)

    # 标准化 schema
    def generator() -> Iterable[Dict[str, Any]]:
        for ex in ds:
            yield downloader.standardize(ex, split)

    std_ds: Dataset | IterableDataset
    try:
        # 若可转换成 in-memory Dataset（更快的保存）
        std_ds = Dataset.from_generator(generator)  # type: ignore[assignment]
    except Exception:
        std_ds = IterableDataset.from_generator(generator)  # type: ignore[assignment]

    std_ds = maybe_select_sample(std_ds, sample_size)

    os.makedirs(out_dir, exist_ok=True)
    base = f"{downloader.key}_{split}"
    out_path = os.path.join(out_dir, base + (".jsonl" if fmt == "jsonl" else ".parquet"))
    if os.path.exists(out_path) and not overwrite:
        print(f"[SKIP] 已存在: {out_path}")
        # 读取行数（粗略处理）
        if fmt == "jsonl":
            with open(out_path, "r", encoding="utf-8") as f:
                num = sum(1 for _ in f)
        else:
            dsl = Dataset.from_parquet(out_path)
            num = dsl.num_rows
        return out_path, num

    if fmt == "jsonl":
        # 将数据集转为迭代器导出
        num_rows = save_jsonl((ex for ex in std_ds), out_path)
    else:
        if not isinstance(std_ds, Dataset):
            # 需要先物化
            std_ds = Dataset.from_generator(lambda: (ex for ex in std_ds))  # type: ignore[assignment]
        num_rows = save_parquet(std_ds, out_path)

    return out_path, num_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 QA 数据集（NQ/WebQuestions），统一导出格式")
    parser.add_argument("--dataset", choices=list_available_keys(), default="all", help="选择数据集或 all")
    parser.add_argument("--splits", type=str, default="train,validation,test", help="逗号分隔的分割名")
    parser.add_argument("--outdir", type=str, default=os.path.abspath("./qa_datasets"), help="输出目录")
    parser.add_argument("--format", choices=["jsonl", "parquet"], default="jsonl", help="导出格式")
    parser.add_argument("--sample-size", type=int, default=1000, help="每个 split 导出样本数（<=0 表示全部）")
    parser.add_argument("--overwrite", action="store_true", help="若输出已存在则覆盖")
    args = parser.parse_args()

    tasks: List[BaseDownloader] = []
    if args.dataset == "all":
        tasks = list(DOWNLOADER_REGISTRY.values())
    else:
        tasks = [DOWNLOADER_REGISTRY[args.dataset]]

    splits = get_splits(args.splits)
    print(f"数据集: {[t.key for t in tasks]} | 分割: {splits} | 输出: {args.outdir} | 格式: {args.format}")
    print(f"样本数/分割: {args.sample_size} | 覆盖: {args.overwrite}")

    for dl in tasks:
        for split in splits:
            try:
                out_path, n = export_split(
                    downloader=dl,
                    split=split,
                    out_dir=args.outdir,
                    fmt=args.format,
                    sample_size=args.sample_size,
                    overwrite=args.overwrite,
                )
                print(f"[OK] {dl.key}:{split} -> {out_path} ({n} 行)")
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] 跳过 {dl.key}:{split} | {exc}")

    print("完成。")


if __name__ == "__main__":
    main()


