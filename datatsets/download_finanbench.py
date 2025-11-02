import argparse
import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional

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


CONTROL_CHARS_RE = re.compile(r"[\u0000-\u001F\u007F]")
FORMAT_CHARS_RE = re.compile(r"[\u200B-\u200D\u2060\uFEFF]")  # zero-width etc.


def clean_text(text: Optional[str], preserve_newlines: bool = False) -> Optional[str]:
    if text is None:
        return None
    # Unicode 规范化
    t = unicodedata.normalize("NFKC", text)
    # 替换常见不可见/格式字符
    t = t.replace("\u00A0", " ")  # NBSP
    t = t.replace("\u00AD", "")   # soft hyphen
    t = FORMAT_CHARS_RE.sub("", t)
    # 去除控制字符（可选择保留换行）
    if preserve_newlines:
        # 暂存换行，再移除控制字符
        t = t.replace("\r\n", "\n").replace("\r", "\n")
        t = CONTROL_CHARS_RE.sub(" ", t)
        # 归一化连续空白但保留换行：先把换行占位，再折叠空白
        placeholder = "<<<__NL__>>>"
        t = t.replace("\n", f" {placeholder} ")
        t = re.sub(r"\s+", " ", t)
        t = re.sub(fr"\s*{placeholder}\s*", "\n", t)
        t = t.strip()
    else:
        # 直接移除控制字符并折叠所有空白为单空格
        t = t.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
        t = CONTROL_CHARS_RE.sub(" ", t)
        t = re.sub(r"\s+", " ", t).strip()
    return t


def clean_evidence_list(evidence: Any, preserve_newlines: bool) -> Any:
    # evidence 预期是 list[dict]，但为稳健起见做容错
    if not isinstance(evidence, list):
        return evidence
    cleaned: List[Dict[str, Any]] = []
    for ev in evidence:
        if not isinstance(ev, dict):
            continue
        ev_out = dict(ev)
        # 常见字段清洗
        for k in ["evidence_text", "evidence_text_full_page", "doc_name"]:
            if k in ev_out and isinstance(ev_out[k], str):
                ev_out[k] = clean_text(ev_out[k], preserve_newlines=preserve_newlines)
        cleaned.append(ev_out)
    return cleaned


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "下载 PatronusAI/financebench 训练集并清洗 evidence 文本，导出为 JSONL"
        )
    )
    parser.add_argument(
        "--out",
        type=str,
        default="/home/cz/janesearch/financebench_train_clean.jsonl",
        help="导出的 JSONL 路径",
    )
    parser.add_argument(
        "--save-raw",
        type=str,
        default=None,
        help="可选：另存原始训练集 JSONL（无需清洗）",
    )
    parser.add_argument(
        "--preserve-newlines",
        action="store_true",
        help="清洗时保留换行（否则折叠为单空格）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="仅处理前 N 条（调试用）",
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

    ds = load_dataset(
        "PatronusAI/financebench",
        split="train",
        cache_dir=args.hf_cache_dir,
    )
    if args.limit is not None:
        ds = ds.select(range(min(args.limit, len(ds))))

    # 可选：保存原始
    if args.save_raw:
        raw_records = [dict(x) for x in ds]
        write_jsonl(raw_records, args.save_raw)

    out_records: List[Dict[str, Any]] = []
    for ex in ds:
        rec: Dict[str, Any] = {
            "financebench_id": ex.get("financebench_id"),
            "company": ex.get("company"),
            "doc_name": ex.get("doc_name"),
            "question_type": ex.get("question_type"),
            "question_reasoning": ex.get("question_reasoning"),
            "domain_question_num": ex.get("domain_question_num"),
            "question": clean_text(ex.get("question"), preserve_newlines=args.preserve_newlines),
            "answer": clean_text(ex.get("answer"), preserve_newlines=args.preserve_newlines),
            "justification": clean_text(ex.get("justification"), preserve_newlines=args.preserve_newlines),
            "dataset_subset_label": ex.get("dataset_subset_label"),
        }
        rec["evidence"] = clean_evidence_list(ex.get("evidence"), preserve_newlines=args.preserve_newlines)
        out_records.append(rec)

    write_jsonl(out_records, args.out)
    print(f"完成：输出 {len(out_records)} 条记录 -> {args.out}")


if __name__ == "__main__":
    main()


