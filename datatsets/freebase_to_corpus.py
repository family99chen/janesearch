import argparse
import json
import os
import re
from typing import Iterable, List, Tuple

from urllib.parse import urlparse


def load_jsonl(path: str) -> List[dict]:
    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def freebase_key_from_url(url: str) -> str | None:
    try:
        parsed = urlparse(url)
        path = parsed.path
        if path.startswith("/view/"):
            path = path[len("/view/"):]
        if path.startswith("/en/"):
            return path  # like /en/justin_bieber
        if path.startswith("en/"):
            return "/" + path
        # Sometimes URLs are like https://freebase.com/m/xxxxx
        if path.startswith("/m/"):
            return path  # return MID as-is
        return None
    except Exception:
        return None


def generate_aliases_from_key(key: str) -> List[str]:
    # key is like /en/justin_bieber or /m/02mjmr
    if key.startswith("/m/"):
        # No surface form, return MID only
        return [key]

    name = key[len("/en/"):] if key.startswith("/en/") else key
    candidates = set()
    # raw variants
    candidates.add(name)
    candidates.add(name.replace("_", " "))
    candidates.add(name.replace("_", " ").replace("-", " "))
    # Title-case variant
    spaced = name.replace("_", " ").replace("-", " ")
    candidates.add(spaced.title())
    # Handle commas: smith,_john -> John Smith
    if "," in name:
        parts = [p.strip() for p in name.split(",")]
        if len(parts) == 2 and parts[0] and parts[1]:
            candidates.add(f"{parts[1]} {parts[0]}")
    # Remove parentheses content
    candidates.add(re.sub(r"\s*\([^)]*\)$", "", spaced).strip())
    # Also add version with dots removed (e.g., u.s.a.)
    candidates.add(re.sub(r"\.", "", spaced))
    # Lowercase variants
    lower = spaced.lower()
    candidates.add(lower)
    return [c for c in {c.strip(): None for c in candidates}.keys() if c.strip()]


def score_passage(passage: str, aliases: List[str]) -> int:
    if not passage:
        return 0
    text_lower = passage.lower()
    # tokenize passage to avoid substring false positives (e.g., "justin" in "adjusting")
    passage_tokens = re.findall(r"[a-z0-9]+", text_lower)
    if not passage_tokens:
        return 0
    passage_token_set = set(passage_tokens)

    score = 0
    for alias in aliases:
        if not alias:
            continue
        alias_lower = alias.lower()
        alias_tokens = [t for t in re.findall(r"[a-z0-9]+", alias_lower) if len(t) > 2]
        if not alias_tokens:
            continue

        # Phrase match: require word-boundary match of the entire alias (tokens joined by spaces)
        phrase = " ".join(alias_tokens)
        try:
            phrase_hits = len(re.findall(rf"\b{re.escape(phrase)}\b", text_lower))
        except re.error:
            phrase_hits = 0
        if phrase_hits > 0:
            score += phrase_hits * 50

        # Token coverage: reward when all alias tokens are present as whole tokens
        if all(tok in passage_token_set for tok in alias_tokens):
            score += len(alias_tokens) * 10
        else:
            # Partial coverage: small reward for each present token
            for tok in alias_tokens:
                if tok in passage_token_set:
                    score += 3
    return score


def search_corpus_for_entity(corpus: List[dict], aliases: List[str], topk: int) -> List[Tuple[int, dict]]:
    scored: List[Tuple[int, dict]] = []
    for record in corpus:
        passage = record.get("passage") or record.get("text") or ""
        s = score_passage(passage, aliases)
        if s > 0:
            scored.append((s, record))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[: max(0, topk)]


def resolve_freebase_url_to_texts(url: str, corpus_path: str, topk: int = 3) -> List[str]:
    key = freebase_key_from_url(url)
    if key is None:
        return []
    aliases = generate_aliases_from_key(key)
    corpus = load_jsonl(corpus_path)
    top = search_corpus_for_entity(corpus, aliases, topk)
    return [rec.get("passage") or rec.get("text") or "" for _, rec in top]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="输入 Freebase URL，检索并返回本地语料库中最相关的文本"
    )
    parser.add_argument(
        "--corpus",
        type=str,
        default="/home/cz/janesearch/miniwiki/rag_mini_wikipedia_corpus.jsonl",
        help="语料库 JSONL 路径（包含字段 passage 或 text）",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="单次查询的 Freebase URL（如 http://www.freebase.com/view/en/justin_bieber）",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=3,
        help="返回前 K 条最匹配文本",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus_path = os.path.abspath(args.corpus)

    if args.url:
        texts = resolve_freebase_url_to_texts(args.url, corpus_path, args.topk)
        if not texts:
            print("未找到匹配文本。")
        else:
            for i, t in enumerate(texts, 1):
                print(f"[Top{i}] {t}")
        return

    print("交互模式：输入 Freebase URL，按回车检索；输入空行退出。")
    while True:
        try:
            url = input("URL> ").strip()
        except EOFError:
            break
        if not url:
            break
        texts = resolve_freebase_url_to_texts(url, corpus_path, args.topk)
        if not texts:
            print("未找到匹配文本。\n")
        else:
            for i, t in enumerate(texts, 1):
                print(f"[Top{i}] {t}")
            print()


if __name__ == "__main__":
    main()


