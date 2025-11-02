import asyncio
import json
import re
import time
import hashlib
from functools import partial
from typing import Iterable, List, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from pathlib import Path


def _load_api_config():
    base = "https://api.zhizengzeng.com/v1"
    key = "sk-zk200fee8578937a24d5206025c1500aaa368ff3f37ca32c"
    try:
        cfg = Path(__file__).with_name("config.yaml")
        if cfg.exists():
            try:
                import yaml  # type: ignore
                data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
                base = data.get("api_base", base)
                key = data.get("api_key", key)
            except Exception:
                for line in cfg.read_text(encoding="utf-8").splitlines():
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k == "api_base" and v:
                        base = v
                    elif k == "api_key" and v:
                        key = v
    except Exception:
        pass
    return base, key

API_BASE, API_KEY = _load_api_config()
MODEL_NAME = "gpt-4o"


def _load_prompt_templates():
    defaults = {
        "system": (
            "You are a query expansion assistant for financial retrieval. Return ONLY a JSON array of strings. "
            "Your goals: (1) analyze complex user queries and identify multiple different search intents; "
            "(2) generate separate, short retrieval queries for different domains/topics; (3) decide quantity by complexity; "
            "(4) include country names when intent involves specific countries, and include ONLY ONE country per query; "
            "(5) expand regional groups (e.g., ASEAN/EU) into specific countries as separate queries; "
            "(6) prefer coarse-grained, noun-based keywords (e.g., organization, company, suppliers, policy); "
            "avoid adjectives/adverbs; avoid ambiguous words like 'demand', 'supply', 'comparison' unless making two-side queries; "
            "(7) if conversation history implies country focus, reflect it."
        ),
        "user_template": (
            "Task: Decompose the user query into up to {max_n} short, retrieval-friendly sub-queries.\n"
            "Constraints: each sub-query <= 12 words; avoid punctuation and stopwords where possible; one country per query when relevant;\n"
            "Return ONLY a JSON array of strings. No explanations.\n\n"
            "User Query:\n{q}\n\n"
            "Conversation Hints (optional):\n{hist}\n"
        ),
    }
    try:
        p = Path(__file__).with_name("prompt.yaml")
        if p.exists():
            try:
                import yaml  # type: ignore
                data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                sec = data.get("queryexpansion", {}) or {}
                defaults["system"] = sec.get("system", defaults["system"]) or defaults["system"]
                defaults["user_template"] = sec.get("user_template", defaults["user_template"]) or defaults["user_template"]
            except Exception:
                pass
    except Exception:
        pass
    return defaults


try:
    from jane_augment_model.logger import get_logger
except Exception:
    try:
        from ..jane_augment_model.logger import get_logger  # when running from sibling package
    except Exception:
        # 脚本直跑：把项目根目录加入 sys.path，再用包路径导入
        from pathlib import Path
        import sys
        ROOT = Path(__file__).resolve().parents[1]
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from jane_augment_model.logger import get_logger  # type: ignore

LOGGER = get_logger("queryexpansion")


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = Request(
        url=url,
        data=body,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8"))


async def _post_json_async(url: str, payload: dict, timeout: float) -> dict:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(_post_json, url, payload, timeout))


def _build_messages(query: str, history: Optional[Sequence[str]], max_subqueries: int) -> list:
    prompts = _load_prompt_templates()
    system_prompt = prompts["system"]

    history_text = "\n".join([f"- {h}" for h in (history or [])])
    user_template = prompts["user_template"]
    user_prompt = user_template.format(max_n=max_subqueries, q=query, hist=history_text)

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _parse_list_from_content(content: str, max_items: int) -> List[str]:
    def clean(items_iter: Iterable[str]) -> List[str]:
        cleaned: List[str] = []
        for t in items_iter:
            if not isinstance(t, str):
                continue
            s = t.strip().strip("，,.;。:：|/")
            if not s:
                continue
            if s in cleaned:
                continue
            cleaned.append(s)
            if len(cleaned) >= max_items:
                break
        return cleaned

    try:
        value = json.loads(content)
        if isinstance(value, list):
            return clean(value)
    except Exception:
        pass

    match = re.search(r"\[[\s\S]*?\]", content)
    if match:
        candidate = match.group(0)
        try:
            return clean(json.loads(candidate))
        except Exception:
            try:
                normalized = candidate.replace("'", '"')
                return clean(json.loads(normalized))
            except Exception:
                pass

    parts = re.split(r"[\n,，;；|/]+", content)
    return clean(parts)


async def expand_query(
    query: str,
    *,
    history: Optional[Sequence[str]] = None,
    max_subqueries: int = 6,
    timeout: float = 30.0,
) -> List[str]:
    """将用户查询扩展为多个适合检索的短句。"""
    url = f"{API_BASE}/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": _build_messages(query, history, max_subqueries=max_subqueries),
        "temperature": 0.2,
        "top_p": 0.9,
        "n": 1,
        "stream": False,
    }

    start_time = time.monotonic()
    q_sha1 = hashlib.sha1(query.encode("utf-8")).hexdigest()

    for attempt in range(1, 4):
        try:
            LOGGER.info(
                "query.expand sending attempt=%d model=%s q_len=%d q_sha1=%s",
                attempt,
                MODEL_NAME,
                len(query),
                q_sha1,
            )
            data = await _post_json_async(url, payload, timeout=timeout)
            duration_ms = int((time.monotonic() - start_time) * 1000)
            usage = data.get("usage", {}) if isinstance(data, dict) else {}
            LOGGER.info(
                "query.expand success attempt=%d model=%s id=%s duration_ms=%d q_len=%d q_sha1=%s tokens[prompt=%s,completion=%s,total=%s]",
                attempt,
                data.get("model", MODEL_NAME),
                data.get("id", ""),
                duration_ms,
                len(query),
                q_sha1,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            )
        except (HTTPError, URLError, TimeoutError) as e:
            LOGGER.error(
                "query.expand network error attempt=%d q_len=%d q_sha1=%s err=%s",
                attempt,
                len(query),
                q_sha1,
                repr(e),
            )
            if attempt >= 3:
                return []
            continue
        except Exception as e:
            LOGGER.error(
                "query.expand unknown error attempt=%d q_len=%d q_sha1=%s err=%s",
                attempt,
                len(query),
                q_sha1,
                repr(e),
            )
            if attempt >= 3:
                return []
            continue

        content = ""
        try:
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
        except Exception:
            content = ""

        if not content:
            LOGGER.warning(
                "query.expand empty content attempt=%d q_len=%d q_sha1=%s",
                attempt,
                len(query),
                q_sha1,
            )
            if attempt >= 3:
                return []
            continue
        else:
            LOGGER.info(
                "query.expand received content attempt=%d content_len=%d",
                attempt,
                len(content),
            )

        subqueries = _parse_list_from_content(content, max_items=max_subqueries)
        if not subqueries:
            LOGGER.warning(
                "query.expand parsed empty attempt=%d q_len=%d q_sha1=%s",
                attempt,
                len(query),
                q_sha1,
            )
            if attempt >= 3:
                return []
            continue

        LOGGER.info(
            "query.expand parsed count=%d q_len=%d q_sha1=%s",
            len(subqueries),
            len(query),
            q_sha1,
        )

        # 确保原始 query 也作为一条 subquery 返回（去重不区分大小写）
        orig = (query or "").strip()
        if orig:
            lowered = [s.lower() for s in subqueries]
            if orig.lower() not in lowered:
                subqueries.append(orig)
                LOGGER.info("query.expand appended original query as subquery; new_count=%d", len(subqueries))
        return subqueries

    return []


__all__ = ["expand_query"]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Query Expansion (financial retrieval)")
    parser.add_argument("query", nargs="?", help="user query; if omitted, read from stdin")
    parser.add_argument("--max_n", type=int, default=6)
    args = parser.parse_args()

    import sys
    if args.query is None:
        default_q = (
            "What is the FY2018 capital expenditure amount (in USD millions) for 3M? "
            "Give a response to the question by relying on the details shown in the cash flow statement."
        )
        if sys.stdin.isatty():
            args.query = default_q
        else:
            _stdin = sys.stdin.read()
            args.query = _stdin.strip() if _stdin and _stdin.strip() else default_q

    async def _run():
        LOGGER.info("query.expand start q_len=%d", len(args.query))
        subs = await expand_query(args.query, history=None, max_subqueries=args.max_n)
        LOGGER.info("query.expand done parsed=%d", len(subs))
        print(json.dumps(subs, ensure_ascii=False))

    asyncio.run(_run())


