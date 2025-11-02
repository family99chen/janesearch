import asyncio
import json
import re
import time
import hashlib
from functools import partial
from typing import Optional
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
MODEL_NAME = "gpt-4o-mini"


def _load_prompt_templates():
    defaults = {
        "system": (
            "You are a financial RAG pruning assistant. Return ONLY the pruned text (plain text), no explanation. "
            "Goal: analyze the retrieved text chunk together with a sub-query and the original user query; "
            "remove sentences/paragraphs that are irrelevant to the sub-query and unhelpful to answer the original query. "
            "Keep the remaining content order; keep essential numbers, entities, and line items; prefer cash-flow related items when applicable. "
            "If nothing relevant remains, return an empty string. Output must be plain text only."
        ),
        "instructions": (
            "- Remove lines/paragraphs that are irrelevant to the sub-query or do not help answer the original query.\n"
            "- Keep numeric facts (amounts, dates, units), financial line items (e.g., cash flow statement rows), companies, and policy/organization mentions that relate to the sub-query.\n"
            "- Return ONLY the pruned text, no commentary, no code fence."
        ),
    }
    try:
        p = Path(__file__).with_name("prompt.yaml")
        if p.exists():
            try:
                import yaml  # type: ignore
                data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                sec = data.get("pruning", {}) or {}
                defaults["system"] = sec.get("system", defaults["system"]) or defaults["system"]
                defaults["instructions"] = sec.get("instructions", defaults["instructions"]) or defaults["instructions"]
            except Exception:
                pass
    except Exception:
        pass
    return defaults


try:
    from jane_augment_model.logger import get_logger
except Exception:
    try:
        from ..jane_augment_model.logger import get_logger  # 同仓库运行时
    except Exception:  # 脚本直跑兜底
        from pathlib import Path
        import sys
        ROOT = Path(__file__).resolve().parents[1]
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from jane_augment_model.logger import get_logger  # type: ignore

LOGGER = get_logger("pruning")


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


def _build_messages(text: str, subquery: str, original_query: str) -> list:
    prompts = _load_prompt_templates()
    system_prompt = prompts["system"]
    instructions = prompts["instructions"]

    user_prompt = (
        "Original Query:\n{oq}\n\n"
        "Sub-Query (focus):\n{sq}\n\n"
        "Retrieved Text (prune this):\n{text}\n\n"
        "Instructions:\n"
        "{instr}"
    ).format(oq=original_query, sq=subquery, text=text, instr=instructions)

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _clean_model_text(s: str) -> str:
    s = s.strip()
    # 去掉常见的三引号/代码块包裹
    s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
    s = re.sub(r"\n?```$", "", s)
    return s.strip()


async def prune_text(
    text: str,
    subquery: str,
    original_query: str,
    *,
    timeout: float = 30.0,
) -> str:
    """基于 subquery 与原始 query 对检索文本做裁剪，返回保留后的纯文本。"""
    url = f"{API_BASE}/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": _build_messages(text, subquery, original_query),
        "temperature": 0.0,
        "top_p": 0.9,
        "n": 1,
        "stream": False,
    }

    start_time = time.monotonic()
    t_sha1 = hashlib.sha1(text.encode("utf-8")).hexdigest()
    sq_sha1 = hashlib.sha1(subquery.encode("utf-8")).hexdigest()

    for attempt in range(1, 4):
        try:
            LOGGER.info(
                "pruning send attempt=%d model=%s t_len=%d sq_len=%d t_sha1=%s sq_sha1=%s",
                attempt,
                MODEL_NAME,
                len(text),
                len(subquery),
                t_sha1,
                sq_sha1,
            )
            data = await _post_json_async(url, payload, timeout=timeout)
            duration_ms = int((time.monotonic() - start_time) * 1000)
            usage = data.get("usage", {}) if isinstance(data, dict) else {}
            LOGGER.info(
                "pruning success attempt=%d id=%s duration_ms=%d tokens[prompt=%s,completion=%s,total=%s]",
                attempt,
                data.get("id", ""),
                duration_ms,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            )
        except (HTTPError, URLError, TimeoutError) as e:
            LOGGER.error(
                "pruning network error attempt=%d t_len=%d sq_len=%d err=%s",
                attempt,
                len(text),
                len(subquery),
                repr(e),
            )
            if attempt >= 3:
                return ""
            continue
        except Exception as e:
            LOGGER.error(
                "pruning unknown error attempt=%d t_len=%d sq_len=%d err=%s",
                attempt,
                len(text),
                len(subquery),
                repr(e),
            )
            if attempt >= 3:
                return ""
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
            LOGGER.warning("pruning empty content attempt=%d", attempt)
            if attempt >= 3:
                return ""
            continue

        pruned = _clean_model_text(content)
        if not pruned:
            LOGGER.warning("pruning cleaned empty attempt=%d", attempt)
            if attempt >= 3:
                return ""
            continue
        return pruned

    return ""


__all__ = ["prune_text"]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prune retrieved text against subquery + original query")
    parser.add_argument("text", nargs="?", help="retrieved text; omit to read from stdin")
    parser.add_argument("--subquery", required=False, default="3M capital expenditure 2018 cash flow")
    parser.add_argument("--query", required=False, default=(
        "What is the FY2018 capital expenditure amount (in USD millions) for 3M? "
        "Give a response to the question by relying on the details shown in the cash flow statement."
    ))
    # 不再限制最大字符数，由模型自行裁剪
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    import sys
    if args.text is None:
        if sys.stdin.isatty():
            sample_text = (
                "Purchases of property, plant and equipment (PP&E) (1,577) (1,373) (1,420) ...\n"
                "Cash Flows from Investing Activities ..."
            )
        else:
            data = sys.stdin.read()
            sample_text = data if data.strip() else ""
    else:
        sample_text = args.text

    async def _run():
        out = await prune_text(sample_text, subquery=args.subquery, original_query=args.query, timeout=args.timeout)
        print(out)

    asyncio.run(_run())


