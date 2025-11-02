import asyncio
import json
import re
import time
import hashlib
from functools import partial
from typing import Iterable, List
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

try:
    from jane_augment_model.logger import get_logger
except Exception:
    try:
        from .logger import get_logger
    except Exception:
        from logger import get_logger

LOGGER = get_logger("paragraphtags")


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


def _load_prompt_templates():
    defaults = {
        "system": (
            "You are a precise paragraph tag extractor. Return ONLY a JSON array of 2-3 strings, "
            "no extra text. Each tag should be concise (<= 20 characters), avoid punctuation, and reflect: "
            "(a) a title-like summary of the paragraph, (b) the paragraph's main gist, and (c) the key subject(s)/entity(ies). "
            "Prefer 3 tags when sufficient information exists; otherwise return 2."
        ),
        "user_template": (
            "From the paragraph below, extract 2-3 tags covering: a title-like summary, the main gist, "
            "and the involved subject(s)/entity(ies). Return ONLY a JSON array of strings.\n\n"
            "Paragraph:\n{text}"
        ),
    }
    try:
        p = Path(__file__).with_name("prompt.yaml")
        if p.exists():
            try:
                import yaml  # type: ignore
                data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                sec = data.get("paragraphtags", {}) or {}
                defaults["system"] = sec.get("system", defaults["system"]) or defaults["system"]
                defaults["user_template"] = sec.get("user_template", defaults["user_template"]) or defaults["user_template"]
            except Exception:
                pass
    except Exception:
        pass
    return defaults


def _build_messages(text: str) -> list:
    prompts = _load_prompt_templates()
    system_prompt = prompts["system"]
    user_prompt = prompts["user_template"].format(text=text)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _parse_tags_from_content(content: str, max_tags: int = 3) -> List[str]:
    def clean(tags_iter: Iterable[str]) -> List[str]:
        cleaned: List[str] = []
        for t in tags_iter:
            if not isinstance(t, str):
                continue
            s = t.strip().strip("，,.;。:：|/")
            if not s:
                continue
            if s in cleaned:
                continue
            cleaned.append(s)
            if len(cleaned) >= max_tags:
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


DEFAULT_DEBUG_TEXT = (
    "Quarterly revenue increased 12% year-over-year driven by subscription growth, "
    "with strong performance in the Digital Media segment (Creative Cloud and Document Cloud)."
)


async def generate_paragraph_tags(text: str, timeout: float = 30.0) -> List[str]:
    url = f"{API_BASE}/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": _build_messages(text),
        "temperature": 0.2,
        "top_p": 0.9,
        "n": 1,
        "stream": False,
    }

    start_time = time.monotonic()
    text_sha1 = hashlib.sha1(text.encode("utf-8")).hexdigest()

    # 最多三次重试（包括首次），在异常或空标签时触发
    for attempt in range(1, 4):
        try:
            data = await _post_json_async(url, payload, timeout=timeout)
            duration_ms = int((time.monotonic() - start_time) * 1000)
            usage = data.get("usage", {}) if isinstance(data, dict) else {}
            LOGGER.info(
                "paragraph success attempt=%d model=%s id=%s duration_ms=%d text_len=%d text_sha1=%s tokens[prompt=%s,completion=%s,total=%s]",
                attempt,
                data.get("model", MODEL_NAME),
                data.get("id", ""),
                duration_ms,
                len(text),
                text_sha1,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            )
        except (HTTPError, URLError, TimeoutError) as e:
            duration_ms = int((time.monotonic() - start_time) * 1000)
            LOGGER.error(
                "paragraph error network attempt=%d duration_ms=%d text_len=%d text_sha1=%s err=%s",
                attempt,
                duration_ms,
                len(text),
                text_sha1,
                repr(e),
            )
            if attempt >= 3:
                return []
            continue
        except Exception as e:
            duration_ms = int((time.monotonic() - start_time) * 1000)
            LOGGER.error(
                "paragraph error unknown attempt=%d duration_ms=%d text_len=%d text_sha1=%s err=%s",
                attempt,
                duration_ms,
                len(text),
                text_sha1,
                repr(e),
            )
            if attempt >= 3:
                return []
            continue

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
                "paragraph empty content attempt=%d model=%s text_len=%d text_sha1=%s",
                attempt,
                MODEL_NAME,
                len(text),
                text_sha1,
            )
            if attempt >= 3:
                return []
            continue

        tags = _parse_tags_from_content(content, max_tags=3)
        if not tags:
            LOGGER.warning("paragraph parsed empty tags attempt=%d text_len=%d", attempt, len(text))
            if attempt >= 3:
                return []
            continue

        LOGGER.info("paragraph parsed tags count=%d text_len=%d", len(tags), len(text))
        return tags

    return []


__all__ = ["generate_paragraph_tags"]


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Test paragraph tag generation")
    parser.add_argument("text", nargs="?", help="Input text. If omitted, read from stdin or use default.")
    parser.add_argument("--timeout", type=float, default=30.0, help="Request timeout seconds")
    args = parser.parse_args()

    if args.text is not None:
        input_text = args.text
    else:
        if sys.stdin.isatty():
            input_text = DEFAULT_DEBUG_TEXT
        else:
            _stdin = sys.stdin.read()
            input_text = _stdin if _stdin.strip() else DEFAULT_DEBUG_TEXT

    async def _run_once() -> None:
        tags = await generate_paragraph_tags(input_text, timeout=args.timeout)
        print(json.dumps(tags, ensure_ascii=False))

    asyncio.run(_run_once())


