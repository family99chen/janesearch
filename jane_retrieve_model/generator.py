import asyncio
import json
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
                # 简单行解析兜底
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
            "You are a financial QA assistant. Answer strictly based on the provided context. "
            "Be concise and precise; keep figures/units exactly as shown in the context. "
            "If the answer is a factual value, output ONLY the fact without restating the question or adding extra text."
        ),
        "instructions": (
            "- Use only the Context to answer the Question.\n"
            "- If the answer is a number, include units and year explicitly.\n"
            "- If the answer is a factual value, output only the fact (no preface or restating).\n"
            "- Return ONLY the final answer text."
        ),
    }
    try:
        p = Path(__file__).with_name("prompt.yaml")
        if p.exists():
            try:
                import yaml  # type: ignore
                data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                sec = data.get("generator", {}) or {}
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
        from ..jane_augment_model.logger import get_logger  # sibling package execution
    except Exception:
        from pathlib import Path
        import sys
        ROOT = Path(__file__).resolve().parents[1]
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from jane_augment_model.logger import get_logger  # type: ignore

LOGGER = get_logger("generator")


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


def _build_messages(query: str, context: str) -> list:
    prompts = _load_prompt_templates()
    system_prompt = prompts["system"]
    instructions = prompts["instructions"]
    user_prompt = (
        "Question:\n{q}\n\n"
        "Context:\n{c}\n\n"
        "Instructions:\n"
        "{instr}"
    ).format(q=query, c=context, instr=instructions)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def generate_answer(query: str, context: str, *, timeout: float = 30.0) -> str:
    """根据 query 与 context 生成回答。"""
    url = f"{API_BASE}/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": _build_messages(query, context),
        "temperature": 0.0,
        "top_p": 0.9,
        "n": 1,
        "stream": False,
    }

    start_time = time.monotonic()
    q_sha1 = hashlib.sha1(query.encode("utf-8")).hexdigest()
    c_sha1 = hashlib.sha1(context.encode("utf-8")).hexdigest()

    for attempt in range(1, 4):
        try:
            LOGGER.info(
                "generator send attempt=%d model=%s q_len=%d c_len=%d q_sha1=%s c_sha1=%s",
                attempt,
                MODEL_NAME,
                len(query),
                len(context),
                q_sha1,
                c_sha1,
            )
            data = await _post_json_async(url, payload, timeout=timeout)
            duration_ms = int((time.monotonic() - start_time) * 1000)
            usage = data.get("usage", {}) if isinstance(data, dict) else {}
            LOGGER.info(
                "generator success attempt=%d id=%s duration_ms=%d tokens[prompt=%s,completion=%s,total=%s]",
                attempt,
                data.get("id", ""),
                duration_ms,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            )
        except (HTTPError, URLError, TimeoutError) as e:
            LOGGER.error(
                "generator network error attempt=%d q_len=%d c_len=%d err=%s",
                attempt,
                len(query),
                len(context),
                repr(e),
            )
            if attempt >= 3:
                return ""
            continue
        except Exception as e:
            LOGGER.error(
                "generator unknown error attempt=%d q_len=%d c_len=%d err=%s",
                attempt,
                len(query),
                len(context),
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
            LOGGER.warning("generator empty content attempt=%d", attempt)
            if attempt >= 3:
                return ""
            continue
        return content

    return ""


__all__ = ["generate_answer"]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate answer from query + context (RAG)")
    parser.add_argument("--query", required=False)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    import sys
    q = args.query
    if q is None:
        if sys.stdin.isatty():
            q = (
                "What is the FY2018 capital expenditure amount (in USD millions) for 3M? "
                "Give a response to the question by relying on the details shown in the cash flow statement."
            )
        else:
            data = sys.stdin.read()
            q = data.strip() if data and data.strip() else "What is the FY2018 capital expenditure for 3M?"

    # 读取上下文：从 stdin 不便区分时，提示用户传入；此处简单示例从同 stdin/或默认
    ctx = (
        "Purchases of property, plant and equipment (PP&E) (1,577) (1,373) (1,420) ...\n"
        "Cash Flows from Investing Activities ..."
    )

    async def _run():
        ans = await generate_answer(q, ctx, timeout=args.timeout)
        print(ans)

    asyncio.run(_run())


