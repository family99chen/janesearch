import asyncio
import json
import re
import time
import hashlib
from functools import partial
from typing import Iterable, List, Sequence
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
    from jane_augment_model.logger import get_logger  # when imported as a package
except Exception:
    try:
        from .logger import get_logger  # when using relative import in package context
    except Exception:  # pragma: no cover - last resort when running as script
        from logger import get_logger  # same directory import

LOGGER = get_logger("mastertags")


DEFAULT_DEBUG_TEXT = """Table of Contents 57 ADOBE SYSTEMS INCORPORATED CONSOLIDATED BALANCE SHEETS (In thousands, except par value) December 1, 2017 December 2, 2016 ASSETS Current assets: Cash and cash equivalents $ 2,306,072 $ 1,011,315 Short-term investments 3,513,702 3,749,985 Trade receivables, net of allowances for doubtful accounts of $9,151 and $6,214, respectively 1,217,968 833,033 Prepaid expenses and other current assets 210,071 245,441 Total current assets 7,247,813 5,839,774 Property and equipment, net 936,976 816,264 Goodwill 5,821,561 5,406,474 Purchased and other intangibles, net 385,658 414,405 Investment in lease receivable 80,439 Other assets 143,548 139,890 Total assets $ 14,535,556 $ 12,697,246 LIABILITIES AND STOCKHOLDERS EQUITY Current liabilities: Trade payables $ 113,538 $ 88,024 Accrued expenses 993,773 739,630 Income taxes payable 14,196 38,362 Deferred revenue 2,405,950 1,945,619 Total current liabilities 3,527,457 2,811,635 Long-term liabilities: Debt and capital lease obligations 1,881,421 1,892,200 Deferred revenue 88,592 69,131 Income taxes payable 173,088 184,381 Deferred income taxes 279,941 217,660 Other liabilities 125,188 97,404 Total liabilities 6,075,687 5,272,411 Commitments and contingencies Stockholders equity: Preferred stock, $0.0001 par value; 2,000 shares authorized; none issued Common stock, $0.0001 par value; 900,000 shares authorized; 600,834 shares issued; 491,262 and 494,254 shares outstanding, respectively 61 61 Additional paid-in-capital 5,082,195 4,616,331 Retained earnings 9,573,870 8,114,517 Accumulated other comprehensive income (loss) (111,821) (173,602) Treasury stock, at cost (109,572 and 106,580 shares, respectively), net of reissuances (6,084,436) (5,132,472) Total stockholders equity 8,459,869 7,424,835 Total liabilities and stockholders equity $ 14,535,556 $ 12,697,246 See accompanying Notes to Consolidated Financial Statements.", "doc_name": "ADOBE_2017_10K", "evidence_page_num": 56, "evidence_text_full_page": "Table of Contents 61 ADOBE SYSTEMS INCORPORATED CONSOLIDATED STATEMENTS OF CASH FLOWS (In thousands) Years Ended December 1, 2017 December 2, 2016 November 27, 2015 Cash flows from operating activities: Net income $ 1,693,954 $ 1,168,782 $ 629,551 Adjustments to reconcile net income to net cash provided by operating activities: Depreciation, amortization and accretion 325,997 331,535 339,473 Stock-based compensation 451,451 349,912 335,859 Deferred income taxes 51,605 24,222 (69,657) Gain on the sale of property (21,415) Unrealized (gains) losses on investments (5,494) 3,145 (9,210) Excess tax benefits from stock-based compensation (75,105) (68,153) Other non-cash items 4,625 2,022 1,216 Changes in operating assets and liabilities, net of acquired assets and assumed liabilities: Trade receivables, net (187,173) (160,416) (79,502) Prepaid expenses and other current assets 28,040 (71,021) (7,701) Trade payables (45,186) (6,281) 22,870 Accrued expenses 154,125 64,978 (22,564) Income taxes payable (34,493) 43,115 97,934 Deferred revenue 475,402 524,840 320,801 Net cash provided by operating activities 2,912,853 2,199,728 1,469,502 Cash flows from investing activities: Purchases of short-term investments (1,931,011) (2,285,222) (2,064,833) Maturities of short-term investments 759,737 769,228 371,790 Proceeds from sales of short-term investments 1,393,929 860,849 1,176,476 Acquisitions, net of cash acquired (459,626) (48,427) (826,004) Purchases of property and equipment (178,122) (203,805) (184,936) Proceeds from sale of property 57,779 Purchases of long-term investments, intangibles and other assets (29,918) (58,433) (22,779) Proceeds from sale of long-term investments 2,134 5,777 4,149 Net cash used for investing activities (442,877) (960,033) (1,488,358) Cash flows from financing activities: Purchases of treasury stock (1,100,000) (1,075,000) (625,000) Proceeds from issuance of treasury stock 158,351 145,697 164,270 Taxes paid related to net share settlement of equity awards (240,126) (236,400) (186,373) Excess tax benefits from stock-based compensation 75,105 68,153 Proceeds from debt issuance 989,280 Repayment of debt and capital lease obligations (1,960) (108) (602,189) Debt issuance costs (8,828) Net cash used for financing activities (1,183,735) (1,090,706) (200,687) Effect of foreign currency exchange rates on cash and cash equivalents 8,516 (14,234) (21,297) Net increase (decrease) in cash and cash equivalents 1,294,757 134,755 (240,840) Cash and cash equivalents at beginning of year 1,011,315 876,560 1,117,400 Cash and cash equivalents at end of year $ 2,306,072 $ 1,011,315 $ 876,560 Supplemental disclosures: Cash paid for income taxes, net of refunds $ 396,668 $ 249,884 $ 203,010 Cash paid for interest $ 69,430 $ 66,193 $ 56,014 Non-cash investing activities: Investment in lease receivable applied to building purchase $ 80,439 $ $ Issuance of common stock and stock awards assumed in business acquisitions $ 10,348 $ $ 677 See accompanying Notes to Consolidated Financial Statements."""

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
            "You are a precise tag extractor. Return ONLY a JSON array of strings, no extra text. "
            "Output at most the requested number of tags. Each tag should be concise (<= 20 characters), "
            "avoid punctuation, and prefer canonical surface forms. Deduplicate similar tags."
        ),
        "user_template": (
            "From the document below, extract up to {max_tags} tags that capture:\n"
            "1) subjects/entities (e.g., companies like JPMorgan, organizations, people),\n"
            "2) industry/sector (e.g., finance, mining),\n"
            "3) document type (e.g., financial statement, invoice, bill, research note),\n"
            "4) paragraph-level gist (high-level topics present across paragraphs), and\n"
            "5) other structural cues (e.g., period/timeframe, geography, key metrics, events).\n"
            "Return ONLY a JSON array of strings.\n\n"
            "Text:\n{text}"
        ),
    }
    try:
        p = Path(__file__).with_name("prompt.yaml")
        if p.exists():
            try:
                import yaml  # type: ignore
                data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                sec = data.get("mastertags", {}) or {}
                defaults["system"] = sec.get("system", defaults["system"]) or defaults["system"]
                defaults["user_template"] = sec.get("user_template", defaults["user_template"]) or defaults["user_template"]
            except Exception:
                pass
    except Exception:
        pass
    return defaults


def _build_messages(text: str, max_tags: int) -> list:
    prompts = _load_prompt_templates()
    system_prompt = prompts["system"]
    user_prompt = prompts["user_template"].format(max_tags=max_tags, text=text)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _parse_tags_from_content(content: str, max_tags: int) -> List[str]:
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

    # 1) direct JSON array
    try:
        value = json.loads(content)
        if isinstance(value, list):
            return clean(value)
    except Exception:
        pass

    # 2) find first [...] block and try to load
    match = re.search(r"\[[\s\S]*?\]", content)
    if match:
        candidate = match.group(0)
        try:
            return clean(json.loads(candidate))
        except Exception:
            # try to normalize single quotes to double quotes
            try:
                normalized = candidate.replace("'", '"')
                return clean(json.loads(normalized))
            except Exception:
                pass

    # 3) fallback: split by separators
    parts = re.split(r"[\n,，;；|/]+", content)
    return clean(parts)


async def generate_tags(text: str, max_tags: int = 8, timeout: float = 30.0) -> List[str]:
    """给定文本，返回该文本的标签列表（中文短标签）。

    - 使用智增增API（OpenAI兼容 /v1/chat/completions）与 gpt-4o 模型。
    - 通过严格提示尽量确保输出为 JSON 字符串数组，并带有健壮解析回退。
    """
    url = f"{API_BASE}/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": _build_messages(text, max_tags=max_tags),
        "temperature": 0.2,
        "top_p": 0.9,
        "n": 1,
        "stream": False,
    }

    start_time = time.monotonic()
    text_sha1 = hashlib.sha1(text.encode("utf-8")).hexdigest()

    # 最多三次重试（包括首次），在异常或空标签时触发
    last_error = None
    for attempt in range(1, 4):
        try:
            data = await _post_json_async(url, payload, timeout=timeout)
            duration_ms = int((time.monotonic() - start_time) * 1000)
            usage = data.get("usage", {}) if isinstance(data, dict) else {}
            LOGGER.info(
                "chat.completions success attempt=%d model=%s id=%s duration_ms=%d max_tags=%d text_len=%d text_sha1=%s tokens[prompt=%s,completion=%s,total=%s]",
                attempt,
                data.get("model", MODEL_NAME),
                data.get("id", ""),
                duration_ms,
                max_tags,
                len(text),
                text_sha1,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            )
        except (HTTPError, URLError, TimeoutError) as e:
            last_error = e
            duration_ms = int((time.monotonic() - start_time) * 1000)
            LOGGER.error(
                "chat.completions error network attempt=%d duration_ms=%d max_tags=%d text_len=%d text_sha1=%s err=%s",
                attempt,
                duration_ms,
                max_tags,
                len(text),
                text_sha1,
                repr(e),
            )
            if attempt >= 3:
                return []
            continue
        except Exception as e:
            last_error = e
            duration_ms = int((time.monotonic() - start_time) * 1000)
            LOGGER.error(
                "chat.completions error unknown attempt=%d duration_ms=%d max_tags=%d text_len=%d text_sha1=%s err=%s",
                attempt,
                duration_ms,
                max_tags,
                len(text),
                text_sha1,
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
                "empty content received attempt=%d model=%s max_tags=%d text_len=%d text_sha1=%s",
                attempt,
                MODEL_NAME,
                max_tags,
                len(text),
                text_sha1,
            )
            if attempt >= 3:
                return []
            continue

        tags = _parse_tags_from_content(content, max_tags=max_tags)
        if not tags:
            LOGGER.warning(
                "parsed empty tags attempt=%d max_tags=%d text_len=%d text_sha1=%s",
                attempt,
                max_tags,
                len(text),
                text_sha1,
            )
            if attempt >= 3:
                return []
            continue

        LOGGER.info(
            "parsed tags count=%d max_tags=%d text_len=%d text_sha1=%s",
            len(tags),
            max_tags,
            len(text),
            text_sha1,
        )
        return tags

    return []

    # 不会到达这里（逻辑已在循环内 return）
    return []


async def generate_tags_batch(
    texts: Sequence[str],
    max_tags: int = 5,
    timeout: float = 30.0,
    max_concurrency: int = 5,
) -> List[List[str]]:
    """并发为多段文本生成标签。

    返回结果与输入顺序一致，失败的项返回空列表。
    """
    semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))

    async def worker(idx: int, t: str) -> List[str]:
        async with semaphore:
            return await generate_tags(t, max_tags=max_tags, timeout=timeout)

    tasks = [asyncio.create_task(worker(i, t)) for i, t in enumerate(texts)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    final: List[List[str]] = []
    for r in results:
        if isinstance(r, Exception):
            final.append([])
        else:
            final.append(r)
    return final


__all__ = [
    "generate_tags",
    "generate_tags_batch",
]



if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Test tag generation")
    parser.add_argument("text", nargs="?", help="Input text. If omitted, read from stdin.")
    parser.add_argument("--max_tags", type=int, default=5, help="Maximum number of tags")
    parser.add_argument("--timeout", type=float, default=30.0, help="Request timeout seconds")
    args = parser.parse_args()

    # Prefer CLI arg; if absent, try stdin; if stdin empty or TTY, use DEFAULT_DEBUG_TEXT
    if args.text is not None:
        input_text = args.text
    else:
        if sys.stdin.isatty():
            input_text = DEFAULT_DEBUG_TEXT
        else:
            _stdin = sys.stdin.read()
            input_text = _stdin if _stdin.strip() else DEFAULT_DEBUG_TEXT

    async def _run_once() -> None:
        tags = await generate_tags(input_text, max_tags=args.max_tags, timeout=args.timeout)
        # Print as JSON array string only
        print(json.dumps(tags, ensure_ascii=False))

    asyncio.run(_run_once())

