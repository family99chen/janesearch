import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


async def _load_config() -> Tuple[str, str]:
    """
    Load API base and key from baseline_models/config.yaml.
    Fallback to environment variables OPENAI_API_BASE / OPENAI_API_KEY if yaml missing.
    """
    api_base = ""
    api_key = ""
    try:
        import yaml  # type: ignore
        cfg_path = Path(__file__).resolve().with_name("config.yaml")
        if cfg_path.exists():
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if isinstance(data, dict):
                api_base = str(data.get("api_base") or "")  # e.g. https://api.xxx.com/v1
                api_key = str(data.get("api_key") or "")
    except Exception:
        pass
    try:
        import os  # late import
        api_base = api_base or os.environ.get("OPENAI_API_BASE", "")
        api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
    except Exception:
        pass
    return api_base, api_key


def _build_prompt(query: str, chunk: str) -> List[Dict[str, str]]:
    """
    Build a strict scoring prompt: output only a float in [0,1].
    """
    sys = (
        "You are a retrieval reranker. Given a user query and a passage, "
        "judge how relevant the passage is to answering the query. "
        "Output a single number in [0,1] with 3 decimals. Output ONLY the number."
    )
    user = f"Query:\n{query}\n\nPassage:\n{chunk}\n\nScore:"
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def _try_parse_score(text: str) -> float:
    """
    Parse LLM output to float in [0,1]. Accept formats like '0.85' or '0.850' or '0.85/1'.
    Fallback to 0.0 on failure. Clamp to [0,1].
    """
    try:
        s = (text or "").strip()
        # Remove trailing junk
        s = s.split()[0]
        # Handle '0.85/1'
        if "/" in s:
            num = s.split("/")[0].strip()
        else:
            num = s
        val = float(num)
        if val > 1.0 and val <= 100.0:
            val = val / 100.0
        if val < 0.0:
            val = 0.0
        if val > 1.0:
            val = 1.0
        return float(val)
    except Exception:
        return 0.0


async def _score_one(
    session: "aiohttp.ClientSession",
    *,
    api_base: str,
    api_key: str,
    model: str,
    query: str,
    chunk_text: str,
    timeout: float,
) -> float:
    """
    Send one chat.completions request to score a single passage.
    """
    import aiohttp  # type: ignore
    url = api_base.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": _build_prompt(query, chunk_text),
        "temperature": 0.0,
        "max_tokens": 8,
    }
    try:
        async with session.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=aiohttp.ClientTimeout(total=max(1.0, timeout)),
        ) as resp:
            data = await resp.json()
            txt = ""
            try:
                txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            except Exception:
                txt = ""
            return _try_parse_score(txt)
    except Exception:
        return 0.0


def _cheap_fallback_score(query: str, chunk_text: str) -> float:
    """
    Fallback scoring when LLM fails: simple token Jaccard overlap as a weak proxy.
    """
    try:
        q = set((query or "").lower().split())
        c = set((chunk_text or "").lower().split())
        if not q or not c:
            return 0.0
        inter = len(q & c)
        union = len(q | c)
        if union == 0:
            return 0.0
        return float(inter / union)
    except Exception:
        return 0.0


async def llm_rerank(
    query: str,
    items: List[Dict[str, Any]],
    *,
    model: str = "gpt-3.5-turbo",
    concurrency: int = 4,
    timeout: float = 20.0,
    top_k_keep: Optional[int] = None,
    ascending: bool = False,
) -> List[Dict[str, Any]]:
    """
    Re-rank retrieved passages with an LLM. Returns items sorted by 'llm_score' desc.

    - query: user question
    - items: [{'text': str, 'source_doc_id': Optional[str]}, ...]
    - model: OpenAI-compatible chat model name
    - concurrency: parallel requests
    - timeout: per-request timeout seconds
    - top_k_keep: if set, truncate the reranked list to this size
    - ascending: sort by llm_score from low to high (default False = high to low)
    """
    api_base, api_key = await _load_config()
    if not api_base or not api_key:
        # If missing config, just return original items
        return list(items)

    import aiohttp  # type: ignore

    sem = asyncio.Semaphore(max(1, int(concurrency or 1)))
    results: List[float] = [0.0] * len(items)

    async with aiohttp.ClientSession() as session:
        async def _task(idx: int, text: str) -> None:
            nonlocal results
            if not isinstance(text, str) or not text.strip():
                results[idx] = 0.0
                return
            async with sem:
                score = await _score_one(
                    session,
                    api_base=api_base,
                    api_key=api_key,
                    model=model,
                    query=query,
                    chunk_text=text,
                    timeout=timeout,
                )
                if score == 0.0:
                    # cheap fallback
                    score = _cheap_fallback_score(query, text)
                results[idx] = score

        tasks: List["asyncio.Task[Any]"] = []
        for i, it in enumerate(items):
            t = (it.get("text") or "")
            tasks.append(asyncio.create_task(_task(i, t)))
        await asyncio.gather(*tasks, return_exceptions=False)

    scored: List[Dict[str, Any]] = []
    for i, it in enumerate(items):
        new_it = dict(it)
        new_it["llm_score"] = float(results[i])
        scored.append(new_it)
    # reverse=False => ascending; reverse=True => descending
    scored.sort(key=lambda x: x.get("llm_score", 0.0), reverse=not ascending)
    if isinstance(top_k_keep, int) and top_k_keep > 0:
        scored = scored[: top_k_keep]
    return scored


