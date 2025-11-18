import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


try:
    from jane_augment_model.milvusclient import AsyncMilvusClient
    from jane_augment_model.embedding import embed_text
    from jane_augment_model.logger import get_logger
    from jane_retrieve_model.generator import generate_answer, _build_messages as _build_gen_msgs
except Exception:
    # 兜底导入：支持脚本直跑
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jane_augment_model.milvusclient import AsyncMilvusClient  # type: ignore
    from jane_augment_model.embedding import embed_text  # type: ignore
    from jane_augment_model.logger import get_logger  # type: ignore
    from jane_retrieve_model.generator import generate_answer  # type: ignore
    try:
        from jane_retrieve_model.generator import _build_messages as _build_gen_msgs  # type: ignore
    except Exception:
        def _build_gen_msgs(q: str, c: str) -> list:
            # 兜底：若内部函数不可用，则给出最简消息格式供日志展示
            return [
                {"role": "system", "content": "You are a financial QA assistant."},
                {"role": "user", "content": f"Question:\n{q}\n\nContext:\n{c}"},
            ]


LOGGER = get_logger("react_baseline")


def _load_react_prompt() -> str:
    """加载 ReAct 提示样例（使用本仓库 prompts/webthink_simple3 风格）。"""
    # 首选 prompts/alfworld_3prompts.json 中的 webthink_simple3 片段
    default_prompt = (
        "Determine if there is Observation that SUPPORTS or REFUTES a Claim, or if there is NOT ENOUGH INFORMATION.\n"
        "Format your reasoning with explicit Thought/Action/Observation steps.\n"
        "Available actions: Search[...], Lookup[...], Finish[...].\n"
        "- Search: retrieve potentially relevant passages.\n"
        "- Lookup: zoom into details with a focused keyword.\n"
        "- Finish: provide the final answer.\n"
    )

    try:
        p = Path(__file__).with_name("ReAct").joinpath("prompts", "alfworld_3prompts.json")
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            val = data.get("webthink_simple3") or data.get("webact_simple3") or ""
            if isinstance(val, str) and val.strip():
                return val
    except Exception:
        pass
    return default_prompt


def _truncate_text(text: str, max_chars: int = 400) -> str:
    s = (text or "").replace("\n", " ")
    return s[:max_chars]


def _extract_action(text: str) -> Tuple[str, str]:
    """从 LLM 输出中提取下一步 Action 指令，返回 (action_type, content)。"""
    if not isinstance(text, str):
        return "", ""
    m = re.findall(r"(?i)(Search|Lookup|Finish)\[(.*?)\]", text, flags=re.DOTALL)
    if m:
        act, arg = m[-1]
        return act.lower(), arg.strip()
    # 容错：仅出现 Finish: ANSWER
    m2 = re.findall(r"(?i)Finish\s*[:：]\s*(.*)$", text)
    if m2:
        return "finish", m2[-1].strip()
    return "", ""


async def _bm25_search_obs(
    client: AsyncMilvusClient,
    query_text: str,
    *,
    collection: str,
    top_k: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    # 简单重试，避免高并发偶发错误导致空结果
    rows = []
    last_err = None
    for attempt in range(3):
        try:
            rows = await client.search_sparse_fulltext(query_text=query_text, top_k=top_k, collection_name=collection)
            break
        except Exception as e:
            last_err = e
            try:
                await asyncio.sleep(0.2 * (attempt + 1))
            except Exception:
                pass
    if not rows and last_err is not None:
        LOGGER.warning("BM25 search retries exhausted: %s", repr(last_err))
    items: List[Dict[str, Any]] = []
    obs_lines: List[str] = []
    for idx, r in enumerate(list(rows or [])[:top_k], 1):
        txt = None
        meta = None
        if isinstance(r, dict):
            txt = r.get("text") or r.get("content")
            meta = r.get("meta") or {}
        elif isinstance(r, (list, tuple)):
            txt = r[0] if len(r) >= 1 else None
            meta = r[2] if len(r) >= 3 else {}
        if not isinstance(txt, str):
            continue
        preview = _truncate_text(txt, 280)
        obs_lines.append(f"(Result {idx}) {preview}")
        items.append({"text": txt, "meta": meta or {}})
    return ("\n".join(obs_lines) if obs_lines else "No results."), items


async def _cos_search_obs(
    client: AsyncMilvusClient,
    query_text: str,
    *,
    collection: str,
    top_k: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    try:
        import numpy as np  # type: ignore
    except Exception:
        np = None  # type: ignore
    qv = embed_text(query_text)
    if np is not None:
        try:
            import numpy as _np  # type: ignore
            qv = _np.array(qv, dtype=float)
        except Exception:
            pass
    rows = []
    last_err = None
    for attempt in range(3):
        try:
            rows = await client.search(query_embedding=qv, top_k=top_k, collection_name=collection)
            break
        except Exception as e:
            last_err = e
            try:
                await asyncio.sleep(0.2 * (attempt + 1))
            except Exception:
                pass
    if not rows and last_err is not None:
        LOGGER.warning("COS search retries exhausted: %s", repr(last_err))
    items: List[Dict[str, Any]] = []
    obs_lines: List[str] = []
    for idx, r in enumerate(list(rows or [])[:top_k], 1):
        txt = None
        meta = None
        if isinstance(r, dict):
            txt = r.get("text") or r.get("content")
            meta = r.get("meta") or {}
        elif isinstance(r, (list, tuple)):
            txt = r[0] if len(r) >= 1 else None
            meta = r[2] if len(r) >= 3 else {}
        if not isinstance(txt, str):
            continue
        preview = _truncate_text(txt, 280)
        obs_lines.append(f"(Result {idx}) {preview}")
        items.append({"text": txt, "meta": meta or {}})
    return ("\n".join(obs_lines) if obs_lines else "No results."), items


async def _hybrid_search_obs(
    client: AsyncMilvusClient,
    query_text: str,
    *,
    collection: str,
    top_k: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    try:
        import numpy as np  # type: ignore
    except Exception:
        np = None  # type: ignore
    qv = embed_text(query_text)
    if np is not None:
        try:
            import numpy as _np  # type: ignore
            qv = _np.array(qv, dtype=float)
        except Exception:
            pass
    rows = []
    last_err = None
    for attempt in range(3):
        try:
            rows = await client.hybrid_search(
                query_text=query_text,
                query_embedding=qv,
                tags_query_embedding=qv,
                top_k=top_k,
                collection_name=collection,
            )
            break
        except Exception as e:
            last_err = e
            try:
                await asyncio.sleep(0.2 * (attempt + 1))
            except Exception:
                pass
    if not rows and last_err is not None:
        LOGGER.warning("HYBRID search retries exhausted: %s", repr(last_err))
    items: List[Dict[str, Any]] = []
    obs_lines: List[str] = []
    for idx, r in enumerate(list(rows or [])[:top_k], 1):
        txt = None
        meta = None
        if isinstance(r, dict):
            txt = r.get("text") or r.get("content")
            meta = r.get("meta") or {}
        elif isinstance(r, (list, tuple)):
            txt = r[0] if len(r) >= 1 else None
            meta = r[2] if len(r) >= 3 else {}
        if not isinstance(txt, str):
            continue
        preview = _truncate_text(txt, 280)
        obs_lines.append(f"(Result {idx}) {preview}")
        items.append({"text": txt, "meta": meta or {}})
    return ("\n".join(obs_lines) if obs_lines else "No results."), items


class ReActAgent:
    def __init__(
        self,
        client: AsyncMilvusClient,
        *,
        collection: str,
        search_mode: str = "bm25",
        top_k_search: int = 5,
        top_k_lookup: int = 3,
        max_steps: int = 6,
        temperature: float = 0.0,
    ) -> None:
        self.client = client
        self.collection = collection
        m = (search_mode or "bm25").lower()
        if m not in {"bm25", "cos", "hybrid"}:
            m = "bm25"
        self.search_mode = m
        self.top_k_search = max(1, int(top_k_search))
        self.top_k_lookup = max(1, int(top_k_lookup))
        self.max_steps = max(1, int(max_steps))
        self.temperature = max(0.0, float(temperature))
        self.prompt_prefix = _load_react_prompt()

    def _build_messages(self, question: str, history: List[Tuple[str, str, str]]) -> List[Dict[str, str]]:
        parts: List[str] = [self.prompt_prefix.strip(), "\n"]
        parts.append(f"Claim: {question.strip()}\n")
        for i, (thought, action, observation) in enumerate(history, 1):
            if thought:
                parts.append(f"Thought {i}: {thought}\n")
            if action:
                parts.append(f"Action {i}: {action}\n")
            if observation:
                parts.append(f"Observation {i}: {observation}\n")
        parts.append("Thought: ")
        user_content = "".join(parts)
        LOGGER.info("[ReAct] prompt_to_llm user_len=%d preview=%s", len(user_content), _truncate_text(user_content, 600))
        return [
            {"role": "system", "content": "You are a helpful ReAct agent. Follow the demonstrated format strictly."},
            {"role": "user", "content": user_content},
        ]

    async def _chat(self, messages: List[Dict[str, str]], timeout: float) -> str:
        # 复用 generator 模块的 API 配置与调用通道
        from jane_retrieve_model.generator import API_BASE, MODEL_NAME, _post_json_async  # type: ignore

        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": 0.9,
            "n": 1,
            "stream": False,
        }
        data = await _post_json_async(f"{API_BASE}/chat/completions", payload, timeout=timeout)
        try:
            return (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
        except Exception:
            return ""

    async def run(self, question: str, *, timeout: float = 30.0) -> Dict[str, Any]:
        history: List[Tuple[str, str, str]] = []  # (Thought, Action, Observation)
        gathered_contexts: List[str] = []
        # 收集检索到的记录（供覆盖率评估）
        retrieved_records: List[Dict[str, Any]] = []  # [{source_doc_id, chunk_id}]
        start_time = time.monotonic()
        LOGGER.info("[ReAct] start collection=%s mode=%s", self.collection, self.search_mode)

        for step in range(1, self.max_steps + 1):
            messages = self._build_messages(question, history)
            reply = await self._chat(messages, timeout=timeout)
            if not reply:
                LOGGER.warning("react step=%d empty LLM reply", step)
                break

            act_type, act_arg = _extract_action(reply)
            LOGGER.info("[ReAct] step=%d llm_reply_len=%d reply_preview=%s", step, len(reply), _truncate_text(reply, 800))
            LOGGER.info("[ReAct] step=%d parsed_action=%s arg=%s", step, act_type, _truncate_text(act_arg, 200))

            if act_type == "search":
                if self.search_mode == "bm25":
                    obs, items = await _bm25_search_obs(
                        self.client,
                        act_arg or question,
                        collection=self.collection,
                        top_k=self.top_k_search,
                    )
                elif self.search_mode == "cos":
                    obs, items = await _cos_search_obs(
                        self.client,
                        act_arg or question,
                        collection=self.collection,
                        top_k=self.top_k_search,
                    )
                else:
                    obs, items = await _hybrid_search_obs(
                        self.client,
                        act_arg or question,
                        collection=self.collection,
                        top_k=self.top_k_search,
                    )
                for it in items:
                    t = it.get("text") or ""
                    if isinstance(t, str) and t:
                        gathered_contexts.append(t)
                    # 收集 meta 中的标识
                    meta = it.get("meta") or {}
                    if isinstance(meta, dict):
                        sid = meta.get("source_doc_id") or ""
                        cid = meta.get("id") or ""
                        retrieved_records.append({"source_doc_id": str(sid) if sid else "", "chunk_id": str(cid) if cid else ""})
                LOGGER.info(
                    "[ReAct] step=%d SEARCH obs_len=%d obs_preview=%s add_ctx=%d total_ctx=%d",
                    step,
                    len(obs),
                    _truncate_text(obs, 600),
                    len(items),
                    len(gathered_contexts),
                )
                history.append(("I should search for relevant passages.", f"Search[{act_arg}]", obs))
                continue

            if act_type == "lookup":
                if self.search_mode == "bm25":
                    obs, items = await _bm25_search_obs(
                        self.client,
                        act_arg or question,
                        collection=self.collection,
                        top_k=self.top_k_lookup,
                    )
                elif self.search_mode == "cos":
                    obs, items = await _cos_search_obs(
                        self.client,
                        act_arg or question,
                        collection=self.collection,
                        top_k=self.top_k_lookup,
                    )
                else:
                    obs, items = await _hybrid_search_obs(
                        self.client,
                        act_arg or question,
                        collection=self.collection,
                        top_k=self.top_k_lookup,
                    )
                for it in items:
                    t = it.get("text") or ""
                    if isinstance(t, str) and t:
                        gathered_contexts.append(t)
                    meta = it.get("meta") or {}
                    if isinstance(meta, dict):
                        sid = meta.get("source_doc_id") or ""
                        cid = meta.get("id") or ""
                        retrieved_records.append({"source_doc_id": str(sid) if sid else "", "chunk_id": str(cid) if cid else ""})
                LOGGER.info(
                    "[ReAct] step=%d LOOKUP obs_len=%d obs_preview=%s add_ctx=%d total_ctx=%d",
                    step,
                    len(obs),
                    _truncate_text(obs, 600),
                    len(items),
                    len(gathered_contexts),
                )
                history.append(("I should look up focused details.", f"Lookup[{act_arg}]", obs))
                continue

            if act_type == "finish":
                # 最小改动：若尚未进行任何检索，先确保至少进行一次检索，再交给生成器
                if not retrieved_records:
                    try:
                        if self.search_mode == "bm25":
                            _, items = await _bm25_search_obs(
                                self.client,
                                act_arg or question,
                                collection=self.collection,
                                top_k=max(1, self.top_k_search),
                            )
                        elif self.search_mode == "cos":
                            _, items = await _cos_search_obs(
                                self.client,
                                act_arg or question,
                                collection=self.collection,
                                top_k=max(1, self.top_k_search),
                            )
                        else:
                            _, items = await _hybrid_search_obs(
                                self.client,
                                act_arg or question,
                                collection=self.collection,
                                top_k=max(1, self.top_k_search),
                            )
                        for it in items:
                            t = it.get("text") or ""
                            if isinstance(t, str) and t:
                                gathered_contexts.append(t)
                            meta = it.get("meta") or {}
                            if isinstance(meta, dict):
                                sid = meta.get("source_doc_id") or ""
                                cid = meta.get("id") or ""
                                retrieved_records.append({"source_doc_id": str(sid) if sid else "", "chunk_id": str(cid) if cid else ""})
                    except Exception:
                        pass
                final_context = "\n\n".join(gathered_contexts)
                # 生成前打印将要喂给 generator 的提示
                gen_msgs = _build_gen_msgs(question, final_context)
                try:
                    sys_msg = (gen_msgs[0].get("content") if len(gen_msgs) > 0 else "") or ""
                    usr_msg = (gen_msgs[1].get("content") if len(gen_msgs) > 1 else "") or ""
                except Exception:
                    sys_msg = usr_msg = ""
                LOGGER.info("[ReAct] generator_system_len=%d preview=%s", len(sys_msg), _truncate_text(sys_msg, 400))
                LOGGER.info("[ReAct] generator_user_len=%d preview=%s", len(usr_msg), _truncate_text(usr_msg, 600))
                gen = await generate_answer(question, final_context, timeout=timeout)
                duration_ms = int((time.monotonic() - start_time) * 1000)
                return {
                    "answer": gen or act_arg,
                    "trace": history,
                    "duration_ms": duration_ms,
                    "retrieved": retrieved_records,
                }

            # 容错：无法解析 Action，则尝试以 Lookup 兜底
            if self.search_mode == "bm25":
                obs, items = await _bm25_search_obs(
                    self.client,
                    act_arg or question,
                    collection=self.collection,
                    top_k=self.top_k_lookup,
                )
            elif self.search_mode == "cos":
                obs, items = await _cos_search_obs(
                    self.client,
                    act_arg or question,
                    collection=self.collection,
                    top_k=self.top_k_lookup,
                )
            else:
                obs, items = await _hybrid_search_obs(
                    self.client,
                    act_arg or question,
                    collection=self.collection,
                    top_k=self.top_k_lookup,
                )
            for it in items:
                t = it.get("text") or ""
                if isinstance(t, str) and t:
                    gathered_contexts.append(t)
            LOGGER.info(
                "[ReAct] step=%d FALLBACK obs_len=%d obs_preview=%s add_ctx=%d total_ctx=%d",
                step,
                len(obs),
                _truncate_text(obs, 600),
                len(items),
                len(gathered_contexts),
            )
            history.append(("I'll try to find more details.", f"Lookup[{act_arg or question}]", obs))

        # 步数达到上限，直接生成答案
        # 最小改动：若尚未进行任何检索，先确保至少进行一次检索，再交给生成器
        if not retrieved_records:
            try:
                if self.search_mode == "bm25":
                    _, items = await _bm25_search_obs(
                        self.client,
                        question,
                        collection=self.collection,
                        top_k=max(1, self.top_k_search),
                    )
                elif self.search_mode == "cos":
                    _, items = await _cos_search_obs(
                        self.client,
                        question,
                        collection=self.collection,
                        top_k=max(1, self.top_k_search),
                    )
                else:
                    _, items = await _hybrid_search_obs(
                        self.client,
                        question,
                        collection=self.collection,
                        top_k=max(1, self.top_k_search),
                    )
                for it in items:
                    t = it.get("text") or ""
                    if isinstance(t, str) and t:
                        gathered_contexts.append(t)
                    meta = it.get("meta") or {}
                    if isinstance(meta, dict):
                        sid = meta.get("source_doc_id") or ""
                        cid = meta.get("id") or ""
                        retrieved_records.append({"source_doc_id": str(sid) if sid else "", "chunk_id": str(cid) if cid else ""})
            except Exception:
                pass
        final_context = "\n\n".join(gathered_contexts)
        gen_msgs = _build_gen_msgs(question, final_context)
        try:
            sys_msg = (gen_msgs[0].get("content") if len(gen_msgs) > 0 else "") or ""
            usr_msg = (gen_msgs[1].get("content") if len(gen_msgs) > 1 else "") or ""
        except Exception:
            sys_msg = usr_msg = ""
        LOGGER.info("[ReAct] generator_system_len=%d preview=%s", len(sys_msg), _truncate_text(sys_msg, 400))
        LOGGER.info("[ReAct] generator_user_len=%d preview=%s", len(usr_msg), _truncate_text(usr_msg, 600))
        gen = await generate_answer(question, final_context, timeout=timeout)
        return {
            "answer": gen,
            "trace": history,
            "duration_ms": int((time.monotonic() - start_time) * 1000),
            "retrieved": retrieved_records,
        }


async def run_react(
    query: str,
    *,
    collection: str = "default",
    search_mode: str = "bm25",
    top_k_search: int = 5,
    top_k_lookup: int = 3,
    max_steps: int = 6,
    temperature: float = 0.0,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    client = AsyncMilvusClient()
    agent = ReActAgent(
        client,
        collection=collection,
        search_mode=search_mode,
        top_k_search=top_k_search,
        top_k_lookup=top_k_lookup,
        max_steps=max_steps,
        temperature=temperature,
    )
    return await agent.run(query, timeout=timeout)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ReAct baseline over local Milvus collection")
    parser.add_argument("query", nargs="?", help="input question/claim")
    parser.add_argument("--collection", default="default")
    parser.add_argument("--search_mode", default="bm25", choices=["bm25", "cos", "hybrid"])
    parser.add_argument("--top_k_search", type=int, default=5)
    parser.add_argument("--top_k_lookup", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    async def _run():
        import sys as _sys
        q = args.query
        if q is None:
            if _sys.stdin.isatty():
                q = (
                    "What is the FY2018 capital expenditure amount (in USD millions) for 3M? "
                    "Give a response to the question by relying on the details shown in the cash flow statement."
                )
            else:
                data = _sys.stdin.read() or ""
                q = data.strip() or "JP Morgan report China"
        res = await run_react(
            q,
            collection=args.collection,
            search_mode=args.search_mode,
            top_k_search=args.top_k_search,
            top_k_lookup=args.top_k_lookup,
            max_steps=args.max_steps,
            temperature=args.temperature,
            timeout=args.timeout,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))

    asyncio.run(_run())


