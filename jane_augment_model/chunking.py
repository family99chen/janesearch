from typing import List

try:
    from jane_augment_model.logger import get_logger  # when imported as a package
except Exception:
    try:
        from .logger import get_logger  # package-relative
    except Exception:  # pragma: no cover - fallback when running as script
        from logger import get_logger  # same directory

LOGGER = get_logger("chunking")


def chunk_text(
    text: str,
    *,
    buffer_size: int = 1,
    breakpoint_percentile_threshold: int = 95,
) -> List[str]:
    """仅使用 LlamaIndex 语义切块（SemanticSplitterNodeParser）。

    超参数：
    - buffer_size: 语义边界的上下文缓冲句子数（默认 1）
    - breakpoint_percentile_threshold: 语义突变分数百分位阈值（默认 95）
    - 嵌入模型: HuggingFaceEmbedding("BAAI/bge-large-en-v1.5")

    注意：为了满足“只用 LlamaIndex 切块”的要求，此函数不做回退。
    """
    if not text or not text.strip():
        return []

    try:
        from llama_index.core import Document  # type: ignore
        from llama_index.core.node_parser import SemanticSplitterNodeParser  # type: ignore
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "需要安装 llama-index 与 llama-index-embeddings-huggingface 才能进行语义切块"
        ) from e

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")

    splitter = SemanticSplitterNodeParser(
        buffer_size=int(buffer_size),
        breakpoint_percentile_threshold=int(breakpoint_percentile_threshold),
        embed_model=embed_model,
    )

    nodes = splitter.get_nodes_from_documents([Document(text=text)])
    chunks = [n.get_content() for n in nodes if hasattr(n, "get_content")]
    LOGGER.info(
        "chunking: 使用 SemanticSplitter 切块，buffer_size=%d threshold=%d 块数=%d",
        int(buffer_size), int(breakpoint_percentile_threshold), len(chunks),
    )
    return chunks


def chunk_text_by_rule(text: str, *, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """规则切块：按字符数切分，支持重叠。

    - chunk_size: 每块最大字符数（>0）
    - overlap: 相邻块的重叠字符数（>=0 且 < chunk_size）
    """
    if not isinstance(text, str) or not text.strip():
        return []
    chunk_size = int(max(1, chunk_size))
    overlap = int(max(0, min(overlap, max(0, chunk_size - 1))))

    out: List[str] = []
    n = len(text)
    if n <= chunk_size:
        out.append(text)
        LOGGER.info("chunking: 规则切块 单块 len=%d", n)
        return out

    step = chunk_size - overlap
    i = 0
    while i < n:
        j = min(n, i + chunk_size)
        out.append(text[i:j])
        if j >= n:
            break
        i += step

    LOGGER.info("chunking: 规则切块 完成 chunk_size=%d overlap=%d 块数=%d", chunk_size, overlap, len(out))
    return out


__all__ = ["chunk_text", "chunk_text_by_rule"]


