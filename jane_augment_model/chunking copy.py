from typing import List

try:
    from jane_augment_model.logger import get_logger  # when imported as a package
except Exception:
    try:
        from .logger import get_logger  # package-relative
    except Exception:  # pragma: no cover - fallback when running as script
        from logger import get_logger  # same directory

LOGGER = get_logger("chunking")


def _split_by_characters(text: str, chunk_size: int, overlap: int) -> List[str]:
    if not text:
        return []
    chunk_size = max(1, int(chunk_size))
    overlap = max(0, int(overlap))
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 5)

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        window = text[start:end]

        # try to break on a natural boundary near the end
        if end < n:
            boundary = max(
                window.rfind("\n"),
                window.rfind("\r\n"),
                window.rfind(". "),
                window.rfind("。"),
                window.rfind("! "),
                window.rfind("！"),
                window.rfind("? "),
                window.rfind("？"),
                window.rfind(" "),
            )
            if boundary >= 0 and boundary >= len(window) * 3 // 4:
                end = start + boundary + 1
                window = text[start:end]

        chunks.append(window)
        if end >= n:
            break
        start = max(end - overlap, 0)

    return chunks


def chunk_text(text: str, approx_char_chunk_size: int = 5000, overlap_chars: int = 200) -> List[str]:
    """Split long text into chunks around ~approx_char_chunk_size characters.

    - Prefer LlamaIndex SentenceSplitter if available
    - Fallback to a simple character-based splitter
    - Returns list of string chunks
    """
    if not text or not text.strip():
        return []

    # 尝试优先使用 LlamaIndex；若分段数量显著不足，则回退字符分割，避免丢内容
    try:
        from llama_index.core.node_parser import SentenceSplitter  # type: ignore

        splitter = SentenceSplitter(
            chunk_size=int(approx_char_chunk_size),
            chunk_overlap=int(overlap_chars),
        )
        li_chunks = splitter.split_text(text)
        li_chunks = [c for c in li_chunks if isinstance(c, str) and c]

        expected_min = max(1, (len(text) + approx_char_chunk_size - 1) // max(1, approx_char_chunk_size))
        if len(li_chunks) >= expected_min:
            LOGGER.info("chunking: 使用 LlamaIndex 分割，块数=%d", len(li_chunks))
            return li_chunks
        # 兜底：LlamaIndex 返回块数偏少，使用字符分割增强覆盖
        char_chunks = _split_by_characters(text, approx_char_chunk_size, overlap_chars)
        LOGGER.info(
            "chunking: LlamaIndex 返回块数=%d，预期≥%d，改用字符分割，块数=%d",
            len(li_chunks), expected_min, len(char_chunks)
        )
        return char_chunks
    except Exception:
        char_chunks = _split_by_characters(text, approx_char_chunk_size, overlap_chars)
        LOGGER.info("chunking: 使用字符分割（未安装或无法调用 LlamaIndex），块数=%d", len(char_chunks))
        return char_chunks


__all__ = ["chunk_text"]


