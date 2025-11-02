#!/usr/bin/env python3

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional
import threading


_MODEL = None  # lazy singleton
_MODEL_LOCK = threading.Lock()



def _default_model_dir() -> Path:
    env_dir = os.environ.get("BGE_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path(__file__).resolve().parent / "bge-large-en").resolve()


def get_model(model_dir: Optional[str | Path] = None):
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        from sentence_transformers import SentenceTransformer
        try:
            import torch  # noqa: F401
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

        model_path = Path(model_dir) if model_dir is not None else _default_model_dir()
        _MODEL = SentenceTransformer(str(model_path), device=device)
        return _MODEL


def embed_text(text: str, normalize: bool = True) -> List[float]:
    model = get_model()
    vector = model.encode(text, normalize_embeddings=normalize, convert_to_numpy=True)
    return vector.tolist()


def embed_texts(texts: List[str], normalize: bool = True, batch_size: int = 32) -> List[List[float]]:
    model = get_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=normalize,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [v.tolist() for v in vectors]


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description="生成文本的 BGE 语义向量")
    parser.add_argument("text", nargs="?", help="输入文本；为空则从标准输入读取")
    parser.add_argument("--no-normalize", action="store_true", help="不对嵌入向量做归一化")
    args = parser.parse_args()

    if args.text is None:
        args.text = input().strip()

    vec = embed_text(args.text, normalize=not args.no_normalize)
    print(json.dumps(vec))


