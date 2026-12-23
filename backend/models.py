"""Embedding and reranking models. Loaded lazily so tools that do not search start fast."""
import re
import zlib

import numpy as np

DEFAULT_EMBED = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANK = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _need_sentence_transformers(error: ImportError):
    return RuntimeError(
        "sentence-transformers is not installed (pip install sentence-transformers). "
        "For an offline test mode only, set EMBED_MODEL=hash and RERANK_MODEL=overlap."
    )


def hash_embedder(dim: int = 256):
    """Bag-of-words hashing. A test backend with no semantics beyond shared words."""
    def embed(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                out[i, zlib.crc32(token.encode()) % dim] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    return embed


def overlap_reranker():
    def rerank(query: str, passages: list[str]) -> list[float]:
        words = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [float(len(words & set(re.findall(r"[a-z0-9]+", p.lower())))) for p in passages]
    return rerank


def load_embedder(name: str):
    if name == "hash":
        return hash_embedder()
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise _need_sentence_transformers(error)
    model = SentenceTransformer(name)
    return lambda texts: model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


def load_reranker(name: str):
    if name in ("", "none"):
        return None
    if name == "overlap":
        return overlap_reranker()
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as error:
        raise _need_sentence_transformers(error)
    model = CrossEncoder(name)
    return lambda query, passages: [float(s) for s in model.predict([(query, p) for p in passages])]
