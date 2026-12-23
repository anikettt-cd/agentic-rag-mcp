"""Hybrid retrieval: dense embeddings + BM25, fused with Reciprocal Rank Fusion, then cross-encoder reranking."""
import hashlib
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path

import numpy as np

import models
from chunker import chunk_document
from store import Store

SUPPORTED = {".md", ".txt"}  # PDFs and Word files are converted to .txt at upload
MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
POOL, RRF_K = 20, 60
STOPWORDS = set("a an and are as at be by for from how in is it of on or that the this to was what when which with".split())


def docs_path() -> Path:
    return Path(os.getenv("DOCS_DIR") or Path(__file__).parent / "docs")


def index_path() -> Path:
    return Path(os.getenv("INDEX_DB") or Path(__file__).parent / "data" / "index.db")


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(t)) for t in texts]
        self.length = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.length) / len(texts)) if texts else 1
        self.df = Counter(term for counts in self.tf for term in counts)

    def top(self, query: str, n: int, allowed: set[int] | None) -> list[tuple[int, float]]:
        total, scored = len(self.tf), []
        for i, counts in enumerate(self.tf):
            if allowed is not None and i not in allowed:
                continue
            score = 0.0
            for term in set(tokenize(query)):
                freq = counts.get(term, 0)
                if freq:
                    idf = math.log(1 + (total - self.df[term] + 0.5) / (self.df[term] + 0.5))
                    score += idf * freq * (self.k1 + 1) / (freq + self.k1 * (1 - self.b + self.b * self.length[i] / self.avg))
            if score > 0:
                scored.append((i, score))
        return sorted(scored, key=lambda pair: -pair[1])[:n]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: each list contributes 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


class Retriever:
    def __init__(self, docs_dir: Path, store: Store, embed_name: str, rerank_name: str, mode: str):
        if mode not in MODES:
            raise ValueError(f"RETRIEVAL_MODE must be one of {MODES}")
        self.docs_dir, self.store, self.embed_name, self.rerank_name, self.mode = docs_dir, store, embed_name, rerank_name, mode
        self._embed_fn = self._rerank_fn = None
        self._rerank_loaded = False
        self._model_lock = threading.Lock()
        self._loaded, self._synced = -1, False
        self.ids, self.docs, self.sections, self.texts, self.matrix, self.bm25 = [], [], [], [], np.zeros((0, 1)), None

    # --- models (lazy, thread-safe) ---
    def embed(self, texts: list[str]) -> np.ndarray:
        with self._model_lock:
            if self._embed_fn is None:
                self._embed_fn = models.load_embedder(self.embed_name)
        return self._embed_fn(texts)

    def reranker(self):
        with self._model_lock:
            if not self._rerank_loaded:
                self._rerank_fn, self._rerank_loaded = models.load_reranker(self.rerank_name), True
        return self._rerank_fn

    def warm(self):
        self.embed(["warm up"])
        if self.mode == "hybrid_rerank":
            self.reranker()

    # --- indexing ---
    def sync(self) -> None:
        """Make the index match the docs folder. Only new or changed files are re-embedded."""
        self._synced = True
        if self.store.get_meta("embed_model") != self.embed_name:
            self.store.reset(self.embed_name)  # vectors from another model are not comparable
        files = {p.name: p for p in self.docs_dir.glob("*") if p.is_file() and p.suffix.lower() in SUPPORTED} if self.docs_dir.exists() else {}
        indexed = self.store.doc_hashes()
        for name in set(indexed) - set(files):
            self.store.remove_doc(name)
        for name, path in files.items():
            data = path.read_bytes()
            digest = hashlib.sha1(data).hexdigest()
            if indexed.get(name) == digest:
                continue
            chunks = chunk_document(data.decode("utf-8", errors="replace"))
            if not chunks:
                self.store.remove_doc(name)
                continue
            vectors = self.embed([c.embed_text for c in chunks])
            rows = [(f"{name}#{i}", c.section, c.text, v) for i, (c, v) in enumerate(zip(chunks, vectors))]
            self.store.replace_doc(name, digest, len(data), rows)

    def refresh(self) -> None:
        if not self._synced:
            self.sync()
        version = self.store.version()
        if version != self._loaded:  # another process (the API) changed the index
            self.ids, self.docs, self.sections, self.texts, self.matrix = self.store.load()
            self.bm25 = BM25([f"{s}\n{t}" for s, t in zip(self.sections, self.texts)])
            self._loaded = version

    def chunks(self) -> dict[str, str]:
        self.refresh()
        return dict(zip(self.ids, self.texts))

    # --- search ---
    def search(self, query: str, top_k: int = 4, only: list[str] | None = None, mode: str | None = None) -> list[dict]:
        self.refresh()
        mode = mode or self.mode
        allowed = None if only is None else {i for i, d in enumerate(self.docs) if d in only}
        if not self.ids or allowed == set():
            return []

        sparse = [i for i, _ in self.bm25.top(query, POOL, allowed)]
        dense: list[int] = []
        if mode != "bm25":
            sims = self.matrix @ self.embed([query])[0]
            candidates = np.array(sorted(allowed)) if allowed is not None else np.arange(len(self.ids))
            dense = [int(candidates[j]) for j in np.argsort(-sims[candidates])[:POOL]]

        if mode == "bm25":
            ranked = [(i, s) for i, s in self.bm25.top(query, POOL, allowed)]
        elif mode == "dense":
            ranked = [(i, float(sims[i])) for i in dense]
        else:
            ranked = rrf([dense, sparse])
            rerank = self.reranker() if mode == "hybrid_rerank" else None
            if rerank:
                pool = [i for i, _ in ranked[:POOL]]
                scores = rerank(query, [f"{self.sections[i]}\n{self.texts[i]}".strip() for i in pool])
                ranked = sorted(zip(pool, scores), key=lambda pair: -pair[1])

        return [{"id": self.ids[i], "score": round(float(s), 3), "section": self.sections[i], "text": self.texts[i]}
                for i, s in ranked[:max(top_k, 0)]]


_cache: dict[tuple, Retriever] = {}


def get_retriever() -> Retriever:
    settings = (str(docs_path()), str(index_path()), os.getenv("EMBED_MODEL") or models.DEFAULT_EMBED,
                os.getenv("RERANK_MODEL", models.DEFAULT_RERANK), os.getenv("RETRIEVAL_MODE") or "hybrid_rerank")
    if settings not in _cache:
        _cache[settings] = Retriever(Path(settings[0]), Store(settings[1]), *settings[2:])
    return _cache[settings]
