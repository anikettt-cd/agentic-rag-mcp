"""SQLite store for chunks and their embeddings. Shared safely between the API and MCP server processes."""
import sqlite3
import threading
from pathlib import Path

import numpy as np


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(
            """CREATE TABLE IF NOT EXISTS docs(name TEXT PRIMARY KEY, hash TEXT, size INTEGER);
               CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, doc TEXT, section TEXT, text TEXT, embedding BLOB);
               CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);"""
        )

    def get_meta(self, key: str, default: str = "") -> str:
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def _bump(self):
        self.db.execute("INSERT INTO meta VALUES('version', '1') ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER)+1")

    def version(self) -> int:
        return int(self.get_meta("version", "0"))

    def doc_hashes(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT name, hash FROM docs"))

    def reset(self, embed_model: str):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("DELETE FROM docs"); self.db.execute("DELETE FROM chunks")
            self.db.execute("INSERT INTO meta VALUES('embed_model', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (embed_model,))
            self._bump(); self.db.execute("COMMIT")

    def replace_doc(self, name: str, digest: str, size: int, rows: list[tuple]):
        """rows: (id, section, text, embedding ndarray). One transaction, so readers never see half a document."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("DELETE FROM chunks WHERE doc=?", (name,))
            self.db.execute("INSERT INTO docs VALUES(?,?,?) ON CONFLICT(name) DO UPDATE SET hash=excluded.hash, size=excluded.size", (name, digest, size))
            self.db.executemany("INSERT INTO chunks VALUES(?,?,?,?,?)", [(i, name, s, t, v.astype(np.float32).tobytes()) for i, s, t, v in rows])
            self._bump(); self.db.execute("COMMIT")

    def remove_doc(self, name: str):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("DELETE FROM chunks WHERE doc=?", (name,)); self.db.execute("DELETE FROM docs WHERE name=?", (name,))
            self._bump(); self.db.execute("COMMIT")

    def load(self):
        rows = self.db.execute("SELECT id, doc, section, text, embedding FROM chunks ORDER BY id").fetchall()
        matrix = np.stack([np.frombuffer(r[4], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1), np.float32)
        return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows], matrix

    def counts(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT doc, COUNT(*) FROM chunks GROUP BY doc"))
