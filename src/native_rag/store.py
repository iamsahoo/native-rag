"""A tiny on-disk vector store: normalized float32 vectors + JSON metadata.

Layout of a database directory:
    index.json   - [{"id", "source", "content"}, ...] in row order
    vectors.npy  - float32 matrix, one L2-normalized row per document

Search is exact brute-force cosine similarity, which is plenty fast for
personal-scale collections (thousands of chunks).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from native_rag.models import Document

COLLECTION_NAME = "native-rag"
INDEX_FILE = "index.json"
VECTORS_FILE = "vectors.npy"


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    def similarity_search(self, query: str, k: int) -> list[Document]: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0  # leave all-zero vectors as zeros
    return matrix / norms


@dataclass
class _Row:
    id: str
    source: str
    content: str


def write_index(
    db_dir: str, rows: list[Document], ids: list[str], vectors: list[list[float]]
) -> None:
    """Persist `rows` and their embeddings into `db_dir` (created if needed)."""
    os.makedirs(db_dir, mode=0o755, exist_ok=True)
    meta = {
        "collection": COLLECTION_NAME,
        "documents": [
            {"id": i, "source": d.source, "content": d.content}
            for i, d in zip(ids, rows)
        ],
    }
    with open(os.path.join(db_dir, INDEX_FILE), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    vectors_path = os.path.join(db_dir, VECTORS_FILE)
    if rows:
        matrix = _normalize(np.asarray(vectors, dtype=np.float32))
        np.save(vectors_path, matrix)
    elif os.path.exists(vectors_path):
        os.remove(vectors_path)


class FileVectorStore:
    def __init__(self, db_dir: str, embedder: Embedder):
        self._embedder = embedder
        self._rows: list[_Row] = []
        self._matrix: np.ndarray | None = None

        index_path = os.path.join(db_dir, INDEX_FILE)
        if not os.path.exists(index_path):
            return
        with open(index_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        self._rows = [
            _Row(d["id"], d["source"], d["content"]) for d in meta.get("documents", [])
        ]
        if self._rows:
            self._matrix = np.load(os.path.join(db_dir, VECTORS_FILE))
            if self._matrix.shape[0] != len(self._rows):
                raise RuntimeError("Index is corrupted: row count mismatch.")

    def count(self) -> int:
        return len(self._rows)

    def similarity_search(self, query: str, k: int) -> list[Document]:
        if k < 1:
            k = 1
        n = self.count()
        if n == 0 or self._matrix is None:
            return []
        k = min(k, n)

        q = np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        if q.shape[0] != self._matrix.shape[1]:
            raise RuntimeError(
                "Embedding size does not match the index. "
                "Run `native-rag sync` to rebuild it."
            )
        q = _normalize(q.reshape(1, -1))[0]
        scores = self._matrix @ q
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            Document(content=self._rows[i].content, source=self._rows[i].source or "unknown")
            for i in order
        ]
