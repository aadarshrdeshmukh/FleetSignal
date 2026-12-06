"""Cosine retrieval with optional maximal marginal relevance and local reranking."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import numpy as np
from sentence_transformers import CrossEncoder

from rag.ingest import DB_DIR, active_collection, embed


class Passage(TypedDict):
    """An exact runbook excerpt with its dense retrieval score."""
    source: str
    section: str
    text: str
    score: float


@lru_cache(maxsize=1)
def _reranker(path: Path) -> CrossEncoder:
    """Open an explicitly supplied local cross-encoder model."""
    if not path.is_dir():
        raise FileNotFoundError(f"Local reranker directory missing: {path}")
    return CrossEncoder(str(path.resolve()), device="cpu", local_files_only=True)


def _diverse_order(relevance: np.ndarray, vectors: np.ndarray, k: int) -> list[int]:
    """Select passages by query relevance minus similarity to previously selected passages."""
    chosen = [int(np.argmax(relevance))]
    while len(chosen) < min(k, len(relevance)):
        redundancy = (vectors @ vectors[chosen].T).max(axis=1)
        merit = .7 * relevance - .3 * redundancy
        merit[chosen] = -np.inf
        chosen.append(int(np.argmax(merit)))
    return chosen


def retrieve(query: str, k: int = 3, mmr: bool = False, *, db_dir: Path = DB_DIR,
             rerank_model: Path | None = None) -> list[Passage]:
    """Return up to k passages. Scores always report original dense cosine similarity."""
    if not query.strip() or k < 1:
        raise ValueError("Specify a question and positive k")
    collection = active_collection(db_dir)
    count = collection.count()
    if not count:
        return []
    fetch = min(count, k * 4 if mmr or rerank_model else k)
    fields = ["documents", "metadatas", "distances"]
    if mmr:
        fields.append("embeddings")
    result = collection.query(query_embeddings=embed([query]).tolist(), n_results=fetch,
                              include=fields)
    relevance = 1.0 - np.asarray(result["distances"][0])
    docs, metadata = result["documents"][0], result["metadatas"][0]
    pool = list(range(len(relevance)))
    if mmr:
        pool = _diverse_order(relevance, np.asarray(result["embeddings"][0]),
                              2 * k if rerank_model else k)
    if rerank_model:
        predictions = _reranker(Path(rerank_model)).predict([(query, docs[i]) for i in pool],
                                                           show_progress_bar=False)
        pool = [pool[i] for i in np.argsort(-np.asarray(predictions).reshape(-1), kind="stable")]
    return [Passage(source=metadata[i]["source"], section=metadata[i]["section"],
                    text=docs[i], score=float(relevance[i])) for i in pool[:k]]
