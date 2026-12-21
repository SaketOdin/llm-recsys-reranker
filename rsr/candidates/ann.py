"""ANN adapters for maximum-inner-product search: FAISS HNSW and an exact NumPy baseline."""

from __future__ import annotations

import numpy as np
import structlog

log = structlog.get_logger(__name__)


class ExactIndex:
    """Brute-force inner product. Ground truth for ANN recall, and the fallback if FAISS is absent."""

    name = "exact"

    def __init__(self, vectors: np.ndarray) -> None:
        self._v = np.ascontiguousarray(vectors, dtype=np.float32)

    def search(self, query: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        scores = self._v @ query.astype(np.float32)
        n = min(n, len(scores))
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top], kind="stable")]
        return top.astype(np.int64), scores[top]


class FaissHNSWIndex:
    """HNSW graph over item vectors with the inner-product metric."""

    name = "faiss-hnsw"

    def __init__(self, vectors: np.ndarray, m: int = 32, ef_search: int = 128, ef_construction: int = 200) -> None:
        import faiss

        v = np.ascontiguousarray(vectors, dtype=np.float32)
        self._index = faiss.IndexHNSWFlat(v.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        self._index.hnsw.efConstruction = ef_construction
        self._index.add(v)
        self._index.hnsw.efSearch = ef_search
        self._n = v.shape[0]

    def search(self, query: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        n = min(n, self._n)
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        self._index.hnsw.efSearch = max(self._index.hnsw.efSearch, n)
        scores, ids = self._index.search(q, n)
        keep = ids[0] >= 0
        return ids[0][keep].astype(np.int64), scores[0][keep]


def build_index(vectors: np.ndarray, backend: str, m: int = 32, ef_search: int = 128) -> ExactIndex | FaissHNSWIndex:
    if backend == "faiss":
        try:
            return FaissHNSWIndex(vectors, m=m, ef_search=ef_search)
        except ImportError:
            log.warning("ann.faiss_unavailable", fallback="exact")
    return ExactIndex(vectors)


def ann_recall(ann: ExactIndex | FaissHNSWIndex, exact: ExactIndex, queries: np.ndarray, k: int) -> float:
    """Mean overlap@k between the ANN index and exact search."""
    if len(queries) == 0:
        return 1.0
    hits = 0
    for q in queries:
        a, _ = ann.search(q, k)
        e, _ = exact.search(q, k)
        hits += len(set(a.tolist()) & set(e.tolist()))
    return hits / (k * len(queries))


def search_excluding(index: ExactIndex | FaissHNSWIndex, query: np.ndarray, n: int,
                     exclude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Over-fetch by the size of ``exclude`` and filter it out."""
    ids, scores = index.search(query, n + len(exclude))
    if len(exclude):
        keep = ~np.isin(ids, exclude)
        ids, scores = ids[keep], scores[keep]
    return ids[:n], scores[:n]
