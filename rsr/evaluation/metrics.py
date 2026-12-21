"""Ranking and beyond-accuracy metrics. ``rec`` is an ordered list, ``rel`` the held-out relevant set."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np


def recall_at_k(rec: Sequence[int], rel: set[int], k: int) -> float:
    if not rel:
        return 0.0
    return len(set(rec[:k]) & rel) / len(rel)


def ndcg_at_k(rec: Sequence[int], rel: set[int], k: int) -> float:
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, x in enumerate(rec[:k]) if x in rel)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg


def ap_at_k(rec: Sequence[int], rel: set[int], k: int) -> float:
    """Average precision truncated at k (MAP@k when averaged over users)."""
    if not rel:
        return 0.0
    hits, score = 0, 0.0
    for i, x in enumerate(rec[:k]):
        if x in rel:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(rel), k)


def intra_list_diversity(items: Sequence[int], genres: np.ndarray) -> float:
    """Mean pairwise genre Jaccard distance within one list (1 = no shared genres anywhere)."""
    if len(items) < 2:
        return 0.0
    g = genres[list(items)] > 0
    inter = g.astype(np.float32) @ g.T.astype(np.float32)
    sizes = g.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - inter
    jac = np.where(union > 0, inter / np.where(union == 0, 1, union), 0.0)
    iu = np.triu_indices(len(items), k=1)
    return float(np.mean(1.0 - jac[iu]))


def novelty(items: Sequence[int], item_novelty: np.ndarray) -> float:
    """Mean self-information -log2 p(item) of the recommended items (higher = less mainstream)."""
    return float(np.mean(item_novelty[list(items)])) if len(items) else 0.0


def catalog_coverage(lists: Iterable[Sequence[int]], n_items: int, k: int) -> float:
    seen: set[int] = set()
    for lst in lists:
        seen.update(lst[:k])
    return len(seen) / n_items if n_items else 0.0
