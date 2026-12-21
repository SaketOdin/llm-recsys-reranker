"""Implicit-feedback ALS (Hu, Koren & Volinsky 2008) in NumPy.

Written out rather than pulled from the ``implicit`` package so it installs everywhere
(Windows + Linux, no compiler) and so the update equations are visible:

    x_u = (YᵀY + Yᵀ(C_u - I)Y + λI)⁻¹ Yᵀ C_u p(u)

with p_ui = 1 for observed pairs and c_ui = 1 + alpha * rating / 5 (see ``interaction_matrix``).
The YᵀY trick keeps each solve at O(f² · n_u + f³) instead of touching every item.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

from rsr.candidates.ann import ExactIndex, FaissHNSWIndex, search_excluding


def _solve_side(c: sparse.csr_matrix, fixed: np.ndarray, reg: float) -> np.ndarray:
    f = fixed.shape[1]
    gram = fixed.T @ fixed + reg * np.eye(f)
    out = np.zeros((c.shape[0], f), dtype=np.float64)
    for row in range(c.shape[0]):
        start, end = c.indptr[row], c.indptr[row + 1]
        if start == end:
            continue
        idx = c.indices[start:end]
        conf = c.data[start:end]
        y = fixed[idx]
        a = gram + (y.T * (conf - 1.0)) @ y
        b = y.T @ conf
        out[row] = np.linalg.solve(a, b)
    return out


class ALSModel:
    def __init__(self, user_factors: np.ndarray, item_factors: np.ndarray) -> None:
        self.user_factors = user_factors.astype(np.float32)
        self.item_factors = item_factors.astype(np.float32)

    @classmethod
    def fit(cls, conf: sparse.csr_matrix, factors: int, iterations: int, reg: float, seed: int) -> ALSModel:
        rng = np.random.default_rng(seed)
        n_users, n_items = conf.shape
        users = rng.normal(0, 0.01, size=(n_users, factors))
        items = rng.normal(0, 0.01, size=(n_items, factors))
        conf_t = conf.T.tocsr()
        for _ in range(iterations):
            users = _solve_side(conf, items, reg)
            items = _solve_side(conf_t, users, reg)
        return cls(users, items)

    def score(self, user_idx: int, item_idx: np.ndarray) -> np.ndarray:
        return self.item_factors[item_idx] @ self.user_factors[user_idx]

    def save(self, path: Path) -> None:
        np.savez_compressed(path, user_factors=self.user_factors, item_factors=self.item_factors)

    @classmethod
    def load(cls, path: Path) -> ALSModel:
        z = np.load(path)
        return cls(z["user_factors"], z["item_factors"])


class ALSSource:
    name = "als"

    def __init__(self, model: ALSModel, index: ExactIndex | FaissHNSWIndex) -> None:
        self.model = model
        self.index = index

    def retrieve(self, user_idx: int | None, n: int, exclude: np.ndarray,
                 genre_hint: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if user_idx is None:  # MF has nothing to say about a user it has never seen
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        return search_excluding(self.index, self.model.user_factors[user_idx], n, exclude)
