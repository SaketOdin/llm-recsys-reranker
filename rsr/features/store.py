"""Item catalog and the (offline-built, online-read) feature store.

Everything is computed from a single interaction window that ends at ``ref_ts``; the same
object is used to build ranker training rows and to serve requests, so offline and online
features come from one code path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from rsr.domain import Vocab

DAY_S = 86_400.0


class Catalog:
    def __init__(self, items: pd.DataFrame) -> None:
        self.items = items.reset_index(drop=True).copy()
        self.vocab = Vocab(self.items["item_id"].to_numpy())
        genre_lists = [[g for g in str(s).split("|") if g] for s in self.items["genres"]]
        self.genre_names = sorted({g for gs in genre_lists for g in gs})
        gidx = {g: i for i, g in enumerate(self.genre_names)}
        self.genres = np.zeros((len(self.items), len(self.genre_names)), dtype=np.float32)
        for i, gs in enumerate(genre_lists):
            for g in gs:
                self.genres[i, gidx[g]] = 1.0
        self.genre_lists = genre_lists
        self.titles = self.items["title"].astype(str).tolist()
        self.years = self.items["year"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.vocab)

    def genre_vector(self, weights: dict[str, float]) -> np.ndarray:
        vec = np.zeros(len(self.genre_names), dtype=np.float32)
        for g, w in weights.items():
            if g in self.genre_names:
                vec[self.genre_names.index(g)] = w
        return vec


@dataclass
class FeatureStore:
    ref_ts: int
    users: Vocab
    item_count: np.ndarray  # interactions per item in the window
    item_mean_rating: np.ndarray  # Bayesian-smoothed mean rating
    item_last_ts: np.ndarray  # 0 if never seen
    item_pop_score: np.ndarray  # time-decayed positive count (popularity source)
    item_novelty: np.ndarray  # -log2 p(item), p = (users who saw it + 1) / (n_users + 1)
    user_count: np.ndarray
    user_mean_rating: np.ndarray
    user_last_ts: np.ndarray
    user_genre_profile: np.ndarray  # (n_users, n_genres), L2-normalised, rating-weighted
    seen_indptr: np.ndarray  # CSR of items each user interacted with (for exclusion)
    seen_indices: np.ndarray
    recent_pos: dict[int, list[int]]  # user idx -> up to 5 most recent positive item idx

    def seen(self, user_idx: int) -> np.ndarray:
        return self.seen_indices[self.seen_indptr[user_idx]:self.seen_indptr[user_idx + 1]]

    @property
    def n_users(self) -> int:
        return len(self.users)

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path, ref_ts=np.array([self.ref_ts]), user_ids=self.users.ids, item_count=self.item_count,
            item_mean_rating=self.item_mean_rating, item_last_ts=self.item_last_ts,
            item_pop_score=self.item_pop_score, item_novelty=self.item_novelty, user_count=self.user_count,
            user_mean_rating=self.user_mean_rating, user_last_ts=self.user_last_ts,
            user_genre_profile=self.user_genre_profile, seen_indptr=self.seen_indptr,
            seen_indices=self.seen_indices,
            recent_users=np.array(list(self.recent_pos.keys()), dtype=np.int64),
            recent_items=np.array([(v + [-1] * 5)[:5] for v in self.recent_pos.values()], dtype=np.int64)
            .reshape(-1, 5),
        )

    @classmethod
    def load(cls, path: Path) -> FeatureStore:
        z = np.load(path)
        recent = {int(u): [int(i) for i in row if i >= 0] for u, row in zip(z["recent_users"], z["recent_items"],
                                                                            strict=True)}
        return cls(
            ref_ts=int(z["ref_ts"][0]), users=Vocab(z["user_ids"]), item_count=z["item_count"],
            item_mean_rating=z["item_mean_rating"], item_last_ts=z["item_last_ts"],
            item_pop_score=z["item_pop_score"], item_novelty=z["item_novelty"], user_count=z["user_count"],
            user_mean_rating=z["user_mean_rating"], user_last_ts=z["user_last_ts"],
            user_genre_profile=z["user_genre_profile"], seen_indptr=z["seen_indptr"],
            seen_indices=z["seen_indices"], recent_pos=recent,
        )


def interaction_matrix(window: pd.DataFrame, users: Vocab, catalog: Catalog, alpha: float) -> sparse.csr_matrix:
    """Implicit-feedback confidence matrix: c_ui = 1 + alpha * (rating / 5)."""
    rows = users.map(window["user_id"])
    cols = catalog.vocab.map(window["item_id"])
    vals = 1.0 + alpha * (window["rating"].to_numpy(dtype=np.float64) / 5.0)
    m = sparse.csr_matrix((vals, (rows, cols)), shape=(len(users), len(catalog)))
    m.sum_duplicates()
    return m


def build_feature_store(window: pd.DataFrame, catalog: Catalog, ref_ts: int, positive_rating: float,
                        half_life_days: float = 180.0) -> FeatureStore:
    window = window[window["item_id"].isin(catalog.vocab.ids)]
    users = Vocab(np.sort(window["user_id"].unique()))
    n_items, n_users = len(catalog), len(users)
    u = users.map(window["user_id"])
    i = catalog.vocab.map(window["item_id"])
    r = window["rating"].to_numpy(dtype=np.float64)
    ts = window["timestamp"].to_numpy(dtype=np.int64)

    item_count = np.bincount(i, minlength=n_items).astype(np.float64)
    global_mean = float(r.mean()) if len(r) else 3.5
    prior = 5.0
    item_sum = np.bincount(i, weights=r, minlength=n_items)
    item_mean = (item_sum + prior * global_mean) / (item_count + prior)
    item_last = np.zeros(n_items, dtype=np.int64)
    np.maximum.at(item_last, i, ts)
    decay = np.power(0.5, (ref_ts - ts) / (half_life_days * DAY_S))
    pos = r >= positive_rating
    item_pop = np.bincount(i[pos], weights=decay[pos], minlength=n_items)
    users_per_item = np.bincount(i, minlength=n_items)  # one interaction per (user, item) in these datasets
    novelty = -np.log2((users_per_item + 1.0) / (n_users + 1.0))

    user_count = np.bincount(u, minlength=n_users).astype(np.float64)
    user_mean = np.bincount(u, weights=r, minlength=n_users) / np.maximum(user_count, 1)
    user_last = np.zeros(n_users, dtype=np.int64)
    np.maximum.at(user_last, u, ts)

    weights = sparse.csr_matrix(((r - 2.5), (u, i)), shape=(n_users, n_items))
    profile = np.asarray(weights @ catalog.genres)
    norms = np.linalg.norm(profile, axis=1, keepdims=True)
    profile = (profile / np.where(norms == 0, 1, norms)).astype(np.float32)

    seen = sparse.csr_matrix((np.ones_like(r), (u, i)), shape=(n_users, n_items))
    seen.sum_duplicates()
    seen.sort_indices()

    recent: dict[int, list[int]] = {}
    order = np.argsort(ts)[::-1]
    for k in order:
        if not pos[k]:
            continue
        lst = recent.setdefault(int(u[k]), [])
        if len(lst) < 5:
            lst.append(int(i[k]))

    return FeatureStore(
        ref_ts=ref_ts, users=users, item_count=item_count, item_mean_rating=item_mean, item_last_ts=item_last,
        item_pop_score=item_pop, item_novelty=novelty, user_count=user_count, user_mean_rating=user_mean,
        user_last_ts=user_last, user_genre_profile=profile, seen_indptr=seen.indptr.astype(np.int64),
        seen_indices=seen.indices.astype(np.int64), recent_pos=recent,
    )
