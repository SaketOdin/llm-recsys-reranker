"""Popularity baseline: time-decayed count of positive interactions."""

from __future__ import annotations

import numpy as np


class PopularitySource:
    name = "popularity"

    def __init__(self, pop_score: np.ndarray, item_genres: np.ndarray) -> None:
        self._score = pop_score.astype(np.float64)
        self._genres = item_genres
        self._order = np.argsort(-self._score, kind="stable")

    def retrieve(self, user_idx: int | None, n: int, exclude: np.ndarray,
                 genre_hint: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if genre_hint is not None and np.any(genre_hint > 0):
            # cold start with a stated intent: popularity within the hinted genres
            match = (self._genres @ np.clip(genre_hint, 0, None)) > 0
            boosted = self._score * np.where(match, 1.0, 0.05)
            order = np.argsort(-boosted, kind="stable")
            scores = boosted
        else:
            order, scores = self._order, self._score
        if len(exclude):
            order = order[~np.isin(order, exclude)]
        top = order[:n]
        return top.astype(np.int64), scores[top]
