"""Learned ranker: LightGBM LambdaRank over user / item / context features.

Features are computed for every candidate regardless of which source proposed it (the ALS
and two-tower scores are dot products, cheap to evaluate), plus source-membership and
per-source rank features so the ranker can learn how much to trust each source.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import lightgbm as lgb
import numpy as np

from rsr.features.store import DAY_S

if TYPE_CHECKING:
    from rsr.models import Models

FEATURES = [
    "als_score", "tt_score", "pop_score_log", "item_log_count", "item_mean_rating", "item_recency_days",
    "item_age_years", "genre_affinity", "user_log_count", "user_mean_rating", "days_since_user_active",
    "in_popularity", "in_als", "in_two_tower", "rank_popularity", "rank_als", "rank_two_tower", "is_cold_item",
]
SOURCES = ("popularity", "als", "two_tower")


@dataclass
class CandidateSet:
    items: np.ndarray  # item indices, unique
    ranks: dict[str, np.ndarray]  # source -> 0-based rank per item, or -1 if that source did not propose it


def build_features(models: Models, user_idx: int | None, cands: CandidateSet,
                   genre_hint: np.ndarray | None, now_ts: int | None = None) -> np.ndarray:
    """Feature matrix (n_candidates, len(FEATURES)) for one user (``None`` = cold-start)."""
    s, items = models.store, cands.items
    now = now_ts if now_ts is not None else s.ref_ts
    m = len(items)
    out = np.zeros((m, len(FEATURES)), dtype=np.float32)
    col = {f: j for j, f in enumerate(FEATURES)}

    if user_idx is not None:
        out[:, col["als_score"]] = models.als.score(user_idx, items)
        uvec = models.two_tower.user_emb[user_idx]
        profile = s.user_genre_profile[user_idx]
        out[:, col["user_log_count"]] = np.log1p(s.user_count[user_idx])
        out[:, col["user_mean_rating"]] = s.user_mean_rating[user_idx]
        out[:, col["days_since_user_active"]] = (now - s.user_last_ts[user_idx]) / DAY_S
    else:
        has_hint = genre_hint is not None and bool(np.any(genre_hint > 0))
        uvec = models.two_tower.cold_user_embedding(genre_hint) if has_hint and genre_hint is not None else None
        profile = genre_hint if genre_hint is not None else np.zeros(models.catalog.genres.shape[1], np.float32)
        out[:, col["days_since_user_active"]] = -1.0
    if uvec is not None:
        out[:, col["tt_score"]] = models.two_tower.item_emb[items] @ uvec

    g = models.catalog.genres[items]
    gnorm = np.linalg.norm(g, axis=1) * max(float(np.linalg.norm(profile)), 1e-9)
    out[:, col["genre_affinity"]] = (g @ profile) / np.where(gnorm == 0, 1, gnorm)
    out[:, col["pop_score_log"]] = np.log1p(s.item_pop_score[items])
    out[:, col["item_log_count"]] = np.log1p(s.item_count[items])
    out[:, col["item_mean_rating"]] = s.item_mean_rating[items]
    last = s.item_last_ts[items]
    out[:, col["item_recency_days"]] = np.where(last > 0, (now - last) / DAY_S, 9999.0)
    years = models.catalog.years[items]
    ref_year = 1970 + now / (365.25 * DAY_S)
    out[:, col["item_age_years"]] = np.where(years > 0, ref_year - years, -1.0)
    out[:, col["is_cold_item"]] = (s.item_count[items] == 0).astype(np.float32)
    for src in SOURCES:
        r = cands.ranks.get(src, np.full(m, -1))
        out[:, col[f"in_{src}"]] = (r >= 0).astype(np.float32)
        out[:, col[f"rank_{src}"]] = np.where(r >= 0, r, 1000)
    return out


class LtrRanker:
    def __init__(self, booster: lgb.Booster) -> None:
        self.booster = booster

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, groups: list[int], rounds: int, learning_rate: float,
            num_leaves: int, seed: int) -> LtrRanker:
        params = {
            "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
            "learning_rate": learning_rate, "num_leaves": num_leaves, "min_data_in_leaf": 20,
            "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": seed,
            "deterministic": True, "num_threads": 1, "verbose": -1, "lambdarank_truncation_level": 20,
        }
        data = lgb.Dataset(x, label=y, group=groups, feature_name=FEATURES, free_raw_data=False)
        return cls(lgb.train(params, data, num_boost_round=rounds))

    def predict(self, x: np.ndarray) -> np.ndarray:
        # float64 input avoids a conversion copy inside LightGBM; measured faster than forcing one thread
        return np.asarray(self.booster.predict(np.asarray(x, dtype=np.float64)), dtype=np.float64)

    def feature_importance(self) -> dict[str, float]:
        gains = self.booster.feature_importance(importance_type="gain")
        total = float(np.sum(gains)) or 1.0
        return {f: round(float(g) / total, 4) for f, g in sorted(zip(FEATURES, gains, strict=True),
                                                                key=lambda kv: -kv[1])}

    def save(self, path: Path) -> None:
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> LtrRanker:
        return cls(lgb.Booster(model_file=str(path)))
