"""The trained model bundle for one interaction window, and how it is fitted, saved and loaded."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog

from rsr.candidates.als import ALSModel, ALSSource
from rsr.candidates.ann import build_index
from rsr.candidates.popularity import PopularitySource
from rsr.candidates.two_tower import TwoTowerModel, TwoTowerSource
from rsr.config import Settings
from rsr.features.store import Catalog, FeatureStore, build_feature_store, interaction_matrix
from rsr.ports import CandidateSource
from rsr.ranking.ltr import SOURCES, CandidateSet, LtrRanker, build_features

log = structlog.get_logger(__name__)

_EMPTY = np.empty(0, dtype=np.int64)


@dataclass
class Models:
    catalog: Catalog
    store: FeatureStore
    als: ALSModel
    two_tower: TwoTowerModel
    settings: Settings
    ranker: LtrRanker | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        s = self.settings
        self.popularity = PopularitySource(self.store.item_pop_score, self.catalog.genres)
        self.als_source = ALSSource(self.als, build_index(self.als.item_factors, s.ann_backend, s.hnsw_m,
                                                          s.hnsw_ef_search))
        self.tt_source = TwoTowerSource(self.two_tower, build_index(self.two_tower.item_emb, s.ann_backend,
                                                                    s.hnsw_m, s.hnsw_ef_search))
        self.sources: dict[str, CandidateSource] = {
            "popularity": self.popularity, "als": self.als_source, "two_tower": self.tt_source,
        }

    def user_idx(self, user_id: int | None) -> int | None:
        return None if user_id is None else self.store.users.get(user_id)

    def exclude_for(self, user_idx: int | None) -> np.ndarray:
        return self.store.seen(user_idx) if user_idx is not None else _EMPTY

    def retrieve(self, user_idx: int | None, n_per_source: int, genre_hint: np.ndarray | None = None,
                 sources: tuple[str, ...] = SOURCES) -> CandidateSet:
        exclude = self.exclude_for(user_idx)
        order: list[int] = []
        seen: set[int] = set()
        per_source: dict[str, np.ndarray] = {}
        for name in sources:
            ids, _ = self.sources[name].retrieve(user_idx, n_per_source, exclude, genre_hint)
            per_source[name] = ids
            for i in ids.tolist():
                if i not in seen:
                    seen.add(i)
                    order.append(i)
        items = np.asarray(order, dtype=np.int64)
        pos = {i: j for j, i in enumerate(order)}
        ranks: dict[str, np.ndarray] = {}
        for name in SOURCES:
            r = np.full(len(items), -1, dtype=np.int64)
            for rank, i in enumerate(per_source.get(name, _EMPTY).tolist()):
                r[pos[i]] = rank
            ranks[name] = r
        return CandidateSet(items=items, ranks=ranks)

    def rank(self, user_idx: int | None, cands: CandidateSet,
             genre_hint: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Score candidates with the learned ranker; returns (items, scores) best first."""
        if len(cands.items) == 0:
            return cands.items, np.empty(0)
        if self.ranker is None:
            raise RuntimeError("no ranker trained")
        x = build_features(self, user_idx, cands, genre_hint)
        scores = self.ranker.predict(x)
        order = np.argsort(-scores, kind="stable")
        return cands.items[order], scores[order]

    # ---- persistence -------------------------------------------------------------------------
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.catalog.items.to_csv(folder / "items.csv", index=False)
        self.store.save(folder / "feature_store.npz")
        self.als.save(folder / "als.npz")
        self.two_tower.save(folder)
        if self.ranker is not None:
            self.ranker.save(folder / "ranker.txt")
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str))

    @classmethod
    def load(cls, folder: Path, settings: Settings) -> Models:
        if not (folder / "meta.json").exists():
            raise FileNotFoundError(f"no trained artifacts in {folder} - run `rsr train` first")
        items = pd.read_csv(folder / "items.csv", keep_default_na=False)
        ranker = LtrRanker.load(folder / "ranker.txt") if (folder / "ranker.txt").exists() else None
        return cls(catalog=Catalog(items), store=FeatureStore.load(folder / "feature_store.npz"),
                   als=ALSModel.load(folder / "als.npz"), two_tower=TwoTowerModel.load(folder),
                   settings=settings, ranker=ranker, meta=json.loads((folder / "meta.json").read_text()))


def fit_models(window: pd.DataFrame, catalog: Catalog, ref_ts: int, settings: Settings) -> Models:
    """Fit feature store + popularity + ALS + two-tower on one interaction window."""
    s = settings
    t0 = time.perf_counter()
    store = build_feature_store(window, catalog, ref_ts, s.positive_rating)
    window = window[window["user_id"].isin(store.users.ids) & window["item_id"].isin(catalog.vocab.ids)]
    conf = interaction_matrix(window, store.users, catalog, s.als_alpha)
    t1 = time.perf_counter()
    als = ALSModel.fit(conf, s.als_factors, s.als_iterations, s.als_reg, s.seed)
    t2 = time.perf_counter()
    tt = TwoTowerModel.fit(window, catalog, store, s.positive_rating, s.tt_dim, s.tt_epochs, s.tt_batch_size,
                           s.tt_lr, s.tt_id_dropout, s.seed)
    t3 = time.perf_counter()
    timings = {"features_s": round(t1 - t0, 2), "als_s": round(t2 - t1, 2), "two_tower_s": round(t3 - t2, 2)}
    log.info("models.fit", users=store.n_users, items=len(catalog), interactions=len(window), **timings)
    return Models(catalog=catalog, store=store, als=als, two_tower=tt, settings=s,
                  meta={"ref_ts": ref_ts, "n_users": store.n_users, "n_items": len(catalog),
                        "n_interactions": len(window), "fit_timings": timings})
