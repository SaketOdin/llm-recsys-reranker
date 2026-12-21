"""End-to-end training with leakage-safe windows.

    |---------------- train ----------------|----- test -----|
    |------- base -------|----- label ------|
                         ^ inner cutoff     ^ cutoff

1. Fit candidate generators + feature store on **base**; generate candidates for users active
   in **label**; label them with what those users actually did in **label**; train LambdaRank.
2. Refit generators + feature store on all of **train** (the ranker is kept), so evaluation
   on **test** uses the freshest models - exactly what a nightly retrain would do.
3. ``all_data=True`` refits the generators on train + test for serving (no evaluation then).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import structlog

from rsr.config import Settings
from rsr.data.split import TimeSplit, time_split
from rsr.domain import Dataset
from rsr.features.store import Catalog
from rsr.models import Models, fit_models
from rsr.ranking.ltr import LtrRanker, build_features

log = structlog.get_logger(__name__)


def graded_label(rating: float, positive: float) -> int:
    if rating >= max(positive + 0.5, 4.5):
        return 2
    return 1 if rating >= positive else 0


def build_ltr_data(models: Models, label_window: pd.DataFrame,
                   settings: Settings) -> tuple[np.ndarray, np.ndarray, list[int], dict[str, Any]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    groups: list[int] = []
    cold_groups = 0
    vocab = models.catalog.vocab
    for uid, grp in label_window.groupby("user_id"):
        labels = {vocab.idx(i): graded_label(r, settings.positive_rating)
                  for i, r in zip(grp["item_id"], grp["rating"], strict=True) if i in vocab}
        if not any(v > 0 for v in labels.values()):
            continue
        uidx = models.user_idx(int(uid))
        cands = models.retrieve(uidx, settings.candidates_per_source)
        y = np.array([labels.get(int(i), 0) for i in cands.items], dtype=np.int32)
        if y.sum() == 0:
            continue  # no positive among candidates: the group carries no ranking signal
        xs.append(build_features(models, uidx, cands, None))
        ys.append(y)
        groups.append(len(y))
        cold_groups += uidx is None
    if not groups:
        raise RuntimeError("no ranker training groups - dataset too small for the label window")
    x, y = np.vstack(xs), np.concatenate(ys)
    stats = {"groups": len(groups), "cold_user_groups": cold_groups, "rows": int(len(y)),
             "positive_rate": round(float((y > 0).mean()), 4)}
    return x, y, groups, stats


@dataclass
class TrainResult:
    models: Models
    split: TimeSplit
    report: dict[str, Any]


def train(dataset: Dataset, settings: Settings, all_data: bool = False) -> TrainResult:
    t0 = time.perf_counter()
    catalog = Catalog(dataset.items)
    split = time_split(dataset.interactions, settings.test_fraction)
    inner = time_split(split.train, settings.label_fraction)

    base = fit_models(inner.train, catalog, inner.cutoff, settings)
    x, y, groups, ltr_stats = build_ltr_data(base, inner.test, settings)
    ranker = LtrRanker.fit(x, y, groups, settings.ltr_rounds, settings.ltr_learning_rate, settings.ltr_num_leaves,
                           settings.seed)
    log.info("ranker.fit", **ltr_stats)

    if all_data:
        window, ref_ts = dataset.interactions, int(dataset.interactions["timestamp"].max()) + 1
    else:
        window, ref_ts = split.train, split.cutoff
    models = fit_models(window, catalog, ref_ts, settings)
    models.ranker = ranker
    report = {
        "dataset": dataset.name, "seed": settings.seed, "all_data": all_data,
        "interactions": len(dataset.interactions), "items": len(catalog),
        "users": int(dataset.interactions["user_id"].nunique()),
        "cutoff_ts": split.cutoff, "inner_cutoff_ts": inner.cutoff,
        "train_rows": len(split.train), "test_rows": len(split.test), "ltr": ltr_stats,
        "feature_importance": ranker.feature_importance(),
        "fit_timings": models.meta.get("fit_timings"), "train_seconds": round(time.perf_counter() - t0, 1),
    }
    models.meta.update({"dataset": dataset.name, "train_report": report})
    return TrainResult(models=models, split=split, report=report)
