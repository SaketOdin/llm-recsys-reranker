"""Time-based splitting. No random splits anywhere: the future never leaks into training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TimeSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    cutoff: int


def time_split(interactions: pd.DataFrame, test_fraction: float) -> TimeSplit:
    """Global temporal cutoff: the last ``test_fraction`` of the timeline (by event count) is the test set."""
    if interactions.empty:
        raise ValueError("no interactions to split")
    cutoff = int(np.quantile(interactions["timestamp"].to_numpy(), 1.0 - test_fraction))
    train = interactions[interactions["timestamp"] < cutoff].reset_index(drop=True)
    test = interactions[interactions["timestamp"] >= cutoff].reset_index(drop=True)
    return TimeSplit(train=train, test=test, cutoff=cutoff)


@dataclass
class EvalTargets:
    """Held-out relevance per user, plus cold-start bookkeeping."""

    relevant: dict[int, set[int]]  # raw user_id -> raw item_ids rated >= positive in the test window
    cold_users: set[int]  # users with no train interactions
    cold_items: set[int]  # items with no train interactions


def eval_targets(split: TimeSplit, positive_rating: float) -> EvalTargets:
    train_users = set(split.train["user_id"].unique().tolist())
    train_items = set(split.train["item_id"].unique().tolist())
    seen = split.train.groupby("user_id")["item_id"].agg(set).to_dict()
    pos = split.test[split.test["rating"] >= positive_rating]
    relevant: dict[int, set[int]] = {}
    for uid, items in pos.groupby("user_id")["item_id"]:
        rel = set(items.tolist()) - seen.get(uid, set())
        if rel:
            relevant[int(uid)] = rel
    test_items = set(split.test["item_id"].unique().tolist())
    return EvalTargets(
        relevant=relevant,
        cold_users={u for u in relevant if u not in train_users},
        cold_items=test_items - train_items,
    )
