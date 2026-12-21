"""Core domain types shared by every stage of the funnel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

ITEM_COLUMNS = ["item_id", "title", "genres", "year"]
INTERACTION_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


@dataclass
class Dataset:
    """A catalog plus an interaction log.

    ``items``: item_id (int), title (str), genres (pipe-separated str), year (int, 0 if unknown).
    ``interactions``: user_id (int), item_id (int), rating (float), timestamp (int, unix seconds).
    """

    name: str
    items: pd.DataFrame
    interactions: pd.DataFrame

    def __post_init__(self) -> None:
        missing_i = set(ITEM_COLUMNS) - set(self.items.columns)
        missing_x = set(INTERACTION_COLUMNS) - set(self.interactions.columns)
        if missing_i or missing_x:
            raise ValueError(f"dataset is missing columns: items={missing_i} interactions={missing_x}")


class Vocab:
    """Bidirectional map between raw ids and contiguous indices."""

    def __init__(self, ids: list[int] | np.ndarray) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self._index = {int(v): i for i, v in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, raw: object) -> bool:
        return raw in self._index

    def idx(self, raw: int) -> int:
        return self._index[int(raw)]

    def get(self, raw: int) -> int | None:
        return self._index.get(int(raw))

    def raw(self, idx: int) -> int:
        return int(self.ids[idx])

    def map(self, raws: pd.Series | np.ndarray) -> np.ndarray:
        return np.fromiter((self._index[int(r)] for r in raws), dtype=np.int64, count=len(raws))


@dataclass
class RankedItem:
    item_idx: int
    score: float
    reason: str | None = None


LLMStatus = Literal["used", "partial", "fallback", "skipped", "disabled"]


@dataclass
class LLMOutcome:
    """What happened in the LLM stage; returned to the caller and logged."""

    status: LLMStatus
    reason: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    valid_items: int = 0
    dropped_items: int = 0


@dataclass
class Recommendation:
    user_id: int | None
    items: list[RankedItem]
    stage_ms: dict[str, float]
    llm: LLMOutcome
    cold_start: bool
    candidate_count: int
