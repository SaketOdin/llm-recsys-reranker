"""Ports: the interfaces the pipeline depends on. Adapters live in candidates/, llm/ and ranking/."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class AnnIndex(Protocol):
    """Maximum-inner-product search over item vectors."""

    name: str

    def search(self, query: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (item indices, scores) of the ``n`` best items for one query vector, best first."""
        ...


@runtime_checkable
class CandidateSource(Protocol):
    name: str

    def retrieve(self, user_idx: int | None, n: int, exclude: np.ndarray,
                 genre_hint: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return up to ``n`` (item indices, scores), best first, never including ``exclude``.

        ``user_idx`` is ``None`` for a cold-start user; ``genre_hint`` is an optional genre
        preference vector (e.g. parsed from the request's intent text).
        """
        ...


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @classmethod
    def from_api(cls, usage: Any) -> TokenUsage:
        return cls(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        )


@dataclass
class CandidateView:
    """What the LLM is shown about one candidate. ``handle`` is the only id it may answer with."""

    handle: str
    item_idx: int
    title: str
    genres: list[str]
    year: int
    model_rank: int


@dataclass
class RerankRequest:
    candidates: list[CandidateView]
    k: int
    intent: str | None
    liked_titles: list[str] = field(default_factory=list)
    top_genres: list[str] = field(default_factory=list)


@dataclass
class RerankResponse:
    data: dict[str, Any]  # parsed JSON: {"items": [{"id": handle, "reason": str}, ...]}
    usage: TokenUsage


class RerankModel(Protocol):
    """LLM port. Implementations: Claude (real) and deterministic fakes (tests, CI, offline eval)."""

    name: str

    async def rerank(self, request: RerankRequest) -> RerankResponse: ...
