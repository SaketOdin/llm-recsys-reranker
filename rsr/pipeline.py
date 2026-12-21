"""The online funnel: feature lookup -> candidate retrieval -> learned ranking -> optional LLM rerank.

The same object serves the API, the batch CLI and the offline evaluation, so the variants
compared offline are exactly the code paths that serve traffic.
"""

from __future__ import annotations

import time
from typing import Literal, get_args

import numpy as np

from rsr.config import Settings
from rsr.domain import LLMOutcome, RankedItem, Recommendation
from rsr.intent import genre_weights
from rsr.llm.reranker import LLMReranker
from rsr.models import Models
from rsr.observability import REQUESTS, STAGE_LATENCY
from rsr.ports import CandidateView, RerankRequest

Variant = Literal["popularity", "als", "two_tower", "ltr", "ltr+llm"]
VARIANTS: tuple[str, ...] = get_args(Variant)
_SINGLE_SOURCE = {"popularity", "als", "two_tower"}


class RecommendationPipeline:
    def __init__(self, models: Models, reranker: LLMReranker | None, settings: Settings) -> None:
        self.models = models
        self.reranker = reranker
        self.settings = settings

    def genre_hint(self, intent: str | None) -> np.ndarray | None:
        w = genre_weights(intent)
        return self.models.catalog.genre_vector(w) if w else None

    @staticmethod
    def route(user_idx: int | None, variant: str) -> str:
        """Cold-start policy: users with no history skip the learned ranker.

        The ranker's strongest features (MF / two-tower affinity, genre profile, user stats) are
        all empty for a new user, and few cold users exist in the label window to learn from, so
        intent-aware popularity is served instead (the LLM stage still applies on top).
        """
        if user_idx is None and variant not in _SINGLE_SOURCE:
            return "popularity"
        return variant

    def _backfill(self, user_idx: int | None, items: list[int], scores: list[float], k: int,
                  genre_hint: np.ndarray | None) -> tuple[list[int], list[float]]:
        """Top up with popularity when a source returns fewer than k items (e.g. MF for a cold user)."""
        if len(items) >= k:
            return items[:k], scores[:k]
        exclude = np.concatenate([self.models.exclude_for(user_idx), np.asarray(items, dtype=np.int64)])
        ids, _ = self.models.popularity.retrieve(user_idx, k - len(items), exclude, genre_hint)
        low = (min(scores) if scores else 0.0) - 1.0
        return items + ids.tolist(), scores + [low - j * 1e-6 for j in range(len(ids))]

    def ranked(self, user_idx: int | None, k: int, variant: str,
               genre_hint: np.ndarray | None = None) -> tuple[list[int], list[float], int]:
        """Synchronous, LLM-free ranking for one user. Returns (items, scores, n_candidates)."""
        n = self.settings.candidates_per_source
        variant = self.route(user_idx, variant)
        if variant in _SINGLE_SOURCE:
            exclude = self.models.exclude_for(user_idx)
            ids, sc = self.models.sources[variant].retrieve(user_idx, max(k, 1), exclude, genre_hint)
            items, scores = self._backfill(user_idx, ids.tolist(), sc.astype(float).tolist(), k, genre_hint)
            return items, scores, len(ids)
        cands = self.models.retrieve(user_idx, n, genre_hint)
        ids, sc = self.models.rank(user_idx, cands, genre_hint)
        items, scores = self._backfill(user_idx, ids.tolist(), sc.tolist(), k, genre_hint)
        return items, scores, len(cands.items)

    def _rerank_request(self, user_idx: int | None, items: list[int], k: int, intent: str | None) -> RerankRequest:
        cat, store = self.models.catalog, self.models.store
        views = [CandidateView(handle=f"c{j + 1}", item_idx=i, title=cat.titles[i], genres=cat.genre_lists[i],
                               year=int(cat.years[i]), model_rank=j + 1) for j, i in enumerate(items)]
        liked: list[str] = []
        top_genres: list[str] = []
        if user_idx is not None:
            liked = [cat.titles[i] for i in store.recent_pos.get(user_idx, [])]
            prof = store.user_genre_profile[user_idx]
            top_genres = [cat.genre_names[g] for g in np.argsort(-prof)[:3] if prof[g] > 0]
        return RerankRequest(candidates=views, k=k, intent=intent, liked_titles=liked, top_genres=top_genres)

    async def recommend(self, user_id: int | None, k: int, intent: str | None = None,
                        use_llm: bool = True, variant: str = "ltr") -> Recommendation:
        stage_ms: dict[str, float] = {}
        t = time.perf_counter()

        def lap(stage: str) -> None:
            nonlocal t
            now = time.perf_counter()
            stage_ms[stage] = round((now - t) * 1000, 3)
            STAGE_LATENCY.labels(stage).observe(now - t)
            t = now

        user_idx = self.models.user_idx(user_id)
        hint = self.genre_hint(intent)
        lap("feature_lookup")

        top_n = max(k, self.settings.rerank_top_k)
        variant = self.route(user_idx, variant)
        if variant in _SINGLE_SOURCE:
            items, scores, n_cands = self.ranked(user_idx, top_n, variant, hint)
            lap("retrieval")
        else:
            cands = self.models.retrieve(user_idx, self.settings.candidates_per_source, hint)
            n_cands = len(cands.items)
            lap("retrieval")
            ids, sc = self.models.rank(user_idx, cands, hint)
            items, scores = self._backfill(user_idx, ids.tolist(), sc.tolist(), top_n, hint)
            lap("ranking")

        score_of = dict(zip(items, scores, strict=True))
        llm = LLMOutcome("disabled", "llm_off" if self.reranker is not None else "no_llm_configured")
        final: list[tuple[int, str | None]] = [(i, None) for i in items[:k]]
        if use_llm and self.reranker is not None:
            req = self._rerank_request(user_idx, items[: self.settings.rerank_top_k], k, intent)
            final, llm = await self.reranker.rerank(req, items)
            lap("llm_rerank")
        stage_ms["total"] = round(sum(stage_ms.values()), 3)

        cold = user_idx is None
        REQUESTS.labels(str(cold).lower(), llm.status).inc()
        return Recommendation(
            user_id=user_id,
            items=[RankedItem(item_idx=i, score=float(score_of.get(i, 0.0)), reason=r) for i, r in final],
            stage_ms=stage_ms, llm=llm, cold_start=cold, candidate_count=n_cands,
        )
