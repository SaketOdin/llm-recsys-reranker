"""Deterministic stand-ins for the LLM port. Used by tests, CI and offline evaluation.

``HeuristicFakeLLM`` imitates the *job* of the real reranker - intent match via a keyword
lexicon, diversity via MMR over genres, a one-line reason per item - so the surrounding
machinery (validation, budgets, fallbacks, metrics) runs end to end without network access.
It is not a model of Claude's quality; offline numbers for the ``ltr+llm`` variant measure this
heuristic, and the README says so.

``ScriptedFakeLLM`` produces specific failure modes for the reranker's contract tests.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from rsr.intent import genre_weights
from rsr.llm.errors import LLMRefusal, LLMTruncated
from rsr.llm.prompts import SYSTEM, render_prompt
from rsr.ports import RerankRequest, RerankResponse, TokenUsage


def _approx_usage(req: RerankRequest, out_items: int) -> TokenUsage:
    return TokenUsage(input_tokens=(len(SYSTEM) + len(render_prompt(req))) // 4, output_tokens=25 * out_items)


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class HeuristicFakeLLM:
    name = "fake-heuristic"

    def __init__(self, intent_weight: float = 0.6, diversity_lambda: float = 0.75) -> None:
        self.intent_weight = intent_weight
        self.diversity_lambda = diversity_lambda

    async def rerank(self, request: RerankRequest) -> RerankResponse:
        weights = genre_weights(request.intent)
        n = len(request.candidates)
        base: dict[str, float] = {}
        match: dict[str, float] = {}
        for c in request.candidates:
            m = sum(weights.get(g, 0.0) for g in c.genres) / max(len(c.genres), 1)
            match[c.handle] = m
            base[c.handle] = (1.0 - (c.model_rank - 1) / max(n, 1)) + self.intent_weight * m
        pool = [c for c in request.candidates if not (weights and match[c.handle] < -0.3)]  # drop contradictions
        chosen: list[Any] = []
        while pool and len(chosen) < request.k:
            def mmr(c: Any) -> float:
                sim = max((_jaccard(set(c.genres), set(x.genres)) for x in chosen), default=0.0)
                return float(self.diversity_lambda * base[c.handle] - (1 - self.diversity_lambda) * sim)

            best = max(pool, key=mmr)
            chosen.append(best)
            pool.remove(best)
        items = []
        for c in chosen:
            fit = [g for g in c.genres if weights.get(g, 0) > 0]
            if fit and request.intent:
                why = f"{'/'.join(fit)} fits '{request.intent[:40]}'; model rank {c.model_rank}."
            else:
                why = f"Model rank {c.model_rank}; adds {', '.join(c.genres[:2]) or 'variety'} to the mix."
            items.append({"id": c.handle, "reason": why})
        await asyncio.sleep(0)
        return RerankResponse(data={"items": items}, usage=_approx_usage(request, len(items)))


Behaviour = Literal["ok", "reverse", "invalid_ids", "duplicates", "garbage", "too_few", "refusal", "truncated",
                    "slow", "long_reasons"]


class ScriptedFakeLLM:
    """Returns a scripted response shape so each validation / fallback branch can be tested."""

    name = "fake-scripted"

    def __init__(self, behaviour: Behaviour = "ok", delay_s: float = 0.0, usage: TokenUsage | None = None) -> None:
        self.behaviour = behaviour
        self.delay_s = delay_s
        self.usage = usage or TokenUsage(input_tokens=1000, output_tokens=300)
        self.calls = 0
        self.last_request: RerankRequest | None = None

    async def rerank(self, request: RerankRequest) -> RerankResponse:
        self.calls += 1
        self.last_request = request
        if self.delay_s or self.behaviour == "slow":
            await asyncio.sleep(self.delay_s or 5.0)
        handles = [c.handle for c in request.candidates][: request.k]
        b = self.behaviour
        if b == "refusal":
            raise LLMRefusal("scripted refusal", self.usage)
        if b == "truncated":
            raise LLMTruncated("scripted truncation", self.usage)
        data: dict[str, Any]
        if b == "reverse":
            data = {"items": [{"id": h, "reason": "reversed"} for h in reversed(handles)]}
        elif b == "invalid_ids":
            data = {"items": [{"id": f"x{i}", "reason": "made up"} for i in range(len(handles))]
                    + [{"id": handles[0], "reason": "real"}]}
        elif b == "duplicates":
            data = {"items": [{"id": handles[0], "reason": "again"}] * 3 + [{"id": h, "reason": "ok"}
                                                                            for h in handles[1:]]}
        elif b == "garbage":
            data = {"unexpected": True}
        elif b == "too_few":
            data = {"items": [{"id": handles[0], "reason": "only one"}]}
        elif b == "long_reasons":
            data = {"items": [{"id": h, "reason": "line one\nline two " + "x" * 500} for h in handles]}
        else:
            data = {"items": [{"id": h, "reason": f"pick {h}"} for h in handles]}
        return RerankResponse(data=data, usage=self.usage)
