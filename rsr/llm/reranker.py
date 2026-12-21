"""The LLM reranking stage: budgets, validation, merge and fallback around the ``RerankModel`` port.

Contract (each point has a test):

* **Constrained.** The model sees candidates under handles and may only answer with them.
  Unknown handles and duplicates are dropped; reasons are forced to one short line.
* **Validated.** If fewer than ``min_valid_fraction`` of the requested items survive, the whole
  LLM answer is discarded and the ranker order is served (``fallback``).
* **Partial answers merge.** Valid LLM picks come first, then the remaining ranker order, so the
  user always gets ``k`` items (``partial`` if anything was dropped or the model returned fewer).
* **Latency budget.** The call is cancelled after ``timeout_s``; the ranker order is served.
* **Cost budget.** A per-request estimate is checked *before* calling (skip if it exceeds the
  per-request cap), and a process-wide spend meter stops LLM calls once the budget is used.
  Timed-out calls are charged at the estimate, since the provider may still bill them.
* **Never raises.** Every failure becomes an ``LLMOutcome`` with a reason, and a metric.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from dataclasses import dataclass

import structlog

from rsr.domain import LLMOutcome, LLMStatus
from rsr.llm.errors import LLMError
from rsr.llm.prompts import SYSTEM, render_prompt
from rsr.observability import LLM_CALLS, LLM_COST, LLM_DROPPED, LLM_TOKENS
from rsr.ports import RerankModel, RerankRequest, TokenUsage

log = structlog.get_logger(__name__)

MAX_REASON_CHARS = 160


@dataclass(frozen=True)
class Pricing:
    input_per_mtok: float
    output_per_mtok: float
    cache_write_per_mtok: float
    cache_read_per_mtok: float

    def cost(self, u: TokenUsage) -> float:
        return (u.input_tokens * self.input_per_mtok + u.output_tokens * self.output_per_mtok
                + u.cache_creation_input_tokens * self.cache_write_per_mtok
                + u.cache_read_input_tokens * self.cache_read_per_mtok) / 1e6


class SpendMeter:
    """Process-wide LLM spend. A shared store would replace this when running several replicas."""

    def __init__(self, budget_usd: float) -> None:
        self.budget_usd = budget_usd
        self._spent = 0.0
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        return self._spent

    def can_spend(self, amount: float) -> bool:
        with self._lock:
            return self._spent + amount <= self.budget_usd

    def record(self, amount: float) -> None:
        with self._lock:
            self._spent += amount


def estimate_input_tokens(req: RerankRequest) -> int:
    return math.ceil((len(SYSTEM) + len(render_prompt(req))) / 3.5)  # conservative chars-per-token


def clean_reason(text: object) -> str | None:
    if not isinstance(text, str):
        return None
    one_line = " ".join(text.split())
    if not one_line:
        return None
    return one_line if len(one_line) <= MAX_REASON_CHARS else one_line[: MAX_REASON_CHARS - 1].rstrip() + "…"


def validate(data: object, req: RerankRequest) -> tuple[list[tuple[int, str | None]], int]:
    """Return (valid (item_idx, reason) pairs in LLM order, number of rejected entries)."""
    by_handle = {c.handle: c.item_idx for c in req.candidates}
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return [], 0
    valid: list[tuple[int, str | None]] = []
    used: set[str] = set()
    dropped = 0
    for entry in data["items"]:
        handle = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(handle, str) or handle not in by_handle or handle in used:
            dropped += 1
            continue
        used.add(handle)
        valid.append((by_handle[handle], clean_reason(entry.get("reason"))))
    if len(valid) > req.k:
        dropped += len(valid) - req.k
        valid = valid[: req.k]
    return valid, dropped


class LLMReranker:
    def __init__(self, model: RerankModel, pricing: Pricing, meter: SpendMeter, timeout_s: float,
                 max_cost_per_request_usd: float, min_valid_fraction: float,
                 expected_output_tokens: int = 1500) -> None:
        self.model = model
        self.pricing = pricing
        self.meter = meter
        self.timeout_s = timeout_s
        self.max_cost = max_cost_per_request_usd
        self.min_valid_fraction = min_valid_fraction
        self.expected_output_tokens = expected_output_tokens

    def estimate_cost(self, req: RerankRequest) -> float:
        return self.pricing.cost(TokenUsage(input_tokens=estimate_input_tokens(req),
                                            output_tokens=self.expected_output_tokens))

    def _finish(self, outcome: LLMOutcome, started: float, usage: TokenUsage | None,
                charge: float | None = None) -> LLMOutcome:
        outcome.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if usage is not None:
            outcome.input_tokens = usage.input_tokens + usage.cache_read_input_tokens \
                + usage.cache_creation_input_tokens
            outcome.output_tokens = usage.output_tokens
            outcome.cost_usd = self.pricing.cost(usage)
            LLM_TOKENS.labels("input").inc(usage.input_tokens)
            LLM_TOKENS.labels("output").inc(usage.output_tokens)
            LLM_TOKENS.labels("cache_read").inc(usage.cache_read_input_tokens)
        elif charge is not None:
            outcome.cost_usd = charge
        if outcome.cost_usd:
            self.meter.record(outcome.cost_usd)
            LLM_COST.inc(outcome.cost_usd)
        LLM_CALLS.labels(outcome.status, outcome.reason or "ok").inc()
        if outcome.dropped_items:
            LLM_DROPPED.inc(outcome.dropped_items)
        log.info("llm.rerank", status=outcome.status, reason=outcome.reason, latency_ms=outcome.latency_ms,
                 cost_usd=round(outcome.cost_usd, 6), valid=outcome.valid_items, dropped=outcome.dropped_items)
        return outcome

    async def rerank(self, req: RerankRequest,
                     ranker_order: list[int]) -> tuple[list[tuple[int, str | None]], LLMOutcome]:
        """Return the final (item_idx, reason) list of length <= k, and what happened."""
        started = time.perf_counter()
        fallback: list[tuple[int, str | None]] = [(i, None) for i in ranker_order[: req.k]]
        if not req.candidates:
            return fallback, self._finish(LLMOutcome("skipped", "no_candidates"), started, None)
        estimate = self.estimate_cost(req)
        if estimate > self.max_cost:
            return fallback, self._finish(LLMOutcome("skipped", "request_cost_cap"), started, None)
        if not self.meter.can_spend(estimate):
            return fallback, self._finish(LLMOutcome("skipped", "budget_exhausted"), started, None)
        try:
            resp = await asyncio.wait_for(self.model.rerank(req), timeout=self.timeout_s)
        except TimeoutError:
            return fallback, self._finish(LLMOutcome("fallback", "timeout"), started, None, charge=estimate)
        except LLMError as exc:
            return fallback, self._finish(LLMOutcome("fallback", exc.reason), started, exc.usage)
        except Exception as exc:  # network errors, SDK errors: never fail the request
            log.warning("llm.error", error=type(exc).__name__)
            return fallback, self._finish(LLMOutcome("fallback", "error"), started, None)

        valid, dropped = validate(resp.data, req)
        wanted = min(req.k, len(req.candidates))
        if len(valid) < math.ceil(self.min_valid_fraction * wanted):
            out = LLMOutcome("fallback", "invalid_output", valid_items=len(valid), dropped_items=dropped)
            return fallback, self._finish(out, started, resp.usage)
        chosen = {i for i, _ in valid}
        merged = valid + [(i, None) for i in ranker_order if i not in chosen]
        status: LLMStatus = "used" if dropped == 0 and len(valid) >= wanted else "partial"
        out = LLMOutcome(status, "" if status == "used" else "merged_with_ranker",
                         valid_items=len(valid), dropped_items=dropped)
        return merged[: req.k], self._finish(out, started, resp.usage)
