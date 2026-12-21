"""Structured logging and Prometheus metrics."""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from prometheus_client import Counter, Histogram

REQUESTS = Counter("rsr_recommend_requests_total", "Recommendation requests", ["cold_start", "llm_status"])
STAGE_LATENCY = Histogram(
    "rsr_stage_seconds", "Per-stage latency of /recommend", ["stage"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20),
)
LLM_CALLS = Counter("rsr_llm_rerank_total", "LLM rerank attempts by outcome", ["status", "reason"])
LLM_COST = Counter("rsr_llm_cost_usd_total", "Estimated LLM spend in USD")
LLM_TOKENS = Counter("rsr_llm_tokens_total", "LLM tokens", ["kind"])
LLM_DROPPED = Counter("rsr_llm_dropped_items_total", "LLM output items rejected by validation")
HTTP_REQUESTS = Counter("rsr_http_requests_total", "HTTP requests", ["route", "method", "status"])


def configure_logging(env: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    renderer: Any = (
        structlog.processors.JSONRenderer() if env == "prod" else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),  # stdout stays clean for JSON reports
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO if env != "test" else logging.WARNING),
    )
