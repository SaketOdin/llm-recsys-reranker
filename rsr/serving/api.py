"""FastAPI service: /recommend, /healthz, /readyz, /metrics."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict

import structlog
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from rsr.config import Settings
from rsr.container import Container, build_container
from rsr.observability import HTTP_REQUESTS, configure_logging
from rsr.serving.schemas import Item, LLMInfo, RecommendRequest, RecommendResponse

log = structlog.get_logger(__name__)


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.env)
    state: dict[str, Container] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state["c"] = container or build_container(settings)
        log.info("api.ready", dataset=settings.dataset, llm=settings.llm_provider,
                 users=state["c"].models.store.n_users, items=len(state["c"].models.catalog))
        yield
        state.clear()

    app = FastAPI(title="llm-recsys-reranker", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def count(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        HTTP_REQUESTS.labels(request.url.path, request.method, str(response.status_code)).inc()
        return response

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, object]:
        if "c" not in state:
            raise HTTPException(503, "models not loaded")
        c = state["c"]
        return {"status": "ready", "dataset": c.settings.dataset, "llm_provider": c.settings.llm_provider,
                "llm_spent_usd": round(c.reranker.meter.spent_usd, 6) if c.reranker else 0.0}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/recommend", response_model=RecommendResponse)
    async def recommend(body: RecommendRequest) -> RecommendResponse:
        c = state["c"]
        k = body.k or settings.default_k
        if k > settings.max_k:
            raise HTTPException(422, f"k must be <= {settings.max_k}")
        t0 = time.perf_counter()
        rec = await c.pipeline.recommend(body.user_id, k, body.intent, use_llm=body.use_llm)
        cat = c.models.catalog
        resp = RecommendResponse(
            user_id=rec.user_id, cold_start=rec.cold_start, candidates=rec.candidate_count,
            items=[Item(item_id=cat.vocab.raw(r.item_idx), title=cat.titles[r.item_idx],
                        genres=cat.genre_lists[r.item_idx], score=round(r.score, 5), reason=r.reason)
                   for r in rec.items],
            stage_ms=rec.stage_ms, llm=LLMInfo(**asdict(rec.llm)),
        )
        log.info("recommend", user_id=body.user_id, k=k, cold=rec.cold_start, llm=rec.llm.status,
                 ms=round((time.perf_counter() - t0) * 1000, 2))
        return resp

    return app
