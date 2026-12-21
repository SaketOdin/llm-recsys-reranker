"""HTTP request / response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    user_id: int | None = Field(None, description="Known user id; omit or unknown id = cold start")
    intent: str | None = Field(None, max_length=300, description="Free-text intent, e.g. 'something light'")
    k: int | None = Field(None, ge=1, description="Number of items (default RSR_DEFAULT_K, max RSR_MAX_K)")
    use_llm: bool = True


class Item(BaseModel):
    item_id: int
    title: str
    genres: list[str]
    score: float
    reason: str | None = None


class LLMInfo(BaseModel):
    status: str
    reason: str
    latency_ms: float
    cost_usd: float
    input_tokens: int
    output_tokens: int
    valid_items: int
    dropped_items: int


class RecommendResponse(BaseModel):
    user_id: int | None
    cold_start: bool
    candidates: int
    items: list[Item]
    stage_ms: dict[str, float]
    llm: LLMInfo
