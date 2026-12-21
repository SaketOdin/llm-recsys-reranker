"""Settings. Every field can be overridden with an ``RSR_``-prefixed environment variable."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RSR_", env_file=".env", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    work_dir: Path = Path(".rsr")
    dataset: Literal["synthetic", "movielens"] = "synthetic"
    seed: int = 42

    # synthetic data size (unit tests / CI use small values)
    synth_users: int = 300
    synth_items: int = 500
    synth_interactions_per_user: int = 40

    # evaluation split
    test_fraction: float = Field(0.2, gt=0, lt=1)  # last 20% of the timeline is the test window
    label_fraction: float = Field(0.2, gt=0, lt=1)  # last 20% of train is the ranker-label window
    positive_rating: float = 4.0  # rating >= this counts as a positive (relevant) interaction

    # candidate generation
    candidates_per_source: int = 100
    als_factors: int = 48
    als_iterations: int = 10
    als_reg: float = 0.1
    als_alpha: float = 10.0
    tt_dim: int = 32
    tt_epochs: int = 8
    tt_batch_size: int = 512
    tt_lr: float = 0.01
    tt_id_dropout: float = 0.2  # replace item ids with the OOV id during training so the content path learns
    ann_backend: Literal["faiss", "exact"] = "faiss"
    hnsw_m: int = 32
    hnsw_ef_search: int = 128

    # ranking
    ltr_rounds: int = 150
    ltr_learning_rate: float = 0.05
    ltr_num_leaves: int = 31

    # LLM reranking
    llm_provider: Literal["fake", "claude", "none"] = "fake"
    rerank_top_k: int = 20  # how many ranked candidates the LLM sees
    llm_timeout_s: float = 10.0  # latency budget for the whole LLM stage
    llm_max_cost_per_request_usd: float = 0.05
    llm_budget_usd: float = 5.0  # process-wide spend ceiling; LLM stage is skipped once reached
    llm_min_valid_fraction: float = 0.5  # fewer valid items than this -> fall back to ranker order
    claude_model: str = "claude-opus-5-5"
    claude_effort: Effort = "low"
    claude_max_tokens: int = 8000
    claude_fallbacks: bool = True  # server-side refusal fallback (beta)
    # list prices for claude-opus-5-5 at the time of writing - verify before relying on them.
    price_input_per_mtok: float = 4.00
    price_output_per_mtok: float = 20.00
    price_cache_write_per_mtok: float = 5.00
    price_cache_read_per_mtok: float = 0.20

    # serving
    default_k: int = 10
    max_k: int = 50
    auto_train: bool = False  # train on synthetic data at startup when no artifacts exist (demo/CI)

    @property
    def data_dir(self) -> Path:
        return self.work_dir / "data"

    @property
    def artifacts_dir(self) -> Path:
        return self.work_dir / "artifacts" / self.dataset

    @property
    def reports_dir(self) -> Path:
        return self.work_dir / "reports"
