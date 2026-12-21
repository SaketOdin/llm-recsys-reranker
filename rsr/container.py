"""Composition root: the only place that knows which adapter implements which port."""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from rsr.config import Settings
from rsr.llm.claude import ClaudeRerankModel
from rsr.llm.fake import HeuristicFakeLLM
from rsr.llm.reranker import LLMReranker, Pricing, SpendMeter
from rsr.models import Models
from rsr.pipeline import RecommendationPipeline
from rsr.ports import RerankModel

log = structlog.get_logger(__name__)


@dataclass
class Container:
    settings: Settings
    models: Models
    reranker: LLMReranker | None
    pipeline: RecommendationPipeline


def build_reranker(settings: Settings, model: RerankModel | None = None) -> LLMReranker | None:
    if model is None:
        if settings.llm_provider == "none":
            return None
        model = (
            ClaudeRerankModel(settings.claude_model, settings.claude_effort, settings.claude_max_tokens,
                              fallbacks=settings.claude_fallbacks)
            if settings.llm_provider == "claude"
            else HeuristicFakeLLM()
        )
    pricing = Pricing(settings.price_input_per_mtok, settings.price_output_per_mtok,
                      settings.price_cache_write_per_mtok, settings.price_cache_read_per_mtok)
    return LLMReranker(model, pricing, SpendMeter(settings.llm_budget_usd), settings.llm_timeout_s,
                       settings.llm_max_cost_per_request_usd, settings.llm_min_valid_fraction)


def load_or_train_models(settings: Settings) -> Models:
    folder = settings.artifacts_dir
    if (folder / "meta.json").exists():
        return Models.load(folder, settings)
    if not settings.auto_train:
        raise FileNotFoundError(f"no artifacts in {folder}; run `rsr train` or set RSR_AUTO_TRAIN=true")
    from rsr.data import load_dataset
    from rsr.training import train

    log.info("container.auto_train", dataset=settings.dataset)
    result = train(load_dataset(settings), settings)
    result.models.save(folder)
    return result.models


def build_container(settings: Settings, *, models: Models | None = None,
                    llm: RerankModel | None = None) -> Container:
    models = models or load_or_train_models(settings)
    reranker = build_reranker(settings, llm)
    return Container(settings=settings, models=models, reranker=reranker,
                     pipeline=RecommendationPipeline(models, reranker, settings))
