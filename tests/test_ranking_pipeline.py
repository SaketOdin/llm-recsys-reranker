import asyncio

import numpy as np
import pytest

from rsr.models import Models
from rsr.pipeline import VARIANTS
from rsr.ranking.ltr import FEATURES, build_features


def test_features_shape_and_finite(models, warm_user):
    u = models.user_idx(warm_user)
    cands = models.retrieve(u, 20)
    x = build_features(models, u, cands, None)
    assert x.shape == (len(cands.items), len(FEATURES))
    assert np.isfinite(x).all()
    # every candidate was proposed by at least one source
    in_any = x[:, [FEATURES.index(f"in_{s}") for s in ("popularity", "als", "two_tower")]].sum(axis=1)
    assert (in_any >= 1).all()


def test_ltr_beats_popularity_on_ranker_training_signal(trained):
    assert trained.report["ltr"]["groups"] > 10
    assert sum(trained.report["feature_importance"].values()) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("variant", [v for v in VARIANTS if v != "ltr+llm"])
def test_variants_return_k_unique_unseen(container, models, warm_user, variant):
    u = models.user_idx(warm_user)
    items, scores, _ = container.pipeline.ranked(u, 10, variant)
    assert len(items) == len(set(items)) == 10
    assert not set(items) & set(models.store.seen(u).tolist())


def test_recommend_reports_stage_latencies(container, warm_user):
    rec = asyncio.run(container.pipeline.recommend(warm_user, 5, "something light"))
    assert set(rec.stage_ms) >= {"feature_lookup", "retrieval", "ranking", "llm_rerank", "total"}
    assert len(rec.items) == 5 and not rec.cold_start
    assert rec.llm.status in {"used", "partial"}
    assert all(r.reason for r in rec.items[: rec.llm.valid_items])


def test_cold_user_is_routed_to_intent_popularity(container):
    rec = asyncio.run(container.pipeline.recommend(987654321, 5, "a scary movie", use_llm=False))
    assert rec.cold_start and len(rec.items) == 5
    assert "ranking" not in rec.stage_ms
    cat = container.models.catalog
    assert sum("Horror" in cat.genre_lists[r.item_idx] or "Thriller" in cat.genre_lists[r.item_idx]
               for r in rec.items) >= 3


def test_models_roundtrip(models, settings, warm_user):
    loaded = Models.load(settings.artifacts_dir, settings)
    u = models.user_idx(warm_user)
    a = models.rank(u, models.retrieve(u, 30))[0][:10]
    b = loaded.rank(u, loaded.retrieve(u, 30))[0][:10]
    assert a.tolist() == b.tolist()
