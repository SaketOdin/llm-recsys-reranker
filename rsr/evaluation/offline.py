"""Offline evaluation of pipeline variants on the time-based test window."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import numpy as np

from rsr.candidates.ann import ExactIndex, ann_recall
from rsr.data.split import EvalTargets
from rsr.evaluation.interleaving import interleave_compare
from rsr.evaluation.metrics import (
    ap_at_k,
    catalog_coverage,
    intra_list_diversity,
    ndcg_at_k,
    novelty,
    recall_at_k,
)
from rsr.intent import genre_weights
from rsr.pipeline import RecommendationPipeline

KS = (10, 20)
INTERLEAVE_PAIRS = [("popularity", "ltr"), ("als", "ltr"), ("two_tower", "ltr"), ("ltr", "ltr+llm")]
HARNESS_INTENTS = ["something light for a Friday night", "a scary movie", "mind-bending sci-fi",
                   "a family movie with the kids"]


def _segment(lists: dict[int, list[int]], rel: dict[int, set[int]], users: list[int]) -> dict[str, float]:
    out: dict[str, float] = {"users": len(users)}
    if not users:
        return out
    for k in KS:
        out[f"recall@{k}"] = float(np.mean([recall_at_k(lists[u], rel[u], k) for u in users]))
        out[f"ndcg@{k}"] = float(np.mean([ndcg_at_k(lists[u], rel[u], k) for u in users]))
        out[f"map@{k}"] = float(np.mean([ap_at_k(lists[u], rel[u], k) for u in users]))
    return {m: round(v, 4) for m, v in out.items()}


def collect_lists(pipe: RecommendationPipeline, users: list[int], variant: str, k: int) -> tuple[dict[int, list[int]],
                                                                                              float]:
    t0 = time.perf_counter()
    lists: dict[int, list[int]] = {}
    if variant == "ltr+llm":
        async def run() -> None:
            for u in users:
                rec = await pipe.recommend(u, k, intent=None, use_llm=True, variant="ltr")
                lists[u] = [r.item_idx for r in rec.items]
        asyncio.run(run())
    else:
        for u in users:
            lists[u], _, _ = pipe.ranked(pipe.models.user_idx(u), k, variant)
    return lists, (time.perf_counter() - t0) * 1000 / max(len(users), 1)


def evaluate(pipe: RecommendationPipeline, targets: EvalTargets, variants: list[str],
             seed: int = 0) -> dict[str, Any]:
    models = pipe.models
    vocab = models.catalog.vocab
    rel = {u: {vocab.idx(i) for i in items if i in vocab} for u, items in targets.relevant.items()}
    rel = {u: r for u, r in rel.items() if r}
    users = sorted(rel)
    warm = [u for u in users if u not in targets.cold_users]
    cold = [u for u in users if u in targets.cold_users]
    cold_items = {vocab.idx(i) for i in targets.cold_items if i in vocab}
    kmax = max(KS)

    report: dict[str, Any] = {"users": len(users), "warm_users": len(warm), "cold_users": len(cold),
                              "cold_items_in_test": len(cold_items), "variants": {}}
    all_lists: dict[str, dict[int, list[int]]] = {}
    for v in variants:
        if v == "ltr+llm" and pipe.reranker is None:
            continue
        lists, ms = collect_lists(pipe, users, v, kmax)
        all_lists[v] = lists
        rel_cold = {u: rel[u] & cold_items for u in users if rel[u] & cold_items}
        cold_hits = sum(len(set(lists[u][:kmax]) & r) for u, r in rel_cold.items())
        cold_total = sum(len(r) for r in rel_cold.values())
        report["variants"][v] = {
            "overall": _segment(lists, rel, users),
            "warm": _segment(lists, rel, warm),
            "cold_users": _segment(lists, rel, cold),
            "coverage@10": round(catalog_coverage(lists.values(), len(models.catalog), 10), 4),
            "ild@10": round(float(np.mean([intra_list_diversity(lists[u][:10], models.catalog.genres)
                                           for u in users])), 4),
            "novelty@10": round(float(np.mean([novelty(lists[u][:10], models.store.item_novelty)
                                               for u in users])), 4),
            "cold_item_recall@20": round(cold_hits / cold_total, 4) if cold_total else None,
            "ms_per_user": round(ms, 3),
        }
    report["interleaving@10"] = {
        f"{a}_vs_{b}": interleave_compare(all_lists[a], all_lists[b], rel, 10, seed)
        for a, b in INTERLEAVE_PAIRS if a in all_lists and b in all_lists
    }
    report["ann_recall@50"] = ann_quality(pipe, sample=min(200, models.store.n_users), k=50, seed=seed)
    if pipe.reranker is not None:
        report["intent_harness@10"] = intent_harness(pipe, warm[:50] or users[:50])
    return report


def ann_quality(pipe: RecommendationPipeline, sample: int, k: int, seed: int) -> dict[str, Any]:
    m = pipe.models
    rng = np.random.default_rng(seed)
    idx = rng.choice(m.store.n_users, size=sample, replace=False) if sample else np.empty(0, dtype=np.int64)
    return {
        "als": round(ann_recall(m.als_source.index, ExactIndex(m.als.item_factors), m.als.user_factors[idx], k), 4),
        "two_tower": round(ann_recall(m.tt_source.index, ExactIndex(m.two_tower.item_emb),
                                      m.two_tower.user_emb[idx], k), 4),
        "backend": m.tt_source.index.name,
    }


def _intent_precision(items: list[int], weights: dict[str, float], pipe: RecommendationPipeline) -> float:
    cat = pipe.models.catalog
    good = 0
    for i in items:
        gs = cat.genre_lists[i]
        if any(weights.get(g, 0) > 0 for g in gs) and not any(weights.get(g, 0) < 0 for g in gs):
            good += 1
    return good / max(len(items), 1)


def intent_harness(pipe: RecommendationPipeline, users: list[int]) -> dict[str, Any]:
    """Share of top-10 items that match a stated intent, ranker vs ranker+LLM stage.

    With the heuristic fake LLM this checks the plumbing (intent reaches the reranker, the
    reranker's order is served); it is not evidence about Claude's behaviour.
    """
    out: dict[str, Any] = {}

    async def run(intent: str) -> tuple[float, float]:
        w = genre_weights(intent)
        base, llm = [], []
        for u in users:
            a = await pipe.recommend(u, 10, intent=intent, use_llm=False)
            b = await pipe.recommend(u, 10, intent=intent, use_llm=True)
            base.append(_intent_precision([r.item_idx for r in a.items], w, pipe))
            llm.append(_intent_precision([r.item_idx for r in b.items], w, pipe))
        return float(np.mean(base)), float(np.mean(llm))

    for intent in HARNESS_INTENTS:
        b, ll = asyncio.run(run(intent))
        out[intent] = {"ranker": round(b, 4), "ranker+llm": round(ll, 4)}
    out["llm_model"] = getattr(pipe.reranker.model, "name", "?") if pipe.reranker else None
    return out
