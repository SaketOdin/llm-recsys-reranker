import math

import numpy as np
import pytest

from rsr.evaluation.interleaving import interleave_compare, team_draft
from rsr.evaluation.metrics import (
    ap_at_k,
    catalog_coverage,
    intra_list_diversity,
    ndcg_at_k,
    novelty,
    recall_at_k,
)


def test_ranking_metrics_known_values():
    rec, rel = [1, 2, 3, 4], {1, 3, 9}
    assert recall_at_k(rec, rel, 4) == pytest.approx(2 / 3)
    dcg = 1 + 1 / math.log2(4)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(rec, rel, 4) == pytest.approx(dcg / idcg)
    assert ap_at_k(rec, rel, 4) == pytest.approx((1 + 2 / 3) / 3)
    assert ndcg_at_k([1, 3, 9], rel, 3) == pytest.approx(1.0)
    assert recall_at_k(rec, set(), 4) == 0.0


def test_diversity_novelty_coverage():
    genres = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    assert intra_list_diversity([0, 1], genres) == 0.0
    assert intra_list_diversity([0, 2], genres) == 1.0
    assert novelty([0, 2], np.array([1.0, 2.0, 3.0])) == 2.0
    assert catalog_coverage([[0, 1], [1, 2]], 4, 2) == 0.75


def test_team_draft_is_a_fair_merge():
    rng = np.random.default_rng(0)
    merged = team_draft([1, 2, 3, 4], [3, 5, 6, 7], 6, rng)
    items = [i for i, _ in merged]
    assert len(items) == len(set(items)) == 6
    teams = [t for _, t in merged]
    assert abs(teams.count("A") - teams.count("B")) <= 1


def test_interleaving_detects_better_ranker_and_ties_identical():
    rel = {u: {100 + u} for u in range(200)}
    good = {u: [100 + u, 1, 2, 3] for u in rel}
    bad = {u: [1, 2, 3, 4] for u in rel}
    res = interleave_compare(bad, good, rel, 4, seed=1)
    assert res["wins_b"] == 200 and res["ci95_low"] > 0
    same = interleave_compare(good, good, rel, 4, seed=1)
    assert same["wins_a"] + same["wins_b"] + same["ties"] == 200
    assert abs(same["delta_b_minus_a"]) < 0.2
