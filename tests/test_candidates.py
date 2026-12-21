import numpy as np
from scipy import sparse

from rsr.candidates.als import ALSModel
from rsr.candidates.ann import ExactIndex, FaissHNSWIndex, ann_recall, search_excluding


def test_als_ranks_observed_items_above_unobserved():
    rng = np.random.default_rng(0)
    # two user groups, each consuming its own half of the catalog
    rows, cols = [], []
    for u in range(40):
        half = range(0, 20) if u < 20 else range(20, 40)
        for i in rng.choice(list(half), size=8, replace=False):
            rows.append(u)
            cols.append(int(i))
    conf = sparse.csr_matrix((np.full(len(rows), 5.0), (rows, cols)), shape=(40, 40))
    m = ALSModel.fit(conf, factors=4, iterations=6, reg=0.1, seed=0)
    s = m.score(0, np.arange(40))
    assert s[:20].mean() > s[20:].mean() + 0.1


def test_faiss_matches_exact_search():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(500, 16)).astype(np.float32)
    exact = ExactIndex(v)
    ann = FaissHNSWIndex(v, m=16, ef_search=64)
    assert ann_recall(ann, exact, rng.normal(size=(20, 16)), k=10) >= 0.9


def test_search_excluding_never_returns_excluded():
    v = np.eye(10, dtype=np.float32)
    ids, _ = search_excluding(ExactIndex(v), np.ones(10, dtype=np.float32), 5, np.array([0, 1, 2]))
    assert len(ids) == 5 and not set(ids.tolist()) & {0, 1, 2}


def test_sources_exclude_seen_items(models, warm_user):
    u = models.user_idx(warm_user)
    seen = set(models.store.seen(u).tolist())
    for name, src in models.sources.items():
        ids, scores = src.retrieve(u, 30, models.store.seen(u))
        assert len(ids) > 0, name
        assert not set(ids.tolist()) & seen, name
        assert np.all(np.diff(scores) <= 1e-5), f"{name} not sorted"


def test_cold_user_sources(models):
    hint = models.catalog.genre_vector({"Horror": 1.0})
    empty = np.empty(0, dtype=np.int64)
    als_ids, _ = models.als_source.retrieve(None, 10, empty)
    assert len(als_ids) == 0  # MF cannot serve a user it has never seen
    tt_ids, _ = models.tt_source.retrieve(None, 10, empty, hint)
    assert len(tt_ids) == 10  # the two-tower user tower can use a genre profile instead
    pop_ids, _ = models.popularity.retrieve(None, 10, empty, hint)
    horror = models.catalog.genre_names.index("Horror")
    assert models.catalog.genres[pop_ids, horror].mean() > 0.5


def test_two_tower_embeds_cold_items(models):
    cold = np.where(models.store.item_count == 0)[0]
    assert len(cold) > 0
    emb = models.two_tower.item_emb[cold]
    assert np.all(np.isfinite(emb))
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, rtol=1e-4)
