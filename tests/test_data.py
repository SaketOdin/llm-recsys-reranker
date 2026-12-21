from rsr.data import synthetic
from rsr.data.split import eval_targets, time_split


def test_synthetic_is_deterministic():
    a = synthetic.generate(50, 80, 10, seed=3)
    b = synthetic.generate(50, 80, 10, seed=3)
    assert a.interactions.equals(b.interactions)
    assert a.items.equals(b.items)


def test_synthetic_has_no_duplicate_pairs_and_valid_ratings(dataset):
    x = dataset.interactions
    assert not x.duplicated(["user_id", "item_id"]).any()
    assert x["rating"].between(0.5, 5.0).all()
    assert set(x["item_id"]) <= set(dataset.items["item_id"])


def test_time_split_never_leaks_future(dataset):
    s = time_split(dataset.interactions, 0.2)
    assert s.train["timestamp"].max() < s.cutoff <= s.test["timestamp"].min()
    assert len(s.train) + len(s.test) == len(dataset.interactions)


def test_eval_targets_have_cold_start_and_exclude_seen(dataset, settings):
    s = time_split(dataset.interactions, settings.test_fraction)
    t = eval_targets(s, settings.positive_rating)
    assert t.cold_users and t.cold_items  # the generator creates both on purpose
    seen = s.train.groupby("user_id")["item_id"].agg(set).to_dict()
    for u, rel in t.relevant.items():
        assert not rel & seen.get(u, set())
