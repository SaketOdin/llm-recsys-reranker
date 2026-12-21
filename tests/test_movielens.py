import pytest

from rsr.config import Settings
from rsr.data import movielens

DATA = Settings(_env_file=None).data_dir


@pytest.mark.movielens
@pytest.mark.skipif(not movielens.is_available(DATA), reason="run `rsr download` first")
def test_movielens_loader_shapes():
    ds = movielens.load(DATA)
    assert len(ds.interactions) > 100_000 - 1000
    assert ds.interactions["timestamp"].is_monotonic_increasing
    assert (ds.items["year"] > 1900).mean() > 0.95
    assert "(no genres listed)" not in set(ds.items["genres"])
