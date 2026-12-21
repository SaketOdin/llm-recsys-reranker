from __future__ import annotations

import pytest

from rsr.config import Settings
from rsr.container import build_container
from rsr.data import synthetic
from rsr.training import train


def small_settings(tmp_path, **kw) -> Settings:
    base = dict(env="test", work_dir=tmp_path, dataset="synthetic", seed=7, synth_users=150, synth_items=200,
                synth_interactions_per_user=30, als_factors=16, als_iterations=4, tt_dim=16, tt_epochs=3,
                ltr_rounds=30, candidates_per_source=50, llm_provider="fake")
    base.update(kw)
    return Settings(_env_file=None, **base)


@pytest.fixture(scope="session")
def work_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("rsr")


@pytest.fixture(scope="session")
def settings(work_dir) -> Settings:
    return small_settings(work_dir)


@pytest.fixture(scope="session")
def dataset(settings):
    return synthetic.generate(settings.synth_users, settings.synth_items, settings.synth_interactions_per_user,
                              settings.seed)


@pytest.fixture(scope="session")
def trained(dataset, settings):
    result = train(dataset, settings)
    result.models.save(settings.artifacts_dir)
    return result


@pytest.fixture(scope="session")
def models(trained):
    return trained.models


@pytest.fixture(scope="session")
def container(models, settings):
    return build_container(settings, models=models)


@pytest.fixture(scope="session")
def warm_user(models) -> int:
    return int(models.store.users.ids[0])
