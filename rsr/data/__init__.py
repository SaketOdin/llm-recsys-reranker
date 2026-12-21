"""Dataset loading: synthetic (seeded, offline) or MovieLens ml-latest-small (downloaded)."""

from __future__ import annotations

from rsr.config import Settings
from rsr.data import movielens, synthetic
from rsr.domain import Dataset


def load_dataset(settings: Settings) -> Dataset:
    if settings.dataset == "movielens":
        return movielens.load(settings.data_dir)
    return synthetic.generate(settings.synth_users, settings.synth_items,
                              settings.synth_interactions_per_user, settings.seed)
