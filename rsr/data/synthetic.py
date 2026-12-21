"""Seeded synthetic MovieLens-shaped dataset for unit tests and fast CI.

The generator has enough structure for the models to learn something real:

* every user has a latent genre preference (Dirichlet) and an activity level;
* item popularity is Zipf-like, and an item's genres drive who interacts with it;
* ratings rise with user-genre affinity, plus noise;
* items have release times and users have join times, so the time-based test window contains
  genuinely **cold items** (released after the cutoff) and **cold users** (joined after it).

It is synthetic: numbers measured on it say nothing about real-world recommendation quality.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rsr.domain import Dataset

GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama",
    "Fantasy", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
_ADJ = ["Silent", "Crimson", "Last", "Hidden", "Golden", "Broken", "Midnight", "Lucky", "Wild", "Distant",
        "Electric", "Paper", "Frozen", "Little", "Burning", "Gentle", "Lost", "Secret", "Velvet", "Iron"]
_NOUN = ["Harbor", "Garden", "Signal", "Kingdom", "Detective", "Summer", "Engine", "Orchard", "Voyage",
         "Letter", "Circus", "Frontier", "Mirror", "Comet", "Lantern", "Echo", "Island", "Parade", "River", "Code"]

START_TS = 1_500_000_000  # 2017-07-14
SPAN_S = 2 * 365 * 24 * 3600


def generate(n_users: int = 300, n_items: int = 500, interactions_per_user: int = 40, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    n_genres = len(GENRES)

    # --- items -----------------------------------------------------------------------------
    item_genres = np.zeros((n_items, n_genres), dtype=np.float64)
    genre_lists: list[str] = []
    for i in range(n_items):
        k = int(rng.integers(1, 4))
        gs = rng.choice(n_genres, size=k, replace=False)
        item_genres[i, gs] = 1.0
        genre_lists.append("|".join(GENRES[g] for g in sorted(gs)))
    years = rng.integers(1970, 2020, size=n_items)
    titles = [f"The {_ADJ[rng.integers(len(_ADJ))]} {_NOUN[rng.integers(len(_NOUN))]} {i} ({years[i]})"
              for i in range(n_items)]
    popularity = 1.0 / np.power(rng.permutation(n_items) + 1.0, 0.8)
    # ~85% of items exist from the start; the rest are released through the timeline (cold items).
    release = np.where(rng.random(n_items) < 0.85, START_TS, START_TS + rng.random(n_items) * SPAN_S)
    item_ids = np.arange(1, n_items + 1) * 10  # non-contiguous raw ids on purpose

    # --- users -----------------------------------------------------------------------------
    pref = rng.dirichlet(np.full(n_genres, 0.3), size=n_users)
    activity = rng.lognormal(0.0, 0.5, size=n_users)
    # ~85% of users exist from the start; the rest join later (cold users in the test window).
    join = np.where(rng.random(n_users) < 0.85, START_TS, START_TS + rng.random(n_users) * SPAN_S * 0.9)

    rows: list[tuple[int, int, float, int]] = []
    genre_norm = item_genres / item_genres.sum(axis=1, keepdims=True)
    for u in range(n_users):
        n = max(5, int(interactions_per_user * activity[u]))
        affinity = genre_norm @ pref[u]  # (n_items,) in [0, 1]
        ts = np.sort(join[u] + rng.random(n) * (START_TS + SPAN_S - join[u]))
        seen: set[int] = set()
        logits = np.log(popularity) + 6.0 * affinity
        for t in ts:
            avail = (release <= t)
            if seen:
                avail[list(seen)] = False
            if not avail.any():
                continue
            w = np.exp(logits - logits.max()) * avail
            i = int(rng.choice(n_items, p=w / w.sum()))
            seen.add(i)
            raw = 2.6 + 4.0 * affinity[i] + rng.normal(0, 0.6)
            rating = float(np.clip(np.round(raw * 2) / 2, 0.5, 5.0))
            rows.append((u + 1, int(item_ids[i]), rating, int(t)))

    items = pd.DataFrame({"item_id": item_ids, "title": titles, "genres": genre_lists, "year": years.astype(int)})
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
    return Dataset(name="synthetic", items=items, interactions=inter.sort_values("timestamp", kind="stable")
                   .reset_index(drop=True))
