"""A small keyword lexicon from free-text intent to genre weights.

Used in two places where an LLM is not (or should not be) involved:

* cold-start retrieval: a brand-new user who says "something scary" gets a genre hint for the
  popularity and two-tower sources;
* the deterministic fake LLM used in tests, CI and offline evaluation.

The real Claude reranker reads the intent text directly; this lexicon is deliberately crude.
"""

from __future__ import annotations

import re

LEXICON: dict[str, dict[str, float]] = {
    "light": {"Comedy": 1.0, "Animation": 0.7, "Romance": 0.5, "Musical": 0.5, "Children": 0.4,
              "Horror": -1.0, "War": -0.8, "Thriller": -0.5, "Crime": -0.4},
    "fun": {"Comedy": 1.0, "Adventure": 0.6, "Animation": 0.6},
    "funny": {"Comedy": 1.0},
    "comedy": {"Comedy": 1.0},
    "feel-good": {"Comedy": 1.0, "Romance": 0.6, "Musical": 0.6, "Horror": -1.0, "War": -0.8},
    "relax": {"Comedy": 0.8, "Animation": 0.5, "Romance": 0.4, "Horror": -0.8},
    "friday": {"Comedy": 0.4, "Action": 0.3, "Adventure": 0.3},
    "scary": {"Horror": 1.0, "Thriller": 0.7, "Mystery": 0.3},
    "horror": {"Horror": 1.0, "Thriller": 0.5},
    "spooky": {"Horror": 1.0, "Mystery": 0.5},
    "action": {"Action": 1.0, "Adventure": 0.6, "Thriller": 0.4},
    "adrenaline": {"Action": 1.0, "Thriller": 0.7},
    "kids": {"Children": 1.0, "Animation": 0.8, "Horror": -1.0},
    "family": {"Children": 0.8, "Animation": 0.8, "Comedy": 0.4, "Horror": -1.0},
    "romantic": {"Romance": 1.0, "Comedy": 0.4},
    "date": {"Romance": 0.8, "Comedy": 0.6},
    "thoughtful": {"Drama": 1.0, "Documentary": 0.6},
    "serious": {"Drama": 1.0, "War": 0.4},
    "documentary": {"Documentary": 1.0},
    "space": {"Sci-Fi": 1.0, "Adventure": 0.4},
    "sci-fi": {"Sci-Fi": 1.0},
    "mind-bending": {"Sci-Fi": 0.8, "Mystery": 0.8, "Thriller": 0.4},
    "mystery": {"Mystery": 1.0, "Crime": 0.5},
    "dark": {"Crime": 0.8, "Thriller": 0.8, "Comedy": -0.4, "Children": -0.8},
    "gritty": {"Crime": 0.8, "War": 0.5, "Children": -0.8},
    "western": {"Western": 1.0},
    "war": {"War": 1.0},
    "fantasy": {"Fantasy": 1.0, "Adventure": 0.5},
    "musical": {"Musical": 1.0},
}
_TOKEN = re.compile(r"[a-z][a-z\-]*")


def genre_weights(intent: str | None) -> dict[str, float]:
    """Sum the lexicon weights of every known keyword (and its plural) in the intent text."""
    if not intent:
        return {}
    out: dict[str, float] = {}
    for tok in _TOKEN.findall(intent.lower()):
        entry = LEXICON.get(tok) or LEXICON.get(tok.rstrip("s"))
        if entry:
            for g, w in entry.items():
                out[g] = out.get(g, 0.0) + w
    return out
