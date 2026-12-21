"""Offline A/B simulation with team-draft interleaving (Radlinski et al., 2008).

For each test user the two variants' rankings are merged by team draft; a simulated *click* is
any interleaved item that the user actually interacted with positively in the held-out window.
The variant whose team collected more clicks wins that user. This is a replay of logged
behaviour, not live traffic: users never saw these lists, so it inherits the biases of the log
(position/exposure bias of whatever system served MovieLens users at the time).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def team_draft(a: Sequence[int], b: Sequence[int], k: int, rng: np.random.Generator) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    used: set[int] = set()
    ia = ib = 0
    count_a = count_b = 0
    while len(out) < k and (ia < len(a) or ib < len(b)):
        pick_a = count_a < count_b or (count_a == count_b and rng.random() < 0.5)
        if pick_a and ia >= len(a):
            pick_a = False
        if not pick_a and ib >= len(b):
            pick_a = True
        src, idx = (a, ia) if pick_a else (b, ib)
        while idx < len(src) and src[idx] in used:
            idx += 1
        if pick_a:
            ia = idx + 1
        else:
            ib = idx + 1
        if idx < len(src):
            used.add(src[idx])
            out.append((src[idx], "A" if pick_a else "B"))
            if pick_a:
                count_a += 1
            else:
                count_b += 1
    return out


def interleave_compare(lists_a: dict[int, list[int]], lists_b: dict[int, list[int]], relevant: dict[int, set[int]],
                       k: int, seed: int, n_boot: int = 1000) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    outcomes: list[int] = []  # +1 B wins, -1 A wins, 0 tie
    for u in sorted(relevant):
        if u not in lists_a or u not in lists_b:
            continue
        merged = team_draft(lists_a[u], lists_b[u], k, rng)
        ca = sum(1 for i, t in merged if t == "A" and i in relevant[u])
        cb = sum(1 for i, t in merged if t == "B" and i in relevant[u])
        outcomes.append((cb > ca) - (cb < ca))
    arr = np.asarray(outcomes, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"users": 0}
    delta = float(arr.mean())  # P(B wins) - P(A wins)
    boots = rng.choice(arr, size=(n_boot, n), replace=True).mean(axis=1)
    return {
        "users": n, "wins_a": int((arr < 0).sum()), "wins_b": int((arr > 0).sum()), "ties": int((arr == 0).sum()),
        "delta_b_minus_a": round(delta, 4),
        "ci95_low": round(float(np.quantile(boots, 0.025)), 4),
        "ci95_high": round(float(np.quantile(boots, 0.975)), 4),
    }
