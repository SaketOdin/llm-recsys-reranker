# ADR 0002: Keep both matrix factorisation (ALS) and a two-tower model

**Status:** accepted

## Context
Both learn user and item vectors whose dot product predicts interaction. ALS (Hu, Koren &
Volinsky 2008) is closed-form per row, has two hyper-parameters that matter and trains in seconds.
A two-tower network can take side features (genres, release decade, user genre profile) and is
the standard shape for large-scale retrieval, but needs more tuning (temperature, negatives).

## Decision
Ship both as candidate sources and let the ranker weigh them.

- **ALS** is written out in NumPy (≈40 lines) instead of using the `implicit` package so it
  installs on Windows and Linux with no compiler, and the update equation is reviewable.
- **Two-tower** (PyTorch, CPU): id embedding + MLP over content on each side, in-batch softmax
  with logQ correction, and *item-id dropout* (20%) so the content path carries signal. Items
  with no interactions use the shared OOV id, which is what makes cold items retrievable.

## Evidence (from our runs; see README)
- On synthetic data the two-tower source beats ALS clearly (genre structure is the generative
  signal there) and is the only source that retrieves cold items (cold-item recall@20 > 0).
- On ml-latest-small, ALS, two-tower and popularity land within ~2 NDCG@10 points of each
  other overall, and the learned ranker on top of all three is best overall. Most test users
  there are cold (time split), so overall differences are dominated by the popularity back-off.
  On the 28 warm test users, ALS and two-tower *alone* score below popularity (NDCG@10 0.074 /
  0.079 vs 0.154) while the ranker that combines them with popularity and item features reaches
  0.206 - the sources are more useful as features than as rankers on this small, sparse data.
  ALS and the two-tower model were not tuned beyond defaults; that is an obvious next step.

## Consequences
Two models to retrain nightly instead of one; the cost is seconds on this data. If one source
stops contributing, the ranker's feature importances (logged at train time) will show it.
