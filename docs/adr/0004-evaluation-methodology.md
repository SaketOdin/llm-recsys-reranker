# ADR 0004: Evaluation methodology

**Status:** accepted

## Decision
- **Time-based split only.** The last 20% of events (by count) are the test window; within
  train, the last 20% is the ranker's label window. Random splits leak future popularity and
  co-occurrence into training and inflate every metric.
- **Relevance** = rating ≥ 4.0 in the test window, excluding items already seen in train.
- **Metrics:** recall@k, NDCG@k, MAP@k (k = 10, 20); catalogue coverage@10; intra-list
  diversity@10 (mean pairwise genre-Jaccard distance); novelty@10 (mean self-information).
- **Segments:** overall, warm users, cold users (no train history), and cold-item recall@20
  (relevant items with no train interactions).
- **Offline A/B:** team-draft interleaving between variants, replaying held-out positives as
  clicks, with a bootstrap 95% CI on P(B wins) - P(A wins). It is a replay: the logged users
  never saw our lists, so exposure bias in MovieLens carries over.
- **Gate:** absolute floors and *relative* checks (e.g. the ranker must beat popularity; the LLM
  stage may not cost more than 10-15% NDCG and must not reduce diversity) in
  `gates/thresholds.toml`, run in CI on synthetic data and on ml-latest-small.

## Consequences
- On ml-latest-small the time split leaves most test users cold (88 of 116 in our run), so
  overall numbers are dominated by the cold-start policy. We report warm and cold separately.
- One seed and one split: differences of a point or two of NDCG are within noise; the
  interleaving CIs make this visible.
