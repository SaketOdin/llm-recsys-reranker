# ADR 0001: A multi-stage funnel (retrieve -> rank -> LLM rerank)

**Status:** accepted

## Context
The catalog has ~10k items (MovieLens small) and a production one would have millions. Each stage
has a cost per item scored: a dot product (~ns), a gradient-boosted ranker over ~18 features (~µs),
an LLM call (~seconds and cents per *request*). No single model is both cheap enough to score
everything and expressive enough to use rich features and free-text intent.

## Decision
Three stages, each narrowing the set for the next:

1. **Candidate generation** (~100 per source, ~250 after union): popularity, implicit ALS and a
   two-tower model, the latter two served through an inner-product ANN index (FAISS HNSW).
   Sources are complementary: popularity is strong for new users, ALS for dense histories,
   two-tower for cold items (content tower) and cold users with intent.
2. **Learned ranking**: LightGBM LambdaRank over user, item and context features, plus each
   source's score and rank so it learns how far to trust each source.
3. **LLM rerank** of the top 20 only, for intent and diversity, with a one-line explanation.

Each stage is a port; the pipeline times each stage and exports a Prometheus histogram.

## Consequences
- Recall is capped by stage 1: an item no source proposes can never be shown. We measure
  ANN recall vs exact search and keep it in the CI gate.
- The ranker is trained on candidates produced by stage 1 (not random negatives), so training
  and serving distributions match.
- Cold-start users skip stage 2 (see ADR 0004): the ranker's best features are empty for them.
