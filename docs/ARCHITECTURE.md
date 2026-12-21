# Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (rsr train / batch)"]
        D[(MovieLens / synthetic<br/>interaction log)] --> S[Time split<br/>base / label / test]
        S --> FS[Feature store build]
        S --> POP[Popularity<br/>time-decayed]
        S --> ALS[Implicit ALS<br/>NumPy]
        S --> TT[Two-tower<br/>PyTorch CPU]
        ALS --> IDX1[FAISS HNSW<br/>inner product]
        TT --> IDX2[FAISS HNSW<br/>inner product]
        FS & POP & IDX1 & IDX2 --> LTRD[Candidates + labels<br/>from label window]
        LTRD --> LTR[LightGBM LambdaRank]
    end
    subgraph Online["Online (/recommend)"]
        R[user_id, intent, k] --> L[Feature lookup<br/>+ intent genre hint]
        L --> RET[Retrieval: union of sources]
        RET --> RANK[LambdaRank scoring]
        L -. cold user .-> CP[Intent-aware popularity]
        RANK --> TOP[Top 20]
        CP --> TOP
        TOP --> LLM{LLM rerank<br/>budget ok?}
        LLM -->|valid| OUT[k items + reasons]
        LLM -->|timeout / invalid / refusal / over budget| FB[Ranker order]
        FB --> OUT
    end
    LTR --> RANK
    IDX1 --> RET
    IDX2 --> RET
```

## Code map

| Layer | Module | Notes |
|---|---|---|
| Config | `rsr/config.py` | pydantic-settings, `RSR_` prefix |
| Domain / ports | `rsr/domain.py`, `rsr/ports.py` | `CandidateSource`, `AnnIndex`, `RerankModel` |
| Data | `rsr/data/` | synthetic generator, MovieLens download/load, time split, eval targets |
| Features | `rsr/features/store.py` | catalog, feature store (one code path offline and online) |
| Candidates | `rsr/candidates/` | popularity, ALS, two-tower, FAISS/exact ANN |
| Ranking | `rsr/ranking/ltr.py` | features + LambdaRank |
| LLM | `rsr/llm/` | prompts + schema, Claude adapter, fakes, reranker (validation, budgets) |
| Pipeline | `rsr/pipeline.py` | variants, cold-start routing, stage timings |
| Composition | `rsr/container.py` | the only place adapters are chosen |
| Eval | `rsr/evaluation/` | metrics, offline evaluation, interleaving, gate |
| Serving | `rsr/serving/api.py` | FastAPI `/recommend`, `/healthz`, `/readyz`, `/metrics` |
| CLI | `rsr/cli.py` | download, train, evaluate, gate, recommend, batch, demo |

## Request lifecycle

1. **feature_lookup** - map `user_id` to the feature store; parse the intent into a genre hint
   with a small lexicon (`rsr/intent.py`).
2. **retrieval** - each source returns up to `RSR_CANDIDATES_PER_SOURCE` unseen items; ALS and
   two-tower go through the ANN index with over-fetch + exclusion of seen items.
3. **ranking** - 18 features per candidate; LambdaRank score; top `max(k, RSR_RERANK_TOP_K)`.
   Cold users skip this stage (intent-aware popularity instead).
4. **llm_rerank** - optional; see ADR 0003 for the contract.

Each stage's wall time is returned in `stage_ms` and observed in `rsr_stage_seconds{stage=...}`.
LLM outcomes are counted in `rsr_llm_rerank_total{status,reason}` and spend in
`rsr_llm_cost_usd_total`.

## Training windows

```mermaid
gantt
    dateFormat X
    axisFormat %s
    section Timeline
    base window (fit generators for ranker data) :a, 0, 64
    label window (ranker labels)                  :b, 64, 80
    test window (evaluation only)                 :c, 80, 100
```

Generators are refit on base+label before evaluation (what a nightly retrain would do); the
ranker keeps what it learned from the label window. `rsr train --all-data` refits generators on
everything for serving.

## Known simplifications
- The feature store is in-process (NumPy arrays); a production system would put it behind the
  same interface in Redis or a feature-store service.
- The "now" used for recency features at serving time is the end of the training window.
- The LLM spend meter is per process.
