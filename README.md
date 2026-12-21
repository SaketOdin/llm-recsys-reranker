# llm-recsys-reranker

A multi-stage recommender that combines classic recommender ML with an LLM reranking stage:
**popularity / implicit ALS / two-tower candidates behind a FAISS HNSW index → LightGBM
LambdaRank → Claude reranks the top 20 for the user's stated intent and for diversity**, and
writes a one-line reason per item. The LLM is constrained to the candidate list, validated,
held to latency and cost budgets, and falls back to the ranker order on any failure.

![CI](https://github.com/SaketOdin/llm-recsys-reranker/actions/workflows/ci.yml/badge.svg)

```mermaid
flowchart LR
    U[POST /recommend<br/>user_id, intent, k] --> F[Feature lookup<br/>+ intent genre hint]
    F --> P[Popularity]
    F --> A[Implicit ALS<br/>+ FAISS HNSW]
    F --> T[Two-tower<br/>+ FAISS HNSW]
    P & A & T --> C[Candidate union<br/>~250 items]
    C --> R[LightGBM LambdaRank<br/>18 user/item/context features]
    F -. cold user .-> CP[Intent-aware popularity]
    R --> K[Top 20]
    CP --> K
    K --> L{Claude rerank<br/>within budget?}
    L -->|valid JSON, known ids| O[k items + one-line reasons]
    L -->|timeout / invalid / refusal / over budget| FB[Ranker order]
    FB --> O
```

Designed and directed by Saket Gupta; code largely written with Claude (AI pair-programmer).

## What is real, what is simulated, what was not run

| Part | Status |
|---|---|
| MovieLens `ml-latest-small` | **Real.** Downloaded at run time from grouplens.org by `rsr download`; never committed (its license forbids redistribution). |
| Synthetic dataset | **Synthetic**, seeded generator used for unit tests and the fast CI gate. Its numbers say nothing about real-world quality. |
| Popularity, ALS, two-tower, FAISS, LambdaRank | **Real** models, trained and evaluated locally on CPU. |
| LLM stage in tests, CI and offline evaluation | **Simulated** with a deterministic heuristic fake (keyword intent lexicon + MMR diversity). The `ltr+llm` numbers below measure that heuristic, *not* Claude. |
| Claude adapter (`RSR_LLM_PROVIDER=claude`) | Implemented against the installed `anthropic` SDK and tested against a **fake SDK client** only. **No live Claude call was made** while building this repo, so there are no Claude latency, cost or quality numbers here. |
| Offline A/B | **Replay** simulation (team-draft interleaving over held-out positives), not live traffic. |
| Docker image, docker-compose, k8s, dev container | Written, **not built or run locally** (Docker daemon unavailable). CI builds the image and smoke-tests it. |
| GPU | Not used. Everything is CPU. |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU wheel; can be slow
pip install -e ".[dev]"

rsr demo                                  # synthetic: train -> evaluate -> gate -> example requests (~1 min)

rsr download                              # MovieLens ml-latest-small from grouplens.org
rsr --dataset movielens train             # ~2.5 min on the laptop below
rsr --dataset movielens evaluate          # all variants, segments, interleaving, ANN recall
rsr --dataset movielens gate              # exits 1 if gates/thresholds.toml is breached
rsr --dataset movielens recommend --user-id 414 --intent "something light for a Friday night" --k 5
rsr --dataset movielens batch --out .rsr/batch/recs.jsonl   # batch recompute for all users (no LLM)

RSR_DATASET=movielens uvicorn rsr.serving.api:create_app --factory --port 8000
curl -s localhost:8000/recommend -H 'content-type: application/json' \
     -d '{"user_id": 414, "intent": "something light for a Friday night", "k": 5}'
```

To use Claude for the rerank stage set `RSR_LLM_PROVIDER=claude` and provide credentials the
zero-arg `Anthropic()` client can find (`ANTHROPIC_API_KEY` or an `ant auth login` profile).
Budgets: `RSR_LLM_TIMEOUT_S`, `RSR_LLM_MAX_COST_PER_REQUEST_USD`, `RSR_LLM_BUDGET_USD`.

### API

`POST /recommend` `{"user_id": int|null, "intent": str|null (≤300 chars), "k": int, "use_llm": bool}`
returns items (id, title, genres, score, reason), `cold_start`, candidate count, **per-stage
latency** (`feature_lookup`, `retrieval`, `ranking`, `llm_rerank`, `total` in ms) and the LLM
outcome (`used` / `partial` / `fallback` / `skipped` / `disabled`, reason, tokens, cost).
Also `/healthz`, `/readyz`, `/metrics` (Prometheus: `rsr_stage_seconds`, `rsr_llm_rerank_total`,
`rsr_llm_cost_usd_total`, `rsr_llm_tokens_total`, ...).

## Results

All numbers below come from runs executed while building the repo, on **one machine: Windows 11
on ARM64 (Qualcomm Snapdragon, 12 cores), Python 3.13, torch 2.16 CPU, FAISS 1.16 (HNSW), LightGBM
4.7**, seed 42, one time split (test = last 20% of events, relevance = rating ≥ 4). Single seed
and split: treat differences of a point or two as noise. Full JSON reports are written to
`.rsr/reports/` by `rsr train` / `rsr evaluate`.

### MovieLens ml-latest-small (100,836 ratings, 610 users, 9,742 movies)

Test window: 116 users with positives, of whom **88 are cold** (no train history) and 28 warm;
1,857 test items have no train interactions. Train time 142 s (ALS 21.8 s, two-tower 44.1 s for the
final fit); evaluation of all variants 21 s.

| Variant | Recall@10 | NDCG@10 | MAP@10 | Recall@20 | NDCG@20 | NDCG@10 warm | NDCG@10 cold | Coverage@10 | ILD@10 | Novelty@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| popularity | 0.0799 | 0.3720 | 0.2614 | 0.1248 | 0.3296 | 0.1538 | 0.4414 | 0.0063 | 0.7576 | 1.839 |
| ALS | 0.0753 | 0.3527 | 0.2502 | 0.1181 | 0.3108 | 0.0742 | 0.4414 | 0.0205 | 0.7639 | 1.926 |
| two-tower | 0.0718 | 0.3538 | 0.2498 | 0.1109 | 0.3079 | 0.0787 | 0.4414 | 0.0225 | 0.7458 | 2.383 |
| **LTR (all sources + LambdaRank)** | 0.0912 | **0.3844** | 0.2666 | **0.1338** | **0.3367** | **0.2055** | 0.4414 | 0.0123 | 0.7448 | 2.067 |
| LTR + *fake* LLM stage | 0.0922 | 0.3842 | 0.2672 | 0.1338 | 0.3348 | 0.2160 | 0.4377 | 0.0122 | 0.7515 | 2.064 |

- Cold users get the same intent-aware popularity in every variant (the cold-start policy), so
  their column is identical; the overall numbers are dominated by them.
- On warm users the ranker is clearly ahead of every single source (0.206 vs 0.154 popularity),
  while ALS and two-tower *alone* fall below popularity - they help as ranker features.
- Cold-item recall@20 is 0.003 for two-tower and 0.002 for LTR (0 for popularity/ALS): the
  content tower can reach cold items in principle, but on real data it rarely ranks them high.
- ANN recall@50 vs exact search: ALS 1.000, two-tower 0.995.
- Interleaving@10 (team draft, 116 users, bootstrap 95% CI of P(B wins) − P(A wins)):
  LTR vs popularity +0.017 [−0.121, +0.164]; vs ALS +0.026 [−0.112, +0.164]; vs two-tower +0.043
  [−0.095, +0.181]; LTR+fake-LLM vs LTR −0.138 [−0.276, +0.000]. None of the LTR wins is
  significant at this sample size.
- Batch recompute (`rsr batch`, LTR, no LLM): 522 users in 15.6 s (29.9 ms/user).

### Synthetic (seeded; 300 users, 500 items, 14,026 interactions)

| Variant | Recall@10 | NDCG@10 | MAP@10 | Recall@20 | Coverage@10 | ILD@10 | Novelty@10 | Cold-item recall@20 |
|---|---|---|---|---|---|---|---|---|
| popularity | 0.0814 | 0.0563 | 0.0406 | 0.1322 | 0.064 | 0.916 | 1.738 | 0.000 |
| ALS | 0.0686 | 0.0496 | 0.0349 | 0.1306 | 0.690 | 0.923 | 2.763 | 0.000 |
| two-tower | 0.1491 | 0.1019 | 0.0727 | 0.2468 | 0.866 | 0.737 | 4.323 | 0.429 |
| **LTR** | **0.2164** | **0.1426** | **0.1030** | **0.2941** | 0.654 | 0.772 | 3.071 | 0.214 |
| LTR + *fake* LLM stage | 0.2021 | 0.1346 | 0.0979 | 0.2941 | 0.622 | 0.807 | 3.008 | 0.214 |

192 test users (188 warm, 4 cold), 19 cold items. Interleaving@10: LTR beats popularity
(+0.109 [+0.031, +0.182]) and ALS (+0.125 [+0.052, +0.198]); vs two-tower +0.057 [−0.021, +0.130];
LTR+fake-LLM vs LTR −0.078 [−0.151, −0.005]. Train 8.8 s, eval 10.1 s.

### The LLM stage, honestly

With the heuristic fake, the LLM stage behaves as designed - higher intra-list diversity
(synthetic ILD 0.772 → 0.807) for a small accuracy cost (NDCG@10 0.143 → 0.135), and intent
reaches the reranker: share of top-10 items matching the intent's genres on 50 warm users,
ranker → ranker+fake LLM, e.g. "something light for a Friday night" 0.375 → 0.489 (MovieLens),
0.388 → 0.546 (synthetic). Because the fake uses the same lexicon as the metric, this checks the
plumbing, not quality. MovieLens has no intent text; a real assessment of Claude needs live calls
on human-rated intents, which were not run.

Per-request latency, MovieLens artifacts, in-process pipeline, 50 warm users after 10 warm-up
requests, k = 10, intent given, fake LLM (median / p95 ms): feature lookup 0.06 / 0.07, retrieval
8.0 / 10.4 (three sources, two FAISS searches), ranking 9.5 / 13.0 (LightGBM over ~250
candidates), fake LLM stage 2.1 / 2.4, total 19.9 / 22.5. The fake reports approximate token
counts, so its "cost" (~$0.008 per request at the configured prices) only exercises the
accounting; it is not a measured Claude cost. A real Claude call would dominate latency
(seconds), which is why it has its own timeout and can be turned off per request (`use_llm`).

## Design decisions

- **Multi-stage funnel** ([ADR 0001](docs/adr/0001-multi-stage-funnel.md)): cheap, high-recall
  retrieval; a learned ranker trained on the candidates retrieval really produces; the LLM only
  on the top 20.
- **Both MF and two-tower** ([ADR 0002](docs/adr/0002-two-tower-vs-mf.md)): ALS written in NumPy
  (no compiler needed on Windows); two-tower with logQ-corrected in-batch softmax and item-id
  dropout so cold items get embeddings from content.
- **Where the LLM adds value** ([ADR 0003](docs/adr/0003-where-the-llm-adds-value.md)): intent,
  diversity, explanations - not retrieval. Opaque handles + an enum JSON schema so it cannot name
  an item outside the candidate list; validation, merge, fallback, latency and cost budgets.
- **Evaluation methodology** ([ADR 0004](docs/adr/0004-evaluation-methodology.md)): time split,
  warm/cold segments, beyond-accuracy metrics, interleaving, a CI gate with relative checks.
- **Ports and fakes** ([ADR 0005](docs/adr/0005-ports-and-fakes.md)): hexagonal layout, one
  `container.py`; tests and CI never call the real API.
- **Cold start:** new users skip the ranker and get popularity filtered by the intent's genres
  (the two-tower user tower can also embed a genre profile); new items are reachable only through
  the two-tower content tower.

### Claude API usage

`rsr/llm/claude.py`: official `anthropic` SDK, zero-arg `AsyncAnthropic()`,
`client.beta.messages.create` with `betas=["server-side-fallback-2026-07-01"]` and
`fallbacks="default"`, `model="claude-opus-5-5"`, `thinking={"type": "adaptive"}`,
`output_config={"effort": "low", "format": {"type": "json_schema", ...}}`, cache-controlled system
prompt, no sampling parameters / prefill / tool forcing. `stop_reason` is checked first:
`refusal` and `max_tokens` become fallbacks (still billed), `pause_turn` resumes with the assistant
content passed back unchanged. Prices used for cost estimates are configurable (`RSR_PRICE_*`) and
should be checked against the current price list.

## Repository layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the code map and request lifecycle, and
[docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) for talking points.

## CI

`.github/workflows/ci.yml` (push and pull request): ruff, mypy, pytest; the synthetic evaluation
gate (`rsr demo`); the MovieLens job (download, train, evaluate, gate); Docker build plus an API
smoke test against the running container. `.github/workflows/devcontainer.yml` builds the dev
container and runs the tests inside it. All CI uses `RSR_LLM_PROVIDER=fake`.

## Run in a dev container

Open the folder in VS Code with the Dev Containers extension and choose **Reopen in Container**
(or use GitHub Codespaces). The container uses `mcr.microsoft.com/devcontainers/python:1-3.12-bookworm`,
creates a venv at `/home/vscode/.venv`, installs CPU PyTorch and the package with dev extras
(the torch download can take a few minutes), and forwards port 8000. No extra services are needed.
Then run `pytest -q`, `rsr demo`, or the MovieLens commands above.

## License

MIT (code). MovieLens data is subject to GroupLens' own terms and is not redistributed here.
