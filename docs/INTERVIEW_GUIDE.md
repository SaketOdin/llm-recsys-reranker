# Interview guide

Talking points and likely questions, with where the answer lives in the code.

## 60-second pitch
A four-stage recommender on MovieLens: three candidate sources (popularity, implicit ALS, a
two-tower model behind a FAISS HNSW index), a LightGBM LambdaRank ranker trained on the
candidates those sources actually produce, and an optional Claude stage that reranks the top 20
for the user's stated intent and diversity and explains each pick. The LLM is constrained to the
candidate list, validated, budgeted for latency and cost, and falls back to the ranker order on
any failure. Evaluation is time-based with cold-start segments, interleaving between variants and
a CI gate on offline metrics.

## Questions you should be ready for

**Why not let the LLM recommend directly?** It cannot see 10k items per request, does not know
the user's history beyond the prompt, costs cents and seconds per call and can hallucinate items.
Retrieval and ranking are cheap and learn from logs; the LLM is used only where language matters
(intent, explanation) - ADR 0003.

**How do you stop the LLM inventing items?** Opaque handles `c1..cK`, a structured-output schema
whose `id` is an enum of those handles, then validation (`rsr/llm/reranker.py::validate`) that
drops unknown or duplicate ids. Below 50% valid we discard the answer.

**What happens if Claude is slow or down?** `asyncio.wait_for` cancels after `RSR_LLM_TIMEOUT_S`
and the ranker order is served; status `fallback/timeout` is counted in Prometheus. Timeouts are
charged at the pre-call estimate because the provider may still bill them.

**How is the ranker trained without leakage?** Generators are fit on the base window; candidates
for users active in the label window are labelled by what they did there; generators are then
refit on all train data for evaluation on the later test window (`rsr/training.py`).

**Why are LTR gains on MovieLens small?** With a time split on ml-latest-small most test users
are new (88 of 116), so they get the cold-start policy, identical across variants. On warm users
the ranker beats popularity by a clear margin. Be explicit that this is one seed, one split.

**Cold start?** Cold items: two-tower content tower with an OOV id (trained with id-dropout).
Cold users: skip the ranker, serve popularity filtered by the intent's genres; the two-tower user
tower can also embed a genre profile. MF cannot serve either, by construction.

**How do you know the ANN index is not losing recall?** `ann_recall@50` against exact search is
in every evaluation report and gated at >= 0.95.

**What does interleaving buy over comparing NDCG?** It is a paired, per-user comparison, more
sensitive than comparing two averages, and is how online A/B tests of rankers are usually run.
Offline it is still a replay of logged positives, so it inherits exposure bias.

**What would you do next?** Live Claude evaluation on a set of human-rated intents; a shared
feature store and spend meter; a GPU two-tower with hard negatives on MovieLens 25M; an
online interleaving experiment; calibrate the LLM's diversity trade-off per surface.

## Numbers to quote
Only those in the README "Results" section - they come from runs on the stated hardware.
