# ADR 0003: Where the LLM adds value, and where it does not

**Status:** accepted

## Context
It is tempting to let an LLM "do recommendations". It has broad world knowledge about films and
can read free-text intent ("something light for a Friday night"). It has no knowledge of *this*
user's history beyond what fits in the prompt, is slow (seconds) and costs money per call, and
can invent items.

## Decision
The LLM is a **final, optional, bounded** stage:

- **Adds value:** interpreting free-text intent; trading a little accuracy for diversity in a
  short list; writing a one-line explanation per item.
- **Does not:** retrieval (it cannot scan 10k items per request, and would hallucinate), or
  learning from feedback (the ranker does that, cheaply, from logs).

Guard rails (each has a test in `tests/test_reranker.py`):
- Constrained output: candidates appear as handles `c1..cK`; the JSON-schema structured output
  makes `id` an enum of exactly those handles; the reranker still drops unknown and duplicate
  handles and normalises reasons to one short line.
- Validation + merge: if fewer than 50% of the requested items are valid, the answer is
  discarded; otherwise valid picks come first, then the remaining ranker order.
- Latency budget (`RSR_LLM_TIMEOUT_S`) via cancellation; cost budget per request (estimate
  checked before calling) and per process (spend meter). Any failure serves the ranker order.
- Prompt-cached system prompt; intent and titles are framed as data, not instructions.

## Honest limits
Offline, the LLM stage is evaluated with a deterministic heuristic fake, not Claude. Those runs
show the expected shape - higher intra-list diversity and slightly lower NDCG - and show that the
plumbing works, but they are not evidence of Claude's quality. A real assessment needs live
traffic or human-rated intents; MovieLens contains no intent text at all.
