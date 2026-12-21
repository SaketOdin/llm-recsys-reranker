# ADR 0005: Hexagonal ports with a fake LLM for tests, CI and offline evaluation

**Status:** accepted

## Decision
The pipeline depends on ports (`CandidateSource`, `AnnIndex`, `RerankModel`) defined in
`rsr/ports.py`; `rsr/container.py` is the only place choosing adapters (Claude vs fake LLM, FAISS
vs exact search). Tests use `ScriptedFakeLLM` (one behaviour per failure mode) and the Claude
adapter is tested against a fake SDK client that asserts the request shape. Nothing in tests or
CI calls the real API.

## Consequences
The LLM-stage contract is fully tested without network or spend, but no live Claude call was
made while building this repository; `RSR_LLM_PROVIDER=claude` is implemented, not measured.
