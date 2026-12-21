"""Claude adapter for the ``RerankModel`` port (official ``anthropic`` SDK).

Conventions on every request:

* ``client.beta.messages.create`` with ``betas=["server-side-fallback-2026-07-01"]`` and
  ``fallbacks="default"`` (server-side re-run on a fallback model if a safety classifier declines).
* ``model="claude-opus-5-5"``, ``thinking={"type": "adaptive"}``, explicit
  ``output_config={"effort": ..., "format": {"type": "json_schema", ...}}`` (structured output).
  No ``budget_tokens``, no sampling parameters, no assistant prefill, no tools.
* The static system prompt carries ``cache_control`` so repeat calls read it from the prompt
  cache (only once it is long enough to be cacheable for the model; shorter prompts are simply
  not cached).
* ``stop_reason`` is checked before content is used: ``refusal`` -> ``LLMRefusal``;
  ``max_tokens`` / ``model_context_window_exceeded`` -> ``LLMTruncated``; ``pause_turn`` -> the
  assistant content is sent back unchanged and the turn resumed (bounded).
* Zero-arg ``AsyncAnthropic()``: credentials come from the environment / ``ant`` profile.

This adapter is never exercised against the real API in tests or CI; a fake client stands in.
"""

from __future__ import annotations

import json
from typing import Any

from rsr.llm.errors import LLMError, LLMInvalidOutput, LLMRefusal, LLMTruncated
from rsr.llm.prompts import SYSTEM, output_schema, render_prompt
from rsr.ports import RerankRequest, RerankResponse, TokenUsage

FALLBACK_BETA = "server-side-fallback-2026-07-01"
_TRUNCATED = ("max_tokens", "model_context_window_exceeded")
MAX_RESUMES = 2


def _add(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(a.input_tokens + b.input_tokens, a.output_tokens + b.output_tokens,
                      a.cache_creation_input_tokens + b.cache_creation_input_tokens,
                      a.cache_read_input_tokens + b.cache_read_input_tokens)


class ClaudeRerankModel:
    def __init__(self, model: str, effort: str, max_tokens: int, fallbacks: bool = True, client: Any = None) -> None:
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic()
        self._client = client
        self.name = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._fallbacks = fallbacks

    def request_kwargs(self, req: RerankRequest) -> dict[str, Any]:
        handles = [c.handle for c in req.candidates]
        kw: dict[str, Any] = {
            "model": self.name,
            "max_tokens": self._max_tokens,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self._effort,
                              "format": {"type": "json_schema", "schema": output_schema(handles)}},
            "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        }
        if self._fallbacks:
            kw["betas"] = [FALLBACK_BETA]
            kw["fallbacks"] = "default"
        return kw

    async def rerank(self, request: RerankRequest) -> RerankResponse:
        kwargs = self.request_kwargs(request)
        messages: list[dict[str, Any]] = [{"role": "user", "content": render_prompt(request)}]
        usage = TokenUsage()
        for _ in range(MAX_RESUMES + 1):
            resp = await self._client.beta.messages.create(messages=messages, **kwargs)
            usage = _add(usage, TokenUsage.from_api(resp.usage))
            if resp.stop_reason == "refusal":
                raise LLMRefusal("model declined", usage)
            if resp.stop_reason in _TRUNCATED:
                raise LLMTruncated(f"stop_reason={resp.stop_reason}", usage)
            if resp.stop_reason == "pause_turn":
                # pass the assistant content back unchanged (thinking blocks included) and resume
                messages = [*messages, {"role": "assistant", "content": resp.content}]
                continue
            text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMInvalidOutput("response was not valid JSON", usage) from exc
            if not isinstance(data, dict):
                raise LLMInvalidOutput("expected a JSON object", usage)
            return RerankResponse(data=data, usage=usage)
        raise LLMError("too many pause_turn resumes", usage)
