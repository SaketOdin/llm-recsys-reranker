"""LLM-stage errors. Each carries the token usage of the failed call (if any) so it is still billed."""

from __future__ import annotations

from rsr.ports import TokenUsage


class LLMError(Exception):
    reason = "llm_error"

    def __init__(self, message: str = "", usage: TokenUsage | None = None) -> None:
        super().__init__(message or self.reason)
        self.usage = usage


class LLMRefusal(LLMError):
    reason = "refusal"


class LLMTruncated(LLMError):
    reason = "truncated"


class LLMInvalidOutput(LLMError):
    reason = "invalid_output"
