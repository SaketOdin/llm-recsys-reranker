"""The Claude adapter against a fake SDK client - the real API is never called in tests."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from rsr.llm.claude import FALLBACK_BETA, ClaudeRerankModel
from rsr.llm.errors import LLMInvalidOutput, LLMRefusal, LLMTruncated
from tests.test_reranker import request


def resp(stop="end_turn", text=None, content=None):
    usage = SimpleNamespace(input_tokens=1200, output_tokens=150, cache_creation_input_tokens=0,
                            cache_read_input_tokens=900)
    if content is None:
        content = [SimpleNamespace(type="thinking", thinking="..."),
                   SimpleNamespace(type="text", text=text if text is not None else
                                   json.dumps({"items": [{"id": "c2", "reason": "fits"}]}))]
    return SimpleNamespace(stop_reason=stop, content=content, usage=usage)


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def model(client):
    return ClaudeRerankModel("claude-opus-5-5", "low", 8000, fallbacks=True, client=client)


def test_request_follows_api_conventions():
    client = FakeClient(resp())
    out = asyncio.run(model(client).rerank(request(intent="light")))
    assert out.data["items"][0]["id"] == "c2"
    assert out.usage.cache_read_input_tokens == 900
    kw = client.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"]["effort"] == "low"
    schema = kw["output_config"]["format"]["schema"]
    assert schema["properties"]["items"]["items"]["properties"]["id"]["enum"] == [f"c{i}" for i in range(1, 11)]
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    for banned in ("temperature", "top_p", "top_k", "tool_choice", "budget_tokens"):
        assert banned not in kw
    assert [m["role"] for m in kw["messages"]] == ["user"]  # no assistant prefill
    assert "<intent>light</intent>" in kw["messages"][0]["content"]


def test_refusal_and_truncation_raise_with_usage():
    with pytest.raises(LLMRefusal) as e:
        asyncio.run(model(FakeClient(resp("refusal"))).rerank(request()))
    assert e.value.usage is not None and e.value.usage.input_tokens == 1200
    with pytest.raises(LLMTruncated):
        asyncio.run(model(FakeClient(resp("max_tokens"))).rerank(request()))


def test_pause_turn_resumes_with_content_passed_back_unchanged():
    paused_content = [SimpleNamespace(type="thinking", thinking="partial", signature="sig")]
    client = FakeClient(resp("pause_turn", content=paused_content), resp())
    out = asyncio.run(model(client).rerank(request()))
    assert out.usage.input_tokens == 2400
    second = client.calls[1]["messages"]
    assert second[-1] == {"role": "assistant", "content": paused_content}


def test_non_json_output_is_invalid():
    with pytest.raises(LLMInvalidOutput):
        asyncio.run(model(FakeClient(resp(text="not json"))).rerank(request()))
