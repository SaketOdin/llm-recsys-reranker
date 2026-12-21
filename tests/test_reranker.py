import asyncio
from typing import Any

import pytest

from rsr.llm.fake import HeuristicFakeLLM, ScriptedFakeLLM
from rsr.llm.reranker import MAX_REASON_CHARS, LLMReranker, Pricing, SpendMeter, validate
from rsr.ports import CandidateView, RerankRequest, TokenUsage

PRICING = Pricing(4.0, 20.0, 5.0, 0.2)
GENRES = [["Comedy"], ["Horror"], ["Drama"], ["Comedy", "Romance"], ["Horror", "Thriller"], ["Animation"],
          ["Action"], ["Sci-Fi"], ["Comedy"], ["War"]]


def request(n=10, k=5, intent=None) -> RerankRequest:
    cands = [CandidateView(handle=f"c{j + 1}", item_idx=100 + j, title=f"Film {j}", genres=GENRES[j % 10],
                           year=2000, model_rank=j + 1) for j in range(n)]
    return RerankRequest(candidates=cands, k=k, intent=intent)


def make(model, **kw) -> LLMReranker:
    args: dict[str, Any] = dict(timeout_s=1.0, max_cost_per_request_usd=0.05, min_valid_fraction=0.5)
    args.update(kw)
    meter = args.pop("meter", SpendMeter(10.0))
    return LLMReranker(model, PRICING, meter, **args)


ORDER = list(range(100, 110))


def run(reranker, req=None):
    return asyncio.run(reranker.rerank(req or request(), ORDER))


def test_valid_answer_is_used_and_costed():
    items, out = run(make(ScriptedFakeLLM("reverse")))
    assert [i for i, _ in items] == [104, 103, 102, 101, 100]
    assert out.status == "used" and out.valid_items == 5
    assert out.cost_usd == pytest.approx((1000 * 4 + 300 * 20) / 1e6)
    assert all(r == "reversed" for _, r in items)


def test_invented_ids_trigger_fallback_to_ranker_order():
    items, out = run(make(ScriptedFakeLLM("invalid_ids")))
    assert out.status == "fallback" and out.reason == "invalid_output"
    assert [i for i, _ in items] == ORDER[:5]
    assert all(r is None for _, r in items)


def test_duplicates_are_dropped_and_merged():
    items, out = run(make(ScriptedFakeLLM("duplicates")))
    ids = [i for i, _ in items]
    assert len(ids) == len(set(ids)) == 5
    assert out.status == "partial" and out.dropped_items == 2


@pytest.mark.parametrize("behaviour", ["garbage", "too_few"])
def test_unusable_output_falls_back(behaviour):
    items, out = run(make(ScriptedFakeLLM(behaviour)))
    assert out.status == "fallback"
    assert [i for i, _ in items] == ORDER[:5]


@pytest.mark.parametrize("behaviour,reason", [("refusal", "refusal"), ("truncated", "truncated")])
def test_model_errors_fall_back_but_are_still_billed(behaviour, reason):
    meter = SpendMeter(10.0)
    _, out = run(make(ScriptedFakeLLM(behaviour), meter=meter))
    assert out.status == "fallback" and out.reason == reason
    assert out.cost_usd > 0 and meter.spent_usd == pytest.approx(out.cost_usd)


def test_latency_budget_cancels_slow_calls():
    items, out = run(make(ScriptedFakeLLM("slow", delay_s=2.0), timeout_s=0.05))
    assert out.status == "fallback" and out.reason == "timeout"
    assert out.latency_ms < 1000
    assert out.cost_usd > 0  # charged at the estimate: the provider may still bill a cancelled call
    assert [i for i, _ in items] == ORDER[:5]


def test_per_request_cost_cap_skips_the_call():
    model = ScriptedFakeLLM("ok")
    _, out = run(make(model, max_cost_per_request_usd=0.0001))
    assert out.status == "skipped" and out.reason == "request_cost_cap" and model.calls == 0


def test_spend_budget_stops_llm_calls():
    model = ScriptedFakeLLM("ok", usage=TokenUsage(input_tokens=1000, output_tokens=1000))
    reranker = make(model, meter=SpendMeter(0.05))
    statuses = [run(reranker)[1].status for _ in range(5)]
    assert statuses[0] == "used" and statuses[-1] == "skipped"
    assert reranker.meter.spent_usd <= 0.05 + 0.025


def test_reasons_are_single_short_lines():
    items, _ = run(make(ScriptedFakeLLM("long_reasons")))
    for _, r in items:
        assert r is not None and "\n" not in r and len(r) <= MAX_REASON_CHARS


def test_validate_rejects_non_string_ids_and_caps_k():
    req = request(k=2)
    valid, dropped = validate({"items": [{"id": 3}, "c1", {"id": "c1"}, {"id": "c2"}, {"id": "c3"}]}, req)
    assert [i for i, _ in valid] == [100, 101] and dropped == 3


def test_heuristic_fake_follows_intent_and_drops_contradictions():
    items, out = run(make(HeuristicFakeLLM()), request(intent="something light for a Friday night"))
    picked = [GENRES[i - 100] for i, r in items if r is not None]
    assert out.status in {"used", "partial"}
    assert "Comedy" in picked[0] or "Animation" in picked[0]
    assert ["Horror"] not in picked
