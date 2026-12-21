"""Smoke test against a running API (used by CI against the Docker container)."""

from __future__ import annotations

import sys
import time

import httpx


def main(base: str = "http://localhost:8000") -> int:
    deadline = time.time() + 300
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/readyz", timeout=5).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(3)
    else:
        print("API never became ready", file=sys.stderr)
        return 1
    warm = httpx.post(f"{base}/recommend", json={"user_id": 1, "intent": "something light for a Friday night",
                                                 "k": 5}, timeout=30).json()
    cold = httpx.post(f"{base}/recommend", json={"user_id": 99999999, "k": 5, "use_llm": False}, timeout=30).json()
    assert len(warm["items"]) == 5 and warm["llm"]["status"] in {"used", "partial"}, warm
    assert cold["cold_start"] is True and len(cold["items"]) == 5, cold
    metrics = httpx.get(f"{base}/metrics", timeout=10).text
    assert "rsr_stage_seconds_bucket" in metrics
    print({"warm_stage_ms": warm["stage_ms"], "llm": warm["llm"]["status"], "cold_items": len(cold["items"])})
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
