"""CI gate on offline metrics. Thresholds live in ``gates/thresholds.toml``, per dataset."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any


def lookup(report: dict[str, Any], dotted: str) -> float | None:
    """Resolve ``variants.ltr.overall.ndcg@10``-style paths. Keys may contain dots only via '/'."""
    node: Any = report
    for part in dotted.split("/"):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return float(node) if isinstance(node, int | float) else None


def check(report: dict[str, Any], checks: list[dict[str, Any]]) -> dict[str, Any]:
    results = []
    for c in checks:
        value = lookup(report, c["metric"])
        if value is None:
            results.append({**c, "value": None, "passed": False, "why": "metric missing"})
            continue
        ok = True
        why = []
        if "min" in c and value < c["min"]:
            ok = False
            why.append(f"{value:.4f} < min {c['min']}")
        if "max" in c and value > c["max"]:
            ok = False
            why.append(f"{value:.4f} > max {c['max']}")
        if "at_least_ratio_of" in c:
            other = lookup(report, c["at_least_ratio_of"])
            need = (other or 0.0) * float(c.get("ratio", 1.0))
            if other is None or value < need:
                ok = False
                why.append(f"{value:.4f} < {c.get('ratio', 1.0)} x {c['at_least_ratio_of']} ({need:.4f})")
        results.append({**c, "value": round(value, 4), "passed": ok, "why": "; ".join(why)})
    return {"passed": all(r["passed"] for r in results), "checks": results}


def load_checks(path: Path, dataset: str) -> list[dict[str, Any]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if dataset not in data:
        raise KeyError(f"no gate thresholds for dataset {dataset!r} in {path}")
    return list(data[dataset]["check"])
