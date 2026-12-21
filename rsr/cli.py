"""Command line: download, train, evaluate, gate, recommend, batch recompute and a quick demo."""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

from rsr.config import Settings
from rsr.observability import configure_logging

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GATES = ROOT / "gates" / "thresholds.toml"


def _settings(args: argparse.Namespace, **extra: Any) -> Settings:
    overrides: dict[str, Any] = {k: v for k, v in {
        "dataset": args.dataset, "work_dir": args.work_dir, "seed": args.seed,
        "llm_provider": getattr(args, "llm", None),
    }.items() if v is not None}
    overrides.update(extra)
    return Settings(**overrides)


def _emit(obj: Any, out: Path | None = None) -> None:
    text = json.dumps(obj, indent=2, default=str)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


def hardware() -> dict[str, str]:
    import torch

    return {"python": platform.python_version(), "platform": platform.platform(terse=True),
            "processor": platform.processor() or platform.machine(), "torch": torch.__version__, "device": "cpu"}


def cmd_download(args: argparse.Namespace) -> int:
    from rsr.data import movielens

    path = movielens.download(_settings(args).data_dir, force=args.force)
    _emit({"path": str(path)})
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from rsr.data import load_dataset
    from rsr.training import train

    s = _settings(args)
    result = train(load_dataset(s), s, all_data=args.all_data)
    result.models.save(s.artifacts_dir)
    report = {**result.report, "artifacts": str(s.artifacts_dir), "hardware": hardware()}
    _emit(report, s.reports_dir / f"train_{s.dataset}.json")
    return 0


def run_evaluation(s: Settings, variants: list[str]) -> dict[str, Any]:
    from rsr.container import build_container
    from rsr.data import load_dataset
    from rsr.data.split import eval_targets, time_split
    from rsr.evaluation.offline import evaluate

    ds = load_dataset(s)
    container = build_container(s)
    meta = container.models.meta.get("train_report", {})
    if meta.get("all_data"):
        raise SystemExit("artifacts were trained with --all-data; retrain without it to evaluate")
    split = time_split(ds.interactions, s.test_fraction)
    if meta.get("cutoff_ts") not in (None, split.cutoff):
        raise SystemExit("artifacts were trained on a different split; retrain")
    t0 = time.perf_counter()
    report = evaluate(container.pipeline, eval_targets(split, s.positive_rating), variants, seed=s.seed)
    report.update({"dataset": s.dataset, "seed": s.seed, "eval_seconds": round(time.perf_counter() - t0, 1),
                   "llm_provider": s.llm_provider, "hardware": hardware()})
    return report


def cmd_evaluate(args: argparse.Namespace) -> int:
    from rsr.pipeline import VARIANTS

    s = _settings(args)
    variants = args.variants.split(",") if args.variants else list(VARIANTS)
    _emit(run_evaluation(s, variants), args.out or s.reports_dir / f"eval_{s.dataset}.json")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    from rsr.evaluation.gate import check, load_checks

    s = _settings(args)
    path = args.report or s.reports_dir / f"eval_{s.dataset}.json"
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    result = check(report, load_checks(Path(args.thresholds), report.get("dataset", s.dataset)))
    _emit(result)
    return 0 if result["passed"] else 1


def _render(container: Any, rec: Any) -> dict[str, Any]:
    cat = container.models.catalog
    return {
        "user_id": rec.user_id, "cold_start": rec.cold_start, "candidates": rec.candidate_count,
        "items": [{"item_id": cat.vocab.raw(r.item_idx), "title": cat.titles[r.item_idx],
                   "genres": cat.genre_lists[r.item_idx], "score": round(r.score, 4), "reason": r.reason}
                  for r in rec.items],
        "stage_ms": rec.stage_ms, "llm": rec.llm.__dict__,
    }


def cmd_recommend(args: argparse.Namespace) -> int:
    from rsr.container import build_container

    container = build_container(_settings(args))
    rec = asyncio.run(container.pipeline.recommend(args.user_id, args.k, args.intent, use_llm=not args.no_llm))
    _emit(_render(container, rec))
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    """Recompute top-k for every known user (no LLM) and write JSONL - e.g. a nightly cache fill."""
    from rsr.container import build_container

    container = build_container(_settings(args, llm_provider="none"))
    models, pipe = container.models, container.pipeline
    users = models.store.users.ids.tolist()[: args.limit or None]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with out.open("w", encoding="utf-8") as fh:
        for uid in users:
            items, scores, _ = pipe.ranked(models.user_idx(uid), args.k, "ltr")
            fh.write(json.dumps({"user_id": uid, "items": [models.catalog.vocab.raw(i) for i in items],
                                 "scores": [round(x, 5) for x in scores]}) + "\n")
    secs = time.perf_counter() - t0
    _emit({"users": len(users), "out": str(out), "seconds": round(secs, 2),
           "ms_per_user": round(secs * 1000 / max(len(users), 1), 3)})
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Synthetic end to end in well under a minute: train -> evaluate -> gate -> recommend with intent."""
    from rsr.container import build_container
    from rsr.data import load_dataset
    from rsr.evaluation.gate import check, load_checks
    from rsr.training import train

    s = _settings(args, dataset="synthetic", llm_provider="fake")
    result = train(load_dataset(s), s)
    result.models.save(s.artifacts_dir)
    report = run_evaluation(s, ["popularity", "als", "two_tower", "ltr", "ltr+llm"])
    gate = check(report, load_checks(DEFAULT_GATES, "synthetic"))
    container = build_container(s)
    warm_user = int(container.models.store.users.ids[0])
    examples = {}
    for label, uid, intent in [("warm_no_intent", warm_user, None),
                               ("warm_light_friday", warm_user, "something light for a Friday night"),
                               ("cold_scary", 999_999, "a scary movie")]:
        rec = asyncio.run(container.pipeline.recommend(uid, 5, intent))
        examples[label] = _render(container, rec)
    summary = {v: d["overall"] for v, d in report["variants"].items()}
    _emit({"gate_passed": gate["passed"], "metrics": summary, "examples": examples},
          s.reports_dir / "demo_synthetic.json")
    return 0 if gate["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rsr", description=__doc__)
    p.add_argument("--dataset", choices=["synthetic", "movielens"])
    p.add_argument("--work-dir", type=Path)
    p.add_argument("--seed", type=int)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download MovieLens ml-latest-small from grouplens.org")
    d.add_argument("--force", action="store_true")
    d.set_defaults(fn=cmd_download)

    t = sub.add_parser("train", help="fit candidate generators + LambdaRank and save artifacts")
    t.add_argument("--all-data", action="store_true", help="refit generators on all data (serving; no eval)")
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate", help="offline metrics + interleaving on the time-based test window")
    e.add_argument("--variants", help="comma-separated subset of popularity,als,two_tower,ltr,ltr+llm")
    e.add_argument("--llm", choices=["fake", "none"], default="fake",
                   help="LLM used for the ltr+llm variant (offline eval never calls Claude)")
    e.add_argument("--out", type=Path)
    e.set_defaults(fn=cmd_evaluate)

    g = sub.add_parser("gate", help="fail (exit 1) if offline metrics breach gates/thresholds.toml")
    g.add_argument("--report", type=Path)
    g.add_argument("--thresholds", default=str(DEFAULT_GATES))
    g.set_defaults(fn=cmd_gate)

    r = sub.add_parser("recommend", help="recommend for one user")
    r.add_argument("--user-id", type=int)
    r.add_argument("--intent")
    r.add_argument("--k", type=int, default=10)
    r.add_argument("--llm", choices=["fake", "claude", "none"])
    r.add_argument("--no-llm", action="store_true")
    r.set_defaults(fn=cmd_recommend)

    b = sub.add_parser("batch", help="batch recompute top-k for all users to JSONL")
    b.add_argument("--out", default=".rsr/batch/recs.jsonl")
    b.add_argument("--k", type=int, default=20)
    b.add_argument("--limit", type=int, default=0)
    b.set_defaults(fn=cmd_batch)

    m = sub.add_parser("demo", help="synthetic end-to-end demo (train, evaluate, gate, recommend)")
    m.set_defaults(fn=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(Settings().env)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
