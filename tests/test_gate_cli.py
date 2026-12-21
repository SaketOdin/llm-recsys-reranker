import json

import pytest

from rsr.cli import DEFAULT_GATES, main
from rsr.evaluation.gate import check, load_checks, lookup

REPORT = {"variants": {"ltr": {"overall": {"ndcg@10": 0.30}}, "popularity": {"overall": {"ndcg@10": 0.25}}}}


def test_gate_checks():
    ok = check(REPORT, [{"metric": "variants/ltr/overall/ndcg@10", "min": 0.2},
                        {"metric": "variants/ltr/overall/ndcg@10",
                         "at_least_ratio_of": "variants/popularity/overall/ndcg@10", "ratio": 1.1}])
    assert ok["passed"]
    bad = check(REPORT, [{"metric": "variants/ltr/overall/ndcg@10", "min": 0.5}])
    assert not bad["passed"] and "min" in bad["checks"][0]["why"]
    missing = check(REPORT, [{"metric": "variants/nope/x", "min": 0}])
    assert not missing["passed"]
    assert lookup(REPORT, "variants/ltr/overall") is None


@pytest.mark.parametrize("dataset", ["synthetic", "movielens"])
def test_thresholds_file_parses(dataset):
    checks = load_checks(DEFAULT_GATES, dataset)
    assert checks and all("metric" in c for c in checks)


def common(settings):
    return ["--work-dir", str(settings.work_dir), "--seed", str(settings.seed)]


def test_cli_recommend_batch_and_gate(trained, settings, tmp_path, capsys, monkeypatch):
    for k, v in {"RSR_SYNTH_USERS": "150", "RSR_SYNTH_ITEMS": "200", "RSR_SYNTH_INTERACTIONS_PER_USER": "30",
                 "RSR_CANDIDATES_PER_SOURCE": "50", "RSR_ENV": "test"}.items():
        monkeypatch.setenv(k, v)
    uid = int(trained.models.store.users.ids[0])
    assert main([*common(settings), "recommend", "--user-id", str(uid), "--k", "3", "--intent", "light"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert len(rec["items"]) == 3 and rec["llm"]["status"] in {"used", "partial"}

    out = tmp_path / "recs.jsonl"
    assert main([*common(settings), "batch", "--out", str(out), "--k", "5", "--limit", "20"]) == 0
    capsys.readouterr()
    lines = out.read_text().splitlines()
    assert len(lines) == 20 and len(json.loads(lines[0])["items"]) == 5

    report = tmp_path / "eval.json"
    assert main([*common(settings), "evaluate", "--variants", "popularity,ltr,ltr+llm", "--out", str(report)]) == 0
    capsys.readouterr()
    ev = json.loads(report.read_text())
    assert set(ev["variants"]) == {"popularity", "ltr", "ltr+llm"}
    assert "ltr_vs_ltr+llm" in ev["interleaving@10"]
    thresholds = tmp_path / "t.toml"
    thresholds.write_text('[synthetic]\ncheck = [{metric = "variants/ltr/overall/ndcg@10", min = 0.0}]\n')
    assert main([*common(settings), "gate", "--report", str(report), "--thresholds", str(thresholds)]) == 0
    thresholds.write_text('[synthetic]\ncheck = [{metric = "variants/ltr/overall/ndcg@10", min = 2.0}]\n')
    assert main([*common(settings), "gate", "--report", str(report), "--thresholds", str(thresholds)]) == 1
