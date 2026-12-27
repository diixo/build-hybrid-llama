"""Check the original tasks separately from ADR-0031's shared readout."""
import json

import pytest


def test_all_nine_original_protocols_and_checkpoint_reuse():
    from tools.verify_origins import recount

    by_weight = recount()
    assert len(by_weight) == 72
    assert sum(map(len, by_weight.values())) == 93
    assert sum("binding-2026-12-26" in tables for tables in by_weight.values()) == 6
    assert sum("binding-duration-v1" in tables for tables in by_weight.values()) == 12


def test_recount_refuses_changed_eos_missing_draw_or_wrong_cell():
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer
    from tools.verify_origins import BASE, check

    path = BASE / "binding-step-v1"
    data = comparison_data(noomo_tokenizer())[1]
    runs = json.loads((path / "report.json").read_bytes())["runs"]
    logs = list(map(json.loads, (path / "trials.jsonl").read_bytes().splitlines()))
    check(runs, logs, data, legacy=False)
    with pytest.raises(ValueError, match="draw"):
        check(runs, logs[:-1], data, legacy=False)
    with pytest.raises(ValueError, match="draw"):
        check(runs, [logs[1], *logs[1:]], data, legacy=False)
    with pytest.raises(ValueError, match="cell"):
        check(runs, [dict(logs[0], learning_rate=10), *logs[1:]], data, legacy=False)
    with pytest.raises(ValueError, match="counts"):
        row = logs[0]
        bad = dict(row, sample=[[letter, 0] for letter, _ in row["sample"]])
        check(runs, [bad, *logs[1:]], data, legacy=False)


def test_memory_replay_compares_trials_as_well_as_totals(tmp_path):
    from tools.verify_origins import compare_memory

    (tmp_path / "toy-2026-12-26.json").write_text('{"totals":1,"ids":[2]}', encoding="utf8")
    compare_memory("toy", lambda: dict(totals=1, ids=[2]), tmp_path)
    with pytest.raises(ValueError, match="toy"):
        compare_memory("toy", lambda: dict(totals=1, ids=[3]), tmp_path)


def test_original_verdict_and_training_diagnostics_cannot_disagree_with_records():
    from tools.verify_origins import BASE, decisions

    for tag in ("routing", "cross", "step", "muon", "duration"):
        path = BASE / f"binding-{tag}-v1"
        report = json.loads((path / "report.json").read_bytes())
        logs = list(map(json.loads, (path / "trials.jsonl").read_bytes().splitlines()))
        decisions(tag, report, logs)
        key = "verdict" if tag == "routing" else "analysis"
        with pytest.raises(ValueError, match="decision"):
            decisions(tag, dict(report, **{key: {}}), logs)
        if tag == "duration":
            report["runs"][0]["analysis"]["passed"] = not report["runs"][0]["analysis"]["passed"]
            with pytest.raises(ValueError, match="duration"):
                decisions(tag, report, logs)
