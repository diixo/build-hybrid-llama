"""Acceptance and prospective forecasts fixed before measuring the extended runs."""
from copy import deepcopy

import pytest


def series(reached=(), flags=()):
    from tools.compare_duration import POINTS, WINDOWS
    points = [dict(step=t, four=9 if t in reached else 8, routes=162 if t >= 858 else 161)
              for t in POINTS]
    windows = [dict(end=t, delta_k=.013 if t in flags else .012) for t in WINDOWS]
    return points, windows


def test_first_crossing_retention_and_next_probe_use_only_strictly_prior_signal():
    from tools.compare_duration import analyze
    a = analyze(*series([738, 996], [360, 618, 738]), 243)
    assert a["common"] == dict(first=738, retained=True, continuous=False)
    assert a["routes"] == dict(first=858, retained=True, continuous=True)
    assert not a["passed"] and a["early_signal"]
    assert [(row["end"], row["next"], row["signal"], row["hit"]) for row in a["forecasts"]] == [
        (120, 240, False, False), (240, 300, False, False), (360, 480, True, False),
        (480, 498, False, False), (618, 738, True, True)]
    b = analyze(*series([618], [618]), 244)
    assert b["passed"] and not b["early_signal"] and not b["common"]["retained"]
    assert b["forecasts"][-1]["end"] == 480
    c = analyze(*series([996], [978]), 270)
    assert c["forecasts"][-1] == dict(end=978, next=996, signal=True, hit=True)
    assert c["common"]["continuous"]
    d = analyze(*series(), 0)
    assert d["common"] == dict(first=None, retained=False, continuous=False)


def test_incomplete_or_misaligned_trajectory_rejected():
    from tools.compare_duration import analyze
    points, windows = series()
    for p, w, n in ((points[:-1], windows, 0), (points, windows[::-1], 5),
                    (points, windows, 271), (points, windows, -1)):
        with pytest.raises(ValueError):
            analyze(p, w, n)


def test_target_excludes_fresh_and_late_probes_exclude_previous_winners():
    from tools.compare_duration import ALL, analyze, verdict
    runs = []
    for i, (s, n) in enumerate(ALL):
        reached = [300, 498, 996] if i < 2 else [738, 996]
        metrics = analyze(*series(reached, [360, 618]), 270 if i < 6 or i >= 9 else 243)
        runs.append(dict(seed=s, noise_seed=n, analysis=metrics))
    v = verdict(runs)
    assert not v["goal_met"] and v["passed"] == 6 and v["fresh_passed"] == 3
    assert v["late"] == dict(reached=7, retained=7, continuous=0)
    assert v["late_forecast"] == dict(tp=7, fp=0, tn=0, fn=0)
    assert v["fresh_forecast"] == dict(tp=3, fp=3, tn=9, fn=0)
    assert v["fresh_endpoint"] == dict(tp=3, fp=0, tn=0, fn=0)
    more = deepcopy(runs)
    more[6]["analysis"]["passed"] = True
    assert verdict(more)["goal_met"]
    with pytest.raises(ValueError):
        verdict(runs[:-1]+runs[:1])
    with pytest.raises(ValueError):
        verdict(runs[:-1])


def test_require_identical_decoding_budget_and_initial_noise():
    from tools.compare_duration import check_draws, reference_draws
    old = reference_draws()
    assert len(old) == 10
    matching = [dict(method="ce_route", seed=59, split=s, decode_seed=d, noise=v)
                for (s, d), v in old.items()]
    check_draws(matching, 59)
    for field, value in (("noise", []), ("seed", 17), ("split", "other"),
                         ("method", "ce"), ("decode_seed", 42)):
        with pytest.raises(ValueError):
            check_draws([{**matching[0], field: value}, *matching[1:]], 59)
    with pytest.raises(ValueError):
        check_draws(matching+matching[:1], 59)
