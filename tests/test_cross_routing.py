"""Checks for the preregistered 3 by 3 comparison (ADR-0023)."""
from copy import deepcopy
from itertools import product

import pytest


SEEDS = (17, 23, 42)


def test_orthogonal_components_for_pure_and_mixed_tables():
    from tools.cross_routing import decompose

    flat = decompose([[9]*3]*3, 90)
    assert flat["mean"] == pytest.approx(.1)
    assert flat["ss"] == [0, 0, 0] and flat["shares"] is None
    rows = [[18]*3, [9]*3, [-9]*3]
    for grid, expected in [(rows, [1, 0, 0]), (list(zip(*rows)), [0, 1, 0]),
                           ([[9, -9, 0], [-9, 9, 0], [0]*3], [0, 0, 1])]:
        assert decompose(grid, 90)["shares"] == pytest.approx(expected)
    mixed = decompose([[9, 0, 0], [0]*3, [0]*3], 90)
    assert mixed["mean"] == pytest.approx(1/90)
    assert mixed["rows"] == mixed["columns"] == pytest.approx([2/90, -1/90, -1/90])
    assert mixed["ss"] == pytest.approx([18/8100, 18/8100, 36/8100])
    assert mixed["shares"] == pytest.approx([.25, .25, .5])
    assert mixed["residual"][0] == pytest.approx([4/90, -2/90, -2/90])
    assert mixed["rms"] == pytest.approx(2/90)
    for grid in [rows[:-1], [[1, 2]]*3, [[91]*3]*3]:
        with pytest.raises(ValueError):
            decompose(grid, 90)


def test_new_cells_are_paired_by_both_seeds_and_checked_individually():
    from tools.cross_routing import analyze

    runs = []
    for i, j in product(SEEDS, SEEDS):
        for name in ("ce", "ce_route"):
            counts = {s: {"counts": dict(four=n//10 if name == "ce_route" else 0, four_n=n,
                                        single_n=180, single=176)}
                      for s, n in [("common", 90), ("held", 270)]}
            runs.append(dict(seed=i, noise_seed=j, method=name, summary=counts))
    assert analyze(runs)["new"] == {"primary": 6, "magnitude": 6}
    runs[1]["summary"]["common"]["counts"]["four"] = 0   # 17/17 already known
    runs[3]["summary"]["held"]["counts"]["four"] = 26    # 17/23 misses 10%
    runs[7]["summary"]["held"]["counts"]["single"] = 175  # 23/17 loses a single
    runs[11]["summary"]["common"]["counts"]["four"] = 0  # 23/42 fails common
    runs[12]["summary"]["held"]["counts"]["four"] = 28   # 42/17 loses a group
    result = analyze(runs[::-1])
    assert result["new"] == {"primary": 3, "magnitude": 2}
    assert result["held"]["delta"] == [[27, 26, 27], [27, 27, 27], [-1, 27, 27]]
    assert result["common"]["delta"] == [[0, 9, 9], [9, 9, 0], [9, 9, 9]]
    assert result["cells"][0][1] == {"primary": True, "magnitude": False}
    for bad in (runs[:-1], runs + runs[:1], runs[:-1] + runs[:1]):
        with pytest.raises(ValueError):
            analyze(bad)
    runs[-1]["summary"]["common"]["counts"]["four_n"] = 89
    with pytest.raises(ValueError):
        analyze(runs)


def test_cross_matches_row_column_and_the_full_diagonal():
    from tools.cross_routing import check_training, check_replay

    row = dict(initial_sha256="a", inputs_sha256="u", rng_sha256="r", schedule_sha256="s",
               weights_sha256="first", checkpoint="row.pt", summary={"mass": .2})
    col = dict(row, initial_sha256="b", inputs_sha256="v", rng_sha256="q",
               weights_sha256="second", checkpoint="col.pt")
    info = dict(row, inputs_sha256="v", rng_sha256="q", weights_sha256="new", checkpoint="cross.pt")
    del info["summary"]
    check_training(info, row, col, False)
    for field in ("initial_sha256", "inputs_sha256", "rng_sha256", "schedule_sha256"):
        with pytest.raises(ValueError):
            check_training(dict(info, **{field: "wrong"}), row, col, False)
    diag = {k: row[k] for k in info}
    check_training(diag, row, row, True)
    with pytest.raises(ValueError):
        check_training(dict(diag, weights_sha256="x"), row, row, True)
    trace = [dict(noise=[[1, 2]], hidden_sample=[[4, 5]], attention=[[.2, .6]])]
    check_replay(row, trace, row, trace, True)
    different = deepcopy(trace)
    different[0]["attention"][0].reverse()
    check_replay(col, different, row, trace, False)
    with pytest.raises(ValueError):
        check_replay(row, different, row, trace, True)
    with pytest.raises(ValueError):
        check_replay(col, trace, row, trace, True)
    different[0]["noise"][0].reverse()
    with pytest.raises(ValueError):
        check_replay(col, different, row, trace, False)
    with pytest.raises(ValueError):
        check_replay(col, [], row, trace, False)


def test_pinned_routing_archive_and_corruption_guard(tmp_path, monkeypatch):
    from tools import cross_routing as cross

    models, traces = cross.reference()
    assert len(models) == len(traces) == 6
    assert len(traces["ce_route", 17]) == 10
    assert models["ce_route", 17]["summary"]["held"]["counts"]["four"] == 263
    for name in ("report.json", "trials.jsonl"):
        (tmp_path/name).write_bytes((cross.SOURCE/name).read_bytes())
    monkeypatch.setattr(cross, "SOURCE", tmp_path)
    for name in ("report.json", "trials.jsonl"):
        raw = (tmp_path/name).read_bytes()
        # Valid JSON in both formats. Only the digest should reject the extra space.
        (tmp_path/name).write_bytes(b" " + raw)
        message = "Unexpected report" if name == "report.json" else "Different trials"
        with pytest.raises(ValueError, match=message):
            cross.reference()
        (tmp_path/name).write_bytes(raw)


def test_compare_preserves_cell_identity_through_the_trace(monkeypatch):
    from tools import cross_routing as cross

    models, traces = cross.reference()
    for noise in (17, 23):
        calls = []

        def load(tok, blocks, arm, **kwargs):
            i, j, weight = kwargs["seed"], kwargs["noise_seed"], kwargs["route_weight"]
            calls.append((i, j, weight, arm, kwargs["loss"], kwargs["directory"], kwargs["train_missing"]))
            label = ("ce", "ce_route")[weight]
            base = models[label, i]
            fields = ("initial_sha256", "weights_sha256", "schedule_sha256", "checkpoint")
            info = {key: base[key] for key in fields}
            info.update({key: models[label, j][key] for key in ("inputs_sha256", "rng_sha256")})
            if i != j:
                info.update(checkpoint=f"new-{weight}.pt", weights_sha256=f"digest-{weight}")
            return (label, info["weights_sha256"]), info

        def measure(model, allowed, evaluation, method, seed):
            assert method == model[0] and seed == 17
            return models[method, seed]["summary"], deepcopy(traces[method, seed])

        monkeypatch.setattr(cross, "fit", load)
        monkeypatch.setattr(cross, "measure", measure)
        monkeypatch.setattr(cross, "weight_digest", lambda model: model[1])
        runs, records = cross.compare((17, noise))
        directory = cross.DIRECTORY if noise == 17 else cross.CROSSED
        assert calls == [(17, noise, w, "varied", "ce", directory, False) for w in (0, 1)]
        assert [(r["seed"], r["noise_seed"], r["method"], r["weight"]) for r in runs] == [
            (17, noise, "ce", 0), (17, noise, "ce_route", 1)]
        assert records == [dict(t, noise_seed=noise) for m in ("ce", "ce_route") for t in traces[m, 17]]
