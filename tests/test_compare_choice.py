import math

import pytest


def test_choice_separates_reduced_bias_from_switching():
    from tools.compare_choice import decompose

    tied = decompose([[0, 1, 0., 0.]])
    assert tied == pytest.approx(dict(R=math.log(2), at_zero_B=math.log(2), excess=0., worst=0.))
    # A fixed preference costs more than a tie while D is still zero.
    wrong = decompose([[0, 1, -2., 2.]])
    assert wrong["at_zero_B"] == tied["R"] < wrong["R"]
    assert wrong["worst"] == -2.
    pairs = [[0, 1, -1., 3.], [2, 3, 3., 3.]]
    actual = decompose(pairs)
    r = (math.log(1+math.exp(1)) + 3*math.log(1+math.exp(-3))) / 4
    zero = (math.log(1+math.exp(-1)) + math.log(1+math.exp(-3))) / 2
    assert actual == pytest.approx(dict(R=r, at_zero_B=zero, excess=r-zero, worst=1.))
    extreme = decompose([[0, 1, 1000., -1000.]])
    assert extreme["R"] == 500. and extreme["worst"] == -1000.
    with pytest.raises(ValueError):
        decompose([[0, 1, math.nan, 1.]])


def test_choice_replay_checks_inputs_predictions_and_margins():
    from tools.compare_choice import check_model, check_trace

    base = dict(checkpoint="old", initial_sha256="same", inputs_sha256="inputs", weights_sha256="old-hash",
                rng_sha256="rng", schedule_sha256="schedule")
    new = dict(base, checkpoint="new", weights_sha256="other-hash")
    check_model(base, base, 0)
    check_model(base, new, 1)
    for key in base:
        with pytest.raises(ValueError):
            check_model(base, {**base, key: "different"}, 0)
        with pytest.raises(ValueError):
            check_model(base, {**new, key: base[key] if new[key] != base[key] else "different"}, 1)

    old = dict(noise=[[2, 1]], first=[1, 4], sample=[[1, 2], [4, 2]], margins=[[0, 1, 1., 2.]], decode_seed=101)
    check_trace(old, old, 0)
    check_trace(old, dict(old, first=[3, 3]), 1)
    for key in old:
        with pytest.raises(ValueError):
            check_trace(old, {**old, key: []}, 0)
    for key in ("noise", "decode_seed"):
        with pytest.raises(ValueError):
            check_trace(old, {**old, key: []}, 1)


def test_choice_reference_binds_the_report_schedule_and_token_archive(monkeypatch, tmp_path):
    from tools import compare_choice as experiment

    runs, traces = experiment.reference()
    assert set(runs) == {17, 23, 42}
    assert set(traces) == {(s, name, d) for s in runs for name in ("common", "held") for d in range(101, 106)}
    with monkeypatch.context() as env:
        env.setattr(experiment, "REPORT_SHA256", "0"*64)
        with pytest.raises(ValueError, match="reference report"):
            experiment.reference()
    with monkeypatch.context() as env:
        env.setattr(experiment, "manifest", lambda: {})
        with pytest.raises(ValueError, match="reference predictions"):
            experiment.reference()
    (tmp_path / "report.json").write_bytes((experiment.REFERENCE / "report.json").read_bytes())
    (tmp_path / "trials.jsonl").write_bytes(b"{}\n")
    monkeypatch.setattr(experiment, "REFERENCE", tmp_path)
    with pytest.raises(ValueError, match="reference predictions"):
        experiment.reference()
