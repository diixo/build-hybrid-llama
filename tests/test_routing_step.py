"""Verify the AdamW intervention independently of the outcome (ADR-0024)."""
import pytest
import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_schedule import fit
from diffusion.sft import noomo_tokenizer


def test_actual_adamw_step_and_checkpoint_identity(tmp_path, monkeypatch):
    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]
    settings = []
    step = torch.optim.AdamW.step

    def observe(opt, *args, **kwargs):
        group, = opt.param_groups
        settings.append(tuple(group[k] for k in ("lr", "betas", "eps", "weight_decay")))
        return step(opt, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", observe)
    opts = dict(seed=17, noise_seed=23, loss="ce", route_weight=1,
                directory=tmp_path, steps=2, train_missing=True)
    old = fit(tok, blocks, "varied", **opts)[1]
    assert fit(tok, blocks, "varied", learning_rate=.001, **opts)[1] == old
    low = fit(tok, blocks, "varied", learning_rate=.0003, **opts)[1]
    assert fit(tok, blocks, "varied", learning_rate=.0003, **opts)[1] == low
    assert settings == [(lr, (.9, .999), 1e-8, 0.) for lr in (.001, .0003) for _ in range(2)]
    for k in ("initial_sha256", "inputs_sha256", "rng_sha256", "schedule_sha256"):
        assert low[k] == old[k]
    for k in ("checkpoint", "weights_sha256"):
        assert low[k] != old[k]
    assert "learning_rate" not in torch.load(tmp_path/old["checkpoint"], weights_only=True)["setup"]
    path = tmp_path/low["checkpoint"]
    state = torch.load(path, weights_only=True)
    assert state["setup"]["learning_rate"] == .0003
    state["setup"]["learning_rate"] = .001
    torch.save(state, path)
    with pytest.raises(ValueError, match="schedule"):
        fit(tok, blocks, "varied", learning_rate=.0003, **opts)
    for lr, weight in ((.0003, 0), (.0004, 1), (float("nan"), 1)):
        with pytest.raises(ValueError):
            fit(tok, blocks, "varied", learning_rate=lr, **dict(opts, route_weight=weight))


def test_step_check_needs_all_three_pairs_and_both_splits():
    from tools.compare_step import PAIRS, analyze

    assert PAIRS == ((17, 23), (23, 42), (42, 17))
    runs = []
    for index, (i, j) in enumerate(PAIRS):
        for lr in (.001, .0003):
            summary = {s: {"counts": dict(four=score if lr == .0003 else 9,
                                          four_n=n, single=172, single_n=180)}
                       for s, n, score in (("common", 90, 10), ("held", 270, 11 + index))}
            runs.append(dict(seed=i, noise_seed=j, learning_rate=lr, summary=summary))
    assert analyze(runs[::-1]) == dict(held_delta=[2, 3, 4], lower=True, original=False)
    runs[3]["summary"]["common"]["counts"]["single"] -= 1
    assert not analyze(runs)["lower"]
    for record in runs:
        record["learning_rate"] = .001 if record["learning_rate"] == .0003 else .0003
    assert not analyze(runs)["original"]
    runs[3]["summary"]["common"]["counts"]["single"] += 1
    assert analyze(runs) == dict(held_delta=[-2, -3, -4], lower=False, original=True)
    for bad in (runs[:-1], runs + runs[:1], runs[:-1] + runs[:1]):
        with pytest.raises(ValueError):
            analyze(bad)


def test_both_learning_rates_reach_the_right_model_and_records(monkeypatch):
    from tools import compare_step as tool

    models, traces = tool.reference()
    calls = []
    method = "ce_route"

    def load(tok, blocks, arm, **kwargs):
        rate = kwargs["learning_rate"]
        assert arm == "varied" and kwargs["loss"] == "ce" and kwargs["route_weight"] == 1
        assert (kwargs["seed"], kwargs["noise_seed"]) == (42, 17)
        calls.append((rate, kwargs["directory"], kwargs["train_missing"]))
        fields = {key: models[method, 42][key] for key in ("initial_sha256", "schedule_sha256")}
        fields.update({key: models[method, 17][key] for key in ("inputs_sha256", "rng_sha256")})
        return str(rate), dict(fields, weights_sha256=str(rate), checkpoint=f"{rate}.pt")

    def measure(model, allowed, evaluation, label, seed):
        assert (label, seed) == (method, 42)
        assert model == str(calls[-1][0])
        return models[method, 42]["summary"], traces[method, 42]

    monkeypatch.setattr(tool, "fit", load)
    monkeypatch.setattr(tool, "measure", measure)
    monkeypatch.setattr(tool, "weight_digest", str)
    runs, records = tool.compare((42, 17))
    assert calls == [(.001, tool.CROSSED, False), (.0003, tool.DIRECTORY, False)]
    assert [(r["seed"], r["noise_seed"], r["learning_rate"], r["weights_sha256"])
            for r in runs] == [(42, 17, rate, str(rate)) for rate in (.001, .0003)]
    assert records == [dict(t, noise_seed=17, learning_rate=rate)
                       for rate in (.001, .0003) for t in traces[method, 42]]
