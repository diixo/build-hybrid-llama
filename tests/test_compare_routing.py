"""Acceptance uses complete replies, never the supervised head's prediction."""
from copy import deepcopy

import pytest
import torch

from diffusion.binding import contrasts
from diffusion.binding_control import comparison_data
from diffusion.real import _build
from diffusion.sft import noomo_tokenizer, support


def test_pair_switch_requires_both_questions_and_four_requires_both_orders():
    from tools.compare_routing import diagnostics

    rows, group = comparison_data(noomo_tokenizer())[1]["held"]
    expected = group.batch.tokens[:, -2:].tolist()
    weights = [[0., 0.] if len(r.order) == 1 else
               ([.5, .25] if r.query == r.order[0] else [.25, .5]) for r in rows]
    outcome = diagnostics(rows, weights, expected, expected)
    assert outcome["routes"] == outcome["pairs"] == 108
    assert outcome["mass"] == pytest.approx(.75)
    assert outcome["four"] == 54 and sum(outcome["families"].values()) == 54
    assert set(outcome["families"].values()) == {18}
    assert len(outcome["combinations"]) == 9 and set(outcome["combinations"].values()) == {6}
    i, j = contrasts(rows)["key"][0]
    weights[i] = [.000019, 0.]
    weights[j] = [0., .99]
    altered = deepcopy(expected)
    altered[j][1] += 1
    changed = diagnostics(rows, weights, expected, altered)
    assert changed["routes"] == 107 and changed["four"] == 53
    assert sum(changed["families"].values()) == sum(changed["combinations"].values()) == 53
    weights[i] = [.2, .6]
    assert diagnostics(rows, weights, expected, expected)["routes"] == 107
    weights[i] = [.75, .75]
    with pytest.raises(ValueError):
        diagnostics(rows, weights, expected, expected)


def test_hidden_control_rejects_changed_noise_or_dependence_on_question():
    from tools.compare_routing import check_hidden

    rows, group = comparison_data(noomo_tokenizer())[1]["common"]
    noise = [[1, 2], [3, 4], [5, 6]]
    hidden = dict(first=[[7, 8] for r in rows], sample=[[7, 8] for r in rows], noise=noise)
    check_hidden(rows, noise, hidden)
    for field in ("first", "sample", "noise"):
        bad = deepcopy(hidden)
        idx = contrasts(rows)["key"][-1][1] if field != "noise" else 0
        bad[field][idx][1] += 1
        with pytest.raises(ValueError):
            check_hidden(rows, noise, bad)
    hidden["sample"] = group.batch.tokens[:, -2:].tolist()
    with pytest.raises(ValueError):
        check_hidden(rows, noise, hidden)


def test_gate_checks_every_split_and_seed_without_rounding():
    from tools.compare_routing import verdict

    runs = []
    for seed in (17, 23, 42):
        for method in ("ce", "ce_route"):
            record = {split: {"counts": dict(four=n//10 if method == "ce_route" else 0,
                                            four_n=n, single_n=180, single=173)}
                      for split, n in [("held", 270), ("common", 90)]}
            runs.append(dict(seed=seed, method=method, summary=record))
    assert verdict(runs) == dict(primary=True, magnitude=True)
    x = runs[-1]["summary"]["common"]["counts"]
    x["four"] -= 1
    assert verdict(runs) == dict(primary=True, magnitude=False)
    x["four"] = 0
    assert verdict(runs) == dict(primary=False, magnitude=False)
    x["four"] = 90
    runs[1]["summary"]["held"]["counts"]["single"] -= 1
    assert verdict(runs) == dict(primary=False, magnitude=False)
    with pytest.raises(ValueError):
        verdict(runs[:-1])
    with pytest.raises(ValueError):
        verdict(runs + runs[:1])


def test_native_prediction_and_hidden_sampler_on_untrained_cpu(monkeypatch):
    from tools.compare_routing import audit_trial, letter_weights

    tok = noomo_tokenizer()
    allowed = support(tok)
    model = _build("uniform_diffusion", tok, allowed, 17).eval().requires_grad_(False)
    rows, group = comparison_data(tok)[1]["common"]
    from diffusion.binding_experiment import decode
    seen = []

    def observe_control(net, tokens, mask, *, seed):
        seen.append((net, tokens.clone(), mask.clone(), seed))
        return decode(net, tokens, mask, seed=seed)

    monkeypatch.setattr("tools.compare_routing.decode", observe_control)
    expected_mask = group.batch.valid[:, :-2].clone()
    expected_mask[:, 15] = False
    trace, measured = audit_trial(model, allowed, rows, group, 101)
    (net, inputs, blocked, seed), = seen
    assert net is model and seed == 101
    assert torch.equal(inputs, group.batch.tokens[:, :-2])
    assert torch.equal(blocked, expected_mask)
    assert len(trace["attention"]) == len(rows)
    assert measured["counts"]["four_n"] == 18 and measured["attention"]["pairs"] == 36
    assert all(trace["hidden_sample"][a] == trace["hidden_sample"][b]
               for a, b in contrasts(rows)["key"])
    prefix, valid = group.batch.tokens[:, :-2], group.batch.valid[:, :-2]
    assert valid[:, 15].all()
    # Recover field weights from native SDPA using unit vectors in place of values.
    # The real call still returns the unmodified output to the following block.
    sdpa = torch.nn.functional.scaled_dot_product_attention
    taps = []

    def observe(q, k, v, **kwargs):
        basis = torch.zeros_like(v)
        basis[:, :, 4, 0] = basis[:, :, 8, 1] = 1
        taps.append(sdpa(q, k, basis, **kwargs)[:, 0, 18, :2])
        return sdpa(q, k, v, **kwargs)

    window = torch.tensor(trace["noise"])
    with monkeypatch.context() as local:
        local.setattr(torch.nn.functional, "scaled_dot_product_attention", observe)
        for part in (slice(0, 3), slice(-3, None)):
            taps.clear()
            inputs = torch.cat((prefix[part], window), dim=1)
            mask = torch.cat((valid[part], torch.ones_like(window, dtype=torch.bool)), dim=1)
            model(inputs, mask, logits_to_keep=2)
            torch.testing.assert_close(torch.tensor(trace["attention"][part]), taps[1],
                                       atol=1e-7, rtol=1e-6)
    wrong = deepcopy(trace)
    wrong["first"][-1] += 1
    with pytest.raises(ValueError, match="First prediction"):
        letter_weights(model, allowed, prefix, valid, wrong)
    wrong = deepcopy(trace)
    wrong["noise"][0][0] = prefix[-1, 4].item()
    with pytest.raises(ValueError, match="full-noise"):
        letter_weights(model, allowed, prefix, valid, wrong)
