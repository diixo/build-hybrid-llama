import math

import pytest
import torch


def test_readout_reconstructs_the_change_of_rms_scale():
    from diffusion.binding_readout import geometry

    # Inputs are raw post-block states, normalized states, output direction,
    # per-component changes (attn1, mlp1, attn2, mlp2), RMS weights and epsilon.
    h = torch.tensor([[1., 2.], [3., -1.]], dtype=torch.float64)
    gamma = torch.tensor([.5, 3.], dtype=torch.float64)
    direction = torch.tensor([2., -1.], dtype=torch.float64)
    parts = torch.tensor([[-1., 0.], [0., 1.], [-1., 1.], [0., 1.]], dtype=torch.float64)
    a, b = 1/math.sqrt(3.), 1/math.sqrt(5.5)
    u = torch.tensor([[.5*a, 6*a], [1.5*b, -3*b]], dtype=torch.float64)
    r = geometry(h, u, direction, parts, gamma, .5)
    assert r["D"] == pytest.approx((-5*a-6*b)/2)
    scale = (a+b)/2
    assert r["attention1"] == pytest.approx(-.5*scale)
    assert r["mlp2"] == pytest.approx(-1.5*scale)
    assert r["norm"] == pytest.approx((a-b)*.25)
    assert r["D"] == pytest.approx(sum(r[k] for k in ("attention1", "mlp1", "attention2", "mlp2", "norm")))
    assert r["D"] == pytest.approx(.5*math.sqrt(5)*math.dist(*u.tolist())*r["cosine"])
    same = geometry(h[:1].repeat(2, 1), u[:1].repeat(2, 1), direction, parts*0, gamma, .5)
    assert same["cosine"] is None and same["D"] == 0


def test_all_four_and_eight_require_every_question_and_eos():
    from diffusion.binding_control import schedules
    from diffusion.binding_readout import grade, interactions

    rows = schedules()[1]
    exact = [[ord(r.chat()["answer"]), 1] for r in rows]
    first = [v[0] for v in exact]
    trial = grade(rows, exact, first, exact)
    assert (trial["two"], trial["four"], trial["eight"]) == (36, 18, 9)
    bad = [x[:] for x in exact]
    bad[12][1] = 2
    trial = grade(rows, exact, first, bad)
    assert (trial["two"], trial["four"], trial["eight"]) == (35, 17, 8)
    assert trial["letter_four"] == 18 and trial["double"] == 71
    assert trial["two_given_copy"] == 35
    # A wrong EOS for the same assignment in the opposite order
    # still invalidates only one four-question group.
    bad[18][1] = 2
    trial = grade(rows, exact, first, bad)
    assert (trial["two"], trial["four"], trial["eight"]) == (34, 17, 8)
    bad[0] = [1]
    # A=G occurs in exactly two question pairs (both orders of A=G, B=H).
    assert grade(rows, exact, first, bad)["eligible"] == 34
    constant, responsive = {}, {}
    from diffusion.binding import contrasts

    for i, j in contrasts(rows)["key"]:
        plus = rows[i].chat()["answer"] < rows[j].chat()["answer"]
        constant[i, j] = dict(D=2. if plus else -2., both=plus)
        responsive[i, j] = dict(D=1., both=True)
    assert interactions(rows, constant) == [dict(J=0., Q=2., direction=False, strict=False)] * 18
    assert interactions(rows, responsive) == [dict(J=1., Q=0., direction=True, strict=True)] * 18
    # One tied margin can coexist with a positive D in both assignments.
    responsive[next(iter(responsive))] = dict(D=2., both=False)
    mixed = interactions(rows, responsive)
    assert all(r["direction"] for r in mixed) and sum(r["strict"] for r in mixed) == 17
    ordered = {}
    for i, j in responsive:
        base = 10. if rows[i].order == rows[i].family else 20.
        delta = 1. if rows[i].chat()["answer"] < rows[j].chat()["answer"] else -1.
        ordered[i, j] = dict(D=base+delta, both=True)
    assert sorted((r["J"], r["Q"]) for r in interactions(rows, ordered)) == (
        [(10., 1.)] * 9 + [(20., 1.)] * 9)
    constant.pop(next(iter(constant)))
    with pytest.raises(ValueError):
        interactions(rows, constant)


@pytest.mark.parametrize("method", ["gptr", "ce"])
def test_readout_uses_the_generation_position_and_only_the_prefix(method):
    from diffusion.binding_control import comparison_data
    from diffusion.binding_readout import inspect_call
    from diffusion.real import _build
    from diffusion.sft import noomo_tokenizer, support

    tok = noomo_tokenizer()
    rows, group = comparison_data(tok)[1]["common"]
    allowed = support(tok)
    ar = method == "gptr"
    model = _build("gptr" if ar else "uniform_diffusion", tok, allowed, 17).eval()
    prefix, valid = group.batch.tokens[:, :-2], group.batch.valid[:, :-2]
    noise = None if ar else [[51, 52], [53, 54], [55, 56]]
    scores, states = inspect_call(model, prefix, valid, rows, noise)
    inputs = prefix if ar else torch.cat([prefix, torch.tensor(noise).repeat(len(rows)//3, 1)], dim=1)
    mask = valid if ar else group.batch.valid
    with torch.no_grad():
        gold = model(inputs, attention_mask=mask).logits[:, -1 if ar else -2]
        torch.testing.assert_close(scores[:, allowed], gold[:, allowed], atol=2e-6, rtol=1e-5)
        assert states["raw"].shape == (len(rows), 64)
        torch.testing.assert_close(states["normalized"], model.transformer.ln_f(states["raw"]))
    with pytest.raises(ValueError):
        inspect_call(model, prefix, valid, rows, [[51, 52]]*3 if ar else None)

    def leak(module, args, kwargs):
        kwargs["attention_mask"] = kwargs["attention_mask"].clone()
        kwargs["attention_mask"][:, 15] = True
        return args, kwargs

    with model.register_forward_pre_hook(leak, with_kwargs=True):
        with pytest.raises(ValueError, match="hidden"):
            inspect_call(model, prefix, valid, rows, noise)
    assert not model.transformer.ln_f._forward_hooks


@pytest.mark.parametrize("method", ["gptr", "ce"])
def test_generation_matches_native_samplers_and_projections(method):
    from diffusion.binding_control import comparison_data
    from diffusion.binding_experiment import decode
    from diffusion.real import _build, _greedy
    from diffusion.sft import noomo_tokenizer, support
    from tools.compare_binding import run_trial, summarize

    tok = noomo_tokenizer()
    rows, group = comparison_data(tok)[1]["common"]
    allowed = support(tok)
    ar = method == "gptr"
    model = _build("gptr" if ar else "uniform_diffusion", tok, allowed, 17).eval()
    batch = group.batch
    prefix, valid = batch.tokens[:, :-2], batch.valid[:, :-2]
    with torch.no_grad():
        model.transformer.ln_f.weight.copy_(torch.linspace(.4, 1.1, 64))
        if ar:
            baseline = _greedy(model, prefix, valid, allowed, 2).tolist()
        else:
            baseline = decode(model, prefix, valid, seed=101)["sample"]
    record, metrics = run_trial(model, allowed, rows, group, None if ar else 101)
    assert record["sample"] == baseline
    assert len(record["margins"]) == 36
    result = summarize([metrics])
    assert result["counts"]["four_n"] == 18
    assert result["defined_angles"] == 36
    assert result["max_error"] < 2e-5
    assert result["joint_strict"] <= result["joint_direction"] <= 18
    assert result["means"]["mass"] < .01
    with pytest.raises(ValueError):
        run_trial(model, allowed, rows, group, 101 if ar else None)
