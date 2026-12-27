"""S06 learning curves, without selecting on held (ADR-0025)."""
from math import log

import pytest
import torch


def test_observed_replay_is_fresh_and_has_identical_inputs_and_weights(tmp_path):
    from diffusion.binding_control import comparison_data
    from diffusion.binding_schedule import fit
    from diffusion.sft import noomo_tokenizer

    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]
    opts = dict(seed=17, noise_seed=23, loss="ce", train_missing=True, route_weight=1, steps=6)
    expected = fit(tok, blocks, "varied", directory=tmp_path/"plain", **opts)[1]
    points = []

    def record(step, model, norm):
        assert model.training
        if step:
            assert norm > 0 and model.transformer.h[1].attn.c_attn.weight.grad is not None
        points.append(step)

    actual = fit(tok, blocks, "varied", directory=tmp_path, observer=record, **opts)[1]
    assert points == list(range(7))
    assert actual == expected
    with pytest.raises(ValueError, match="fresh"):
        fit(tok, blocks, "varied", directory=tmp_path, observer=record, **opts)


def test_route_ce_excludes_singles_and_respects_field_and_vocabulary():
    from tools.trace_routing import losses
    allowed = torch.tensor([True, True, False])
    logits = torch.tensor([[[log(3), 0., 20.], [0., 0., 20.]]]*3)
    scores = torch.tensor([[100., -100.], [log(3), 0.], [0., log(3)]])
    labels = torch.tensor([-1, 0, 1])
    targets = torch.tensor([[1, 0], [0, 1], [0, 1]])
    letter, eos, route = losses(logits, scores, allowed, labels, targets)
    assert [letter, eos, route] == pytest.approx([log(4/3), log(2), log(4/3)])
    # Different errors on the two questions must both contribute.
    targets[2, 0] = 1
    scores[2] = torch.tensor([log(3), 0.])
    logits[2, 1, 1] = log(3)
    both = (log(4/3) + log(4))/2
    assert losses(logits, scores, allowed, labels, targets) == pytest.approx(
        [both, (log(2)+log(4/3))/2, both])


def test_copy_uses_the_same_position_in_both_questions_and_requires_eos():
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer
    from tools.trace_routing import copies
    rows, group = comparison_data(noomo_tokenizer())[1]["common"]
    tokens = group.batch.tokens
    for slot, counts in [(4, (36, 0)), (8, (0, 36))]:
        sample = tokens[:, [slot, -1]].tolist()
        assert copies(rows, tokens, sample) == counts
        sample[next(i for i, r in enumerate(rows) if len(r.order) == 2)][1] = -1
        assert sum(copies(rows, tokens, sample)) == 35


def test_trajectory_onsets_do_not_use_peak_as_final_or_accept_missing_steps():
    from tools.trace_routing import POINTS, analyze
    assert POINTS == (6, 60, 120, 180, 240, 300, 360, 390, 420, 450, 468, 480, 492, 498)
    data = [dict(step=s, four=9 if s == 60 else 8, routes=162 if s == 498 else 161)
            for s in POINTS]
    assert analyze(data) == {"four": dict(first=60, final=8, lost=True),
                             "routes": dict(first=498, final=162, lost=False)}
    for bad in [data[1:], data[::-1], data + data[-1:]]:
        with pytest.raises(ValueError):
            analyze(bad)
    data[1]["four"] = 0
    assert analyze(data)["four"] == dict(first=None, final=8, lost=False)


def test_wrong_final_or_training_replay_is_not_reportable():
    from tools.trace_routing import archive, validate
    old, records = archive()[(23, 42)]
    fields = {k: old[k] for k in ("initial_sha256", "inputs_sha256", "weights_sha256",
                                  "rng_sha256", "schedule_sha256", "checkpoint")}
    final = old["summary"]["common"]
    validate(old, records, fields, final, records)
    for key in fields:
        with pytest.raises(ValueError):
            validate(old, records, {**fields, key: "bad"}, final, records)
    for changed, raw in [({**final, "mass": 0}, records), (final, records[:-1]),
                         (final, [{**records[0], "sample": []}, *records[1:]])]:
        with pytest.raises(ValueError):
            validate(old, records, fields, changed, raw)


def test_constant_value_requires_both_assignments_and_both_orders():
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer
    from tools.trace_routing import constant
    rows, group = comparison_data(noomo_tokenizer())[1]["common"]
    tokens = group.batch.tokens
    same = [[min(t[4], t[8]), t[-1]] for t in tokens.tolist()]
    assert constant(rows, tokens[:, -2:].tolist(), same) == 9
    assert constant(rows, tokens[:, -2:].tolist(), tokens[:, [4, -1]].tolist()) == 0
    same[next(i for i, r in enumerate(rows) if len(r.order) == 2)][1] = -1
    assert constant(rows, tokens[:, -2:].tolist(), same) == 8
    assert constant(rows, tokens[:, -2:].tolist(), [[0, 0]] * len(rows)) == 0


def test_live_probe_replays_native_windows_without_touching_training_rng():
    from diffusion.binding_control import comparison_data
    from diffusion.real import _build
    from diffusion.sft import noomo_tokenizer, support
    from tools.trace_routing import archive, probe

    torch.set_num_threads(1)
    tok = noomo_tokenizer()
    allowed = support(tok)
    model = _build("uniform_diffusion", tok, allowed, 17).eval()
    common = comparison_data(tok)[1]["common"]
    noise = [r["noise"] for r in archive()[17, 17][1]]
    before = torch.get_rng_state()
    metrics, summary, records = probe(model, common, allowed, noise)
    assert torch.equal(before, torch.get_rng_state())
    assert metrics["four"] == summary["counts"]["four"]
    assert metrics["routes"] == summary["routes"]
    assert [r["noise"] for r in records] == noise
    assert len(records[0]["sample"]) == len(records[0]["first"]) == 108
    assert all(isinstance(x, int) for x in records[0]["first"])
    assert min(metrics[k] for k in ("letter_ce", "eos_ce", "field_ce")) > 0


def test_monitor_measures_selected_qk_gradient_and_real_step_over_six_updates(monkeypatch):
    from tools import trace_routing as tool
    from diffusion.real import _build
    from diffusion.sft import noomo_tokenizer, support

    tok = noomo_tokenizer()
    model = _build("uniform_diffusion", tok, support(tok), 17).train()
    w = model.transformer.h[1].attn.c_attn.weight
    monitor = tool.Monitor("common", None, [{"noise": "fixed"}])

    def probe(m, common, allowed, noise):
        assert m is model and not m.training and common == "common" and noise == ["fixed"]
        return {"four": 3}, {}, []

    monkeypatch.setattr(tool, "probe", probe)
    with torch.no_grad():
        w.zero_()
        monitor(0, model, None)
        for step in range(1, 7):
            w.grad = torch.full_like(w, 100.)
            for row, gradient, change in [(0, step, -2*step), (64, 4*step, 3)]:
                w.grad[row:row+32].zero_()
                w.grad[row, 0] = gradient
                w[row, 0] += change
            w[32, 0] += 50
            w[128, 1] += 20
            monitor(step, model, 50+step)
    assert model.training and monitor.points == [dict(step=6, four=3)]
    assert monitor.cycles == [dict(step=6, peak=56, grad=53.5, grad_q=3.5, grad_k=14.,
                                   delta_q=7., delta_k=3.)]
