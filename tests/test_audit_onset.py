"""Audit the frozen first-entry replay without external checkpoints."""
import copy
import json

import pytest
import torch


def test_onset_summary_separates_shared_inputs_draws_and_future_answers():
    from diffusion.observation import Pair
    from diffusion.onset import entry, Readout
    from tools.audit_onset import summarize

    cases = []
    for a, b, draw, shared in [(3., 1., 5, True), (3., 1., 6, True),
                               (3., -1., 5, True), (0., -1., 5, True), (-1., 1., 5, False)]:
        path = [[[2, 1], [2, 1]], [[3, 1], [3, 1 if shared else 2]],
                [[draw, 1], [draw, 1]]] + [[[5, 1], [6, 1]]]*6
        case = entry(path, Pair(0, 1, 5, 6, 5), 1)
        for state in case["steps"]:
            state[3] = Readout(a, 5, .7, .1, .1, 3, .4, .1, 1e-8, 1e-7, 1., 1e-8, 1e-7)
            state[4] = Readout(b, 5, .4, .3, .1, 3, .2, .3, 2e-8, 2e-7, 1., 2e-8, 2e-7)
        cases.append(case)
    # A deliberately asymmetric selection catches an exchange of the two counts.
    first = summarize([dict(cases=cases[:1])])["entry_shared"]
    assert first["common_draw"] == dict(favored=1, other=0, neither=0)
    data = json.loads(json.dumps([dict(cases=cases)]))
    out = summarize(data)
    assert out["pairs"] == out["exact"] == 5
    assert out["by_step"] == [0, 5, 0, 0, 0, 0, 0, 0]
    assert out["outcomes"]["same"] == dict(n=5, shared=4, exact=5, follow=5, retained=0)
    assert out["risk_shared"]["n"] == 9 and out["risk_apart"]["n"] == 1
    assert out["entry_apart"]["rank"]["reversed"] == 1
    shared = out["entry_shared"]
    assert shared["n"] == 4
    assert shared["rank"] == dict(same=2, correct=1, reversed=0, tie=1)
    assert shared["common_draw"] == dict(favored=1, other=1, neither=2)
    assert shared["abs_B"] == 1.375 and shared["abs_D"] == 1.125
    assert shared["independent"] == pytest.approx(.12)
    assert shared["lower"] == 0 and shared["upper"] == .3
    assert shared["changed"] == 8 and shared["mass_q"] == .5
    assert shared["log_error"] == 2e-7


def test_no_hit_contributes_all_eight_inputs_and_no_entry():
    from diffusion.observation import Pair
    from diffusion.onset import entry, Readout
    from tools.audit_onset import summarize

    case = entry([[[2, 1], [2, 1]]]*9, Pair(0, 1, 5, 6, 5), 1)
    for step in case["steps"]:
        step[3] = step[4] = Readout(0., 2, .2, .2, .3, 2, .1, .1, 0., 0., 1., 0., 0.)
    out = summarize([dict(cases=[case])])
    assert out["outcomes"]["none"]["n"] == 1
    assert out["entry_shared"] == out["risk_apart"] == dict(n=0)
    assert out["risk_shared"]["rank"]["tie"] == out["risk_shared"]["q_ties"] == 8
    assert out["by_step"] == [0]*8 and out["exact"] == 0


def test_onset_replays_every_transition_and_uses_original_slot(monkeypatch):
    from diffusion.binding_experiment import decode
    from diffusion.observation import Pair
    from tools import audit_onset as audit
    from tools.audit_observation import replay
    from types import SimpleNamespace

    class Toy(torch.nn.Module):
        config = SimpleNamespace(block_size=5, eos_token_id=1)
        allowed_tokens = torch.tensor([False]+[True]*20)

        def forward(self, tokens, attention_mask, logits_to_keep):
            values = torch.zeros(len(tokens), 2, 21)
            values[:, 0, 5] = tokens[:, 0].float()
            values[:, 0, 6] = 2.
            values[:, 1, 1] = 5.
            values[:, :, 0] = 9.
            return SimpleNamespace(logits=values)

    model = Toy().eval()
    prefix = torch.arange(3, 9)[:, None]
    mask = torch.ones_like(prefix, dtype=torch.bool)
    seed = 101
    trace = decode(model, prefix, mask, seed=seed)
    ref = dict(trace, decode_seed=seed, first=[a for a, _ in trace["first"]])
    path = replay(model, prefix, mask, ref)
    pair = Pair(1, 4, 5, 6, 5)
    assert path[0][1][0] not in (5, 6)
    cases = audit.observe(model, prefix, mask, [pair], ref, path)
    first = cases[0]["steps"][0]
    assert first[:3] == [True, path[1][1][0], path[1][4][0]]
    assert (first[3].g, first[4].g) == (2., 5.)
    assert first[3].top == first[4].top == 5
    assert not model._forward_hooks
    for k in (0, 4, 8):
        wrong = copy.deepcopy(path)
        wrong[k][0][1] = 1 if wrong[k][0][1] != 1 else 2
        with pytest.raises(ValueError, match="path" if k == 0 else "recorded draw"):
            audit.observe(model, prefix, mask, [pair], ref, wrong)
        assert not model._forward_hooks
    with monkeypatch.context() as env:
        eq = torch.equal
        env.setattr(torch, "equal", lambda a, b: False if a.dtype == torch.uint8 and a is not b else eq(a, b))
        with pytest.raises(ValueError, match="generator state"):
            audit.observe(model, prefix, mask, [pair], ref, path)
    with monkeypatch.context() as env:
        env.setattr(audit, "replay", lambda *args: None)
        with pytest.raises(ValueError, match="path"):
            audit.observe(model, prefix, mask, [pair], ref, path)


def test_onset_requires_the_observation_archive(monkeypatch):
    from tools import audit_onset as audit

    models, trials = audit.reference()
    assert len(models) == 6 and len(trials) == 60
    with monkeypatch.context() as env:
        env.setattr(audit, "SOURCE_SHA256", "0"*64)
        with pytest.raises(ValueError, match="report"):
            audit.reference()
    with monkeypatch.context() as env:
        from pathlib import Path
        read = Path.read_bytes
        env.setattr(Path, "read_bytes", lambda p: b"[]" if p == audit.SOURCE/"trials.jsonl" else read(p))
        with pytest.raises(ValueError, match="trials"):
            audit.reference()
