"""Replay, readout position, full vocabulary and paired aggregation."""
import copy
import math

import pytest
import torch


def test_observation_replay_uses_native_windows_and_keeps_eos_controls_unique():
    from diffusion.binding_control import comparison_data
    from diffusion.binding_experiment import decode
    from diffusion.binding_schedule import group
    from diffusion.real import _build
    from diffusion.sft import noomo_tokenizer, support
    from tools.audit_observation import measure, summarize

    tok = noomo_tokenizer()
    allowed = support(tok)
    model = _build("uniform_diffusion", tok, allowed, 17).eval().requires_grad_(False)
    rows = comparison_data(tok)[1]["common"][0][:36]
    batch = group(rows, "test", tok).batch
    tokens, mask = batch.tokens[:, :-2], batch.valid[:, :-2]
    from diffusion.binding import contrasts

    trials = []
    for seed in (101, 102):
        native = decode(model, tokens, mask, seed=seed)
        noise = torch.tensor(native["noise"]).repeat(12, 1)
        with torch.no_grad():
            logits = model(torch.cat([tokens, noise], 1), batch.valid, logits_to_keep=2).logits[:, 0]
        margins = []
        for i, j in contrasts(rows)["key"]:
            x, y = batch.tokens[i, -2], batch.tokens[j, -2]
            margins.append([i, j, float(logits[i, x].double()-logits[i, y]),
                            float(logits[j, y].double()-logits[j, x])])
        archive = dict(seed=17, method="ce", split="common", decode_seed=seed, noise=native["noise"],
                       first=[a for a, _ in native["first"]], sample=native["sample"], margins=margins)
        trial = measure(tok, model, rows, batch, archive)
        trials.append(trial)
        assert trial["path"][0] == noise.tolist() and trial["path"][-1] == native["sample"]
        assert len(trial["path"]) == 9
        assert set(trial["cases"][0]["scores"]) == (
            {"nn", "ne", "ln", "hn", "le", "he"} if seed == 101 else {"nn", "ne", "ln", "hn"})
        assert len(trial["cases"]) == 12
        for case in trial["cases"]:
            i, j, x, y, low = case["pair"]
            assert int(batch.tokens[i, -2]) == x and int(batch.tokens[j, -2]) == y
            m, n, a, b, mass = case["scores"]["nn"]
            assert (a, b) == (archive["first"][i], archive["first"][j])
            prob = logits[[i, j]].double().masked_fill(~allowed, -torch.inf).softmax(-1)
            assert mass == pytest.approx(prob[:, [x, y]].sum().item()/2, rel=1e-5)
    assert not model._forward_hooks
    record = summarize(trials)
    assert record["cells"]["nn"]["n"] == 24 and record["cells"]["he"]["n"] == 12
    assert record["cells"]["he"]["four_n"] == 6 and record["cells"]["he"]["eight_n"] == 3
    assert record["effects"]["noise"]["n"] == 24 and record["effects"]["eos"]["n"] == 12
    assert record["eos_change"]["low"]["n"] == 24
    assert record["natural"]["pairs"] == 24
    bad = copy.deepcopy(archive)
    bad["sample"][0][1] += 1
    with pytest.raises(ValueError, match="archive"):
        measure(tok, model, rows, batch, bad)
    assert not model._forward_hooks
    bad = copy.deepcopy(archive)
    bad["margins"][0][2] += .01
    with pytest.raises(ValueError, match="margin"):
        measure(tok, model, rows, batch, bad)
    with pytest.raises(ValueError):
        measure(tok, model.train(), rows, batch, archive)


def test_natural_hit_uses_the_conflicting_row_and_only_changes_the_first_token():
    from types import SimpleNamespace
    from diffusion.observation import Pair
    from tools.audit_observation import hit

    class Toy(torch.nn.Module):
        allowed_tokens = torch.tensor([True]*8 + [False])
        config = SimpleNamespace(eos_token_id=1)
        paths = []

        def forward(self, tokens, attention_mask, logits_to_keep):
            self.paths.append(tokens.tolist())
            scores = torch.zeros(len(tokens), 2, 9)
            scores[:, 0, 5] = 3.
            scores[tokens[:, -2] == 6, 0, 6] = 5.
            scores[:, 1, 1] = 7.
            scores[:, :, 8] = 20.
            return SimpleNamespace(logits=scores)

    model = Toy().eval()
    pair = Pair(1, 4, 5, 6, 5)
    prefix = torch.tensor([[i] for i in range(6)])
    mask = torch.ones_like(prefix, dtype=torch.bool)
    path = [[[2, 3]]*6, [[6, 4]]*6, [[7, 1]]*6] + [[[2, 3]]*6]*5 + [[[5, 1]]*6]
    rec = hit(model, prefix, mask, pair, path)
    assert (rec["call"], rec["row"], rec["seen"], rec["target"]) == (2, 1, 6, 5)
    assert (rec["top"], rec["neutral"], rec["mode"], rec["draw"], rec["final"]) == (6, 5, 6, 7, [5, 1])
    assert rec["gap"] == 2. and rec["neutral_gap"] == -3.
    assert rec["bonus"] == pytest.approx(math.log(9))
    actual, neutral = model.paths
    assert actual[1] == [1, 6, 4] and neutral[1] == [1, 2, 4]
    assert actual[0] == neutral[0] and actual[2] == neutral[2]
    path[1] = [[5, 4]]*6
    rec = hit(model, prefix, mask, pair, path)
    assert (rec["row"], rec["target"], rec["final"]) == (4, 6, [5, 1])
    path[1] = [[2, 4]]*6
    assert hit(model, prefix, mask, pair, path) is None


def test_summary_requires_both_orders_and_pools_only_distinct_eos_cases():
    from diffusion.observation import Pair
    from tools.audit_observation import summarize

    trials = []
    for stream in (101, 102):
        cases = []
        for k, (x, y) in enumerate([(5, 7), (5, 7), (7, 5), (7, 5)]):
            pair = Pair(6*k, 6*k+3, x, y, 5)
            good = [2., 2., x, y, .5]
            # A wrong first ID breaks only the first assignment in stream 102.
            nn = [1., -3., x, x, .3] if stream == 102 and k < 2 else good
            scores = dict(nn=nn, ne=good, ln=good, hn=good)
            if stream == 101:
                scores.update(le=[2., -2., x, x, .7], he=good)
            cases.append(dict(pair=pair, scores=scores, hit=None))
        trials.append(dict(seed=17, decode_seed=stream, cases=cases))
    # Two hits in eight pairs. Exactly one is corrected by removing the observed ID.
    trials[0]["cases"][0]["hit"] = dict(call=2, seen=5, target=7, top=5, neutral=7, mode=5, draw=7,
                                         final=[7, 1], exact=True, gap=4., neutral_gap=-1., prob=.9, error=0.)
    trials[1]["cases"][0]["hit"] = dict(call=8, seen=7, target=5, top=5, neutral=7, mode=7, draw=7,
                                         final=[7, 1], exact=False, gap=-1., neutral_gap=2., prob=.7, error=1e-8)
    stats = summarize(trials)
    cell = stats["cells"]["nn"]
    assert (cell["two"], cell["four"], cell["eight"], cell["strict"]) == (6, 3, 1, 6)
    assert cell["mass"] == pytest.approx(.45)
    assert (cell["D"], cell["abs_D"], cell["abs_B"]) == (1.25, 1.75, .5)
    assert stats["cells"]["le"]["n"] == 4 and stats["cells"]["he"]["eight"] == 1
    assert stats["eos_change"]["noise"] == dict(n=8, delta_D=.75, delta_B=-.5, abs_delta_D=.75, abs_delta_B=.5)
    assert stats["eos_change"]["low"] == dict(n=8, delta_D=-2., delta_B=2., abs_delta_D=2., abs_delta_B=2.)
    natural = stats["natural"]
    assert (natural["hits"], natural["pairs"]) == (2, 8)
    assert natural["by_call"] == [1, 0, 0, 0, 0, 0, 1]
    assert [natural[k] for k in ("corrected", "lost", "to_seen", "exact", "gap_change")] == [1, 1, 1, 1, 1.]
    assert natural["mode"] == dict(seen=2, target=0)
    assert natural["draw"] == dict(seen=1, target=1)
    assert natural["max_error"] == 1e-8
    trials[1]["cases"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(trials)


def test_observation_checks_the_exact_choice_archive(monkeypatch):
    from tools import audit_observation as audit

    models, trials = audit.reference()
    assert len(models) == 6 and len(trials) == 60
    with monkeypatch.context() as env:
        env.setattr(audit, "SOURCE_SHA256", "0"*64)
        with pytest.raises(ValueError, match="report"):
            audit.reference()
    with monkeypatch.context() as env:
        env.setattr(audit, "manifest", lambda: {})
        with pytest.raises(ValueError, match="data"):
            audit.reference()
