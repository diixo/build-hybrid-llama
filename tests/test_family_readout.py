"""Recount old checkpoints and enforce the same exact-answer accounting for new ones."""
from copy import deepcopy

import pytest
import torch


def held():
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer, support
    torch.set_num_threads(1)
    tok = noomo_tokenizer()
    return (*comparison_data(tok)[1]["held"], support(tok))


def test_complete_archive_deduplicates_and_keeps_unfamiliar_links_separate():
    from tools.revisit_binding import catalog
    entries = catalog()
    assert len(entries) == len({row["weights_sha256"] for row in entries}) == 72
    assert sum(len(row["sources"]) for row in entries) == 162
    assert len([r for r in entries if r["family"] == "gptr"]) == 6
    assert sum(r["arm"] in ("fixed", "legacy") for r in entries) == 12
    assert sum(r["updates"] == 996 for r in entries) == 12
    assert {r["method"] for r in entries} >= {"gptr", "ce", "gidd", "ce_choice", "ce_route"}
    assert sum(r["optimizer"] == "Muon+AdamW" for r in entries) == 9


def test_check_training_rejects_held_prefix_and_bad_order():
    from tools.revisit_binding import check_training
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer
    train, evaluation = comparison_data(noomo_tokenizer())
    rows, group = evaluation["held"]
    # All 36 single-fact controls are deliberately shared with training.
    held_prefix = group.batch.tokens[[i for i, row in enumerate(rows) if len(row.order) == 2], :18]
    expected = torch.stack([block.batch.tokens for block in train["varied"]])
    check_training(expected, "varied", train, held_prefix)
    wrong = expected.clone()
    wrong[3, -1, :18] = held_prefix[-1]
    with pytest.raises(ValueError):
        check_training(wrong, "varied", train, held_prefix)
    with pytest.raises(ValueError):
        check_training(expected.roll(1, 0), "varied", train, held_prefix)
    with pytest.raises(ValueError):
        check_training(expected, "varied", train, expected[0, :, :18])


def test_exact_windows_catch_eos_hidden_switch_and_missing_draw():
    from tools.family_readout import score, DRAWS
    rows, group, allowed = held()
    expected = group.batch.tokens[:, -2:].tolist()
    hidden = [expected[0][:] for _ in rows]
    records = [dict(draw=d, first=deepcopy(expected), final=deepcopy(expected),
                    hidden_first=deepcopy(hidden), hidden_final=deepcopy(hidden)) for d in DRAWS]
    records[0]["final"][-1][1] = expected[-1][0]
    out = score("uniform", records, rows, group, allowed)
    assert out["first"]["four"] == 270 and out["final"]["four"] == 269
    assert out["final"]["eight"] == 134 and out["final"]["single"] == 180
    with pytest.raises(ValueError):
        score("uniform", records[:-1], rows, group, allowed)
    records[-1]["hidden_final"][-1][1] = expected[-1][0]
    with pytest.raises(ValueError):
        score("uniform", records, rows, group, allowed)


def test_deterministic_denominators_and_strict_threshold():
    from tools.family_readout import score, passed, DRAWS
    assert not passed(243, 270) and passed(244, 270)
    assert not passed(48, 54) and passed(49, 54)
    rows, group, allowed = held()
    expected = group.batch.tokens[:, -2:].tolist()
    hidden = [expected[0][:] for _ in rows]
    ar = [dict(draw=None, first=None, final=expected, hidden_first=None, hidden_final=hidden)]
    assert score("gptr", ar, rows, group, allowed)["final"]["four_n"] == 54
    records = [dict(draw=d, first=deepcopy(expected), final=expected,
                    hidden_first=hidden, hidden_final=hidden) for d in DRAWS]
    out = score("masked", records, rows, group, allowed)
    assert out["first"]["four_n"] == 54 and out["final"]["four_n"] == 270
    records[-1]["first"][0][0] = expected[-1][1]
    with pytest.raises(ValueError):
        score("masked", records, rows, group, allowed)


def test_masked_reveal_never_rewrites_and_uses_no_clean_tokens():
    from tools.family_readout import reveal
    mask = 9
    original = torch.tensor([[mask, 0], [4, mask]])
    proposal = torch.tensor([[3, 1], [6, 7]])
    uniforms = torch.tensor([[.5, 0.], [.1, .49]])
    updated = reveal(original, proposal, uniforms, 2, mask)
    assert updated.tolist() == [[9, 0], [4, 7]]
    assert reveal(updated, proposal, uniforms, 1, mask).tolist() == [[3, 0], [4, 7]]


@pytest.mark.parametrize("name", ["masked", "continuous", "gptr"])
def test_readout_matches_direct_model_and_draws(name):
    from tools.family_readout import generate
    from diffusion.binding_families import build
    from diffusion.sft import noomo_tokenizer
    from diffusion.real import _greedy
    from diffusion.continuous import sample_continuous
    _, group, allowed = held()
    model, _ = build(name, noomo_tokenizer(), 17)
    model.eval()
    p, v = group.batch.tokens[-3:, :-2], group.batch.valid[-3:, :-2]
    draw = None if name == "gptr" else 701
    with torch.no_grad():
        sample = generate(model, name, p, v, allowed, draw)
        if name == "gptr":
            assert sample[0] is None and sample[1] == _greedy(model, p, v, allowed, 2).tolist()
        elif name == "continuous":
            rng = torch.Generator().manual_seed(draw)
            assert sample[1] == sample_continuous(model, p, v, capacity=2, steps=8, generator=rng).tolist()
        else:
            rng = torch.Generator().manual_seed(draw)
            window = torch.full((3, 2), len(allowed), dtype=torch.long)
            valid = torch.cat((v, torch.ones_like(window, dtype=torch.bool)), 1)
            for step in range(8, 0, -1):
                logits = model(torch.cat((p, window), 1), valid).logits[:, -2:]
                prob = logits.masked_fill(~model.allowed_tokens, -torch.inf).softmax(-1)
                if step == 8:
                    assert sample[0] == prob.argmax(-1).tolist()
                new = torch.multinomial(prob.flatten(0, 1), 1, generator=rng).view_as(window)
                replace = torch.rand((3, 2), generator=rng) < 1/step
                window[(window == len(allowed)) & replace] = new[(window == len(allowed)) & replace]
            assert sample[1] == window.tolist()



def test_early_eos_across_all_prompts_has_a_complete_failed_window():
    from types import SimpleNamespace
    from tools.family_readout import generate

    class Early:
        training = False
        config = SimpleNamespace(eos_token_id=3)
        calls = []

        def __call__(self, tokens, valid, logits_to_keep):
            self.calls.append(tokens.size(1))
            scores = torch.zeros(len(tokens), 1, 4)
            scores[:, :, 3] = 9
            return SimpleNamespace(logits=scores)

    model = Early()
    p = torch.zeros(3, 18, dtype=torch.long)
    _, result = generate(model, "gptr", p, p.bool(), torch.ones(4, dtype=torch.bool), None)
    assert result == [[3, 3]]*3
    assert model.calls == [18, 19]


def test_summary_must_match_every_duration_source():
    from tools.revisit_binding import summary
    _, group, _ = held()
    expected = group.batch.tokens[:, -2:].tolist()
    hidden = [expected[0][:] for _ in expected]
    trials = [dict(draw=d, first=expected, final=expected, hidden_first=hidden,
                   hidden_final=hidden) for d in range(701, 706)]
    row = dict(weights_sha256="known", updates=996, family="uniform")
    trial = dict(weights_sha256="known", records=trials)
    for original in ({}, {"known": {"held": trials[:-1]}}):
        with pytest.raises(ValueError):
            summary([row], [trial], original)
