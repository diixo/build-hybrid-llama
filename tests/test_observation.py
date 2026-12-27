"""First-letter observation controls and reverse transitions in ADR-0016."""
import math

import pytest
import torch


def test_windows_come_from_memory_and_hold_both_queries_fixed():
    from diffusion.binding_control import comparison_data
    from diffusion.observation import windows
    from diffusion.sft import noomo_tokenizer

    tok = noomo_tokenizer()
    noise = [[2, 3], [5, 6], [7, 8]]
    for split, (rows, group) in comparison_data(tok)[1].items():
        prefix = group.batch.tokens[:, :-2]
        pairs, inputs = windows(tok, rows, prefix, noise)
        assert set(inputs) == {"nn", "ne", "ln", "hn", "le", "he"}
        assert len(pairs) == (36 if split == "common" else 108)
        for p in pairs:
            i, j = p.i, p.j
            assert p.x == group.batch.tokens[i, -2] and p.y == group.batch.tokens[j, -2]
            a, b = sorted(rows[i].values)
            low, high = [tok.encode(" "+v, add_special_tokens=False).ids[0] for v in (a, b)]
            assert p.low == low
            assert i % 3 == j % 3
            n, m = noise[i % 3]
            for key, obs in inputs.items():
                assert obs[i].tolist() == obs[j].tolist() == [
                    {"l": low, "h": high, "n": n}[key[0]], 32256 if key[1] == "e" else m]
        with pytest.raises(ValueError):
            windows(tok, rows, prefix, [[p.x, 3], [5, 6], [7, 8]])
        bad = prefix.clone()
        bad[i, 4] = bad[i, 8]
        with pytest.raises(ValueError):
            windows(tok, rows, bad, noise)


def test_observation_effect_distinguishes_copy_key_bias_and_ties():
    from diffusion.observation import Pair, effects

    # Margins are oriented towards the correct letter for each query.
    # Lexical low is y, despite x having a smaller token ID.
    pair = Pair(0, 1, 3, 7, 7)
    copy = effects(pair, [-2., 2., 7, 7, .8], [4., -4., 3, 3, .9])
    assert copy["both_seen"] and copy["always_seen"] and copy["full_seen"]
    assert not copy["both_key"] and not copy["full_key"]
    assert (copy["H"], copy["K"], copy["I"], copy["C"]) == (3., 0., 0., 1.)
    key = effects(pair, [2., 3., 3, 7, .9], [2., 3., 3, 7, .8])
    assert key["both_key"] and key["always_key"] and key["full_key"] and not key["both_seen"]
    assert key["A_key"] == 2.5 and key["A_obs"] == 0.
    const = effects(pair, [5., -5., 3, 3, .8], [5., -5., 3, 3, .8])
    assert not const["both_seen"] and not const["both_key"]
    # One tied conflict and a third token winning in the full vocabulary.
    tie = effects(pair, [0., 4., 8, 7, .3], [3., -1., 3, 8, .3])
    assert not tie["both_seen"] and not tie["both_key"] and tie["tie"]
    assert not tie["full_seen"] and not tie["full_key"]
    mixed = effects(pair, [-4., -2., 8, 3, .4], [5., 3., 3, 8, .4])
    assert mixed["A_key"] == (3+4)/2 and mixed["A_obs"] == (9+5)/4
    assert mixed["I"] == 3.5
    assert not mixed["both_seen"] and not mixed["both_key"]
    third = effects(pair, [-1., 4., 8, 7, .2], [2., -1., 3, 8, .2])
    assert third["always_seen"] and not third["full_seen"]


def test_kernel_bonus_matches_the_reverse_rule_for_every_call():
    from diffusion.observation import transition

    allowed = torch.tensor([False, True, True, True, False])
    logits = torch.tensor([[500., math.log(.1), math.log(.6), math.log(.3), 300.]])
    for call in range(1, 9):
        result = transition(logits, allowed, 1, 2, call)
        s = 1 - call/8
        probs = [(1-s)*p + s/3 for p in (.1, .6, .3)]
        bonus = 1 + 3*(call-1)
        probs[0] *= bonus
        assert result["mode"] == 1+probs.index(max(probs))
        assert result["prob"] == pytest.approx(probs[0]/sum(probs), abs=2e-7)
        assert result["bonus"] == pytest.approx(math.log(bonus))
        assert result["odds"] == pytest.approx(math.log(probs[0]/probs[1]), abs=1e-6)
    for call in (0, 9):
        with pytest.raises(ValueError):
            transition(logits, allowed, 1, 2, call)


def test_first_hit_requires_identical_windows_and_excludes_the_final_draw():
    from diffusion.observation import first_hit

    steps = [[[2, 3], [2, 3]], [[6, 1], [6, 2]], [[5, 1], [6, 1]], [[8, 1], [8, 1]],
             [[5, 9], [5, 9]], [[6, 1], [6, 1]], [[6, 1], [6, 1]], [[6, 1], [6, 1]],
             [[5, 1], [5, 1]]]
    assert first_hit(steps, 0, 1, 5, 6) == 5
    assert first_hit(steps[:4]*2+steps[-1:], 0, 1, 5, 6) is None
    assert first_hit(steps[:4]+steps[:3]+steps[-2:], 0, 1, 5, 6) == 8
    with pytest.raises(ValueError):
        first_hit(steps[:-1], 0, 1, 5, 6)
