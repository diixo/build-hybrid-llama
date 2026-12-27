"""First entry, conditional probabilities and fixed-input comparisons in ADR-0017."""
import math

import pytest
import torch


def test_first_entry_uses_either_question_and_includes_last_transition():
    from diffusion.observation import Pair
    from diffusion.onset import entry

    pair = Pair(0, 1, 5, 6, 5)
    path = [[[2, 3], [2, 3]] for _ in range(9)]
    path[7][1][1] = 5
    no = entry(path, pair, 1)
    assert no["step"] is None and no["outcome"] == "none" and len(no["steps"]) == 8
    path[8] = [[5, 1], [6, 1]]
    good = entry(path, pair, 1)
    assert good["step"] == 8 and good["outcome"] == "correct" and good["exact"]
    assert good["steps"][-1][:3] == [False, 5, 6]
    path[8][1][1] = 2
    assert not entry(path, pair, 1)["exact"]
    path[8] = [[6, 1], [5, 1]]
    assert entry(path, pair, 1)["outcome"] == "reversed"
    path[8] = [[6, 1], [6, 2]]
    assert entry(path, pair, 1)["retained"] is None
    path[2][1] = [6, 2]
    one = entry(path, pair, 1)
    assert (one["step"], one["outcome"], len(one["steps"])) == (2, "one", 2)
    assert one["steps"][-1][:3] == [True, 2, 6]
    path[1][0][0] = 5
    assert entry(path, pair, 1)["step"] == 1
    with pytest.raises(ValueError):
        entry(path[:-1], pair, 1)
    path[0][1][0] = 6
    with pytest.raises(ValueError):
        entry(path, pair, 1)


def test_retention_requires_both_letters_at_every_later_step():
    from diffusion.observation import Pair
    from diffusion.onset import entry

    path = [[[2, 1], [2, 1]]] + [[[5, 2], [5, 1]] for _ in range(8)]
    pair = Pair(0, 1, 5, 6, 5)
    first = entry(path, pair, 1)
    assert first["step"] == 1 and first["outcome"] == "same" and first["retained"]
    for i in range(2):
        for k in (2, 5, 8):
            path[k][i][0] = 6
            assert entry(path, pair, 1)["retained"] is False
            path[k][i][0] = 5


def test_unseen_letters_share_a_denominator_and_keep_their_order():
    from diffusion.onset import readout
    from diffusion.uniform import reverse_probs

    allowed = torch.tensor([False, True, True, True, False])
    z = torch.tensor([900., math.log(.6), math.log(.3), math.log(.1), 800.])
    for k in range(1, 9):
        r = 1-k/8
        q = reverse_probs(z[None], torch.tensor([3]), allowed, t=r+.125, s=r)[0]
        a, b, o = [(1-r)*p + r/3 for p in (.6, .3, .1)]
        den = a+b+o*(1+3*(k-1))
        v = readout(z, q, allowed, 3, 1, 2, k)
        assert v.top == 1 and v.mode == (1 if k == 1 else 3)
        assert (v.px, v.py, v.po) == pytest.approx((.6, .3, .1))
        assert (v.qx, v.qy) == pytest.approx((a/den, b/den))
        assert v.g == pytest.approx(math.log(2))
        assert 0 < math.log(v.qx/v.qy) <= v.g+1e-6
        assert v.error < 1e-6 and v.log_error < 1e-6
    with pytest.raises(ArithmeticError):
        readout(z, q*1.1, allowed, 3, 1, 2, 8)
    for bad in (1, 2, 4):
        with pytest.raises(ValueError):
            readout(z, q, allowed, bad, 1, 2, 8)
    z[2] = z[1]
    q = reverse_probs(z[None], torch.tensor([3]), allowed, t=.125, s=0)[0]
    assert readout(z, q, allowed, 3, 1, 2, 8).g == 0


def test_independent_reference_is_the_intersection_at_one_fixed_input():
    from diffusion.onset import bounds

    for u, v in [(0., 1.), (.8, .7), (.4, .2), (1., 1.)]:
        lo, ind, hi = bounds(u, v)
        table = torch.outer(torch.tensor([u, 1-u]), torch.tensor([1-v, v]))
        assert ind == pytest.approx(float(table[0, 1]))
        assert (lo, hi) == pytest.approx((max(0., u+v-1), min(u, v)))
        assert lo <= ind+1e-15 and ind <= hi


def test_transition_normalizes_the_native_softmax_even_if_mass_is_not_one():
    from diffusion.onset import candidate_probabilities, readout
    from diffusion.uniform import reverse_probs

    # Model a finite-precision softmax with a known deviation in its sum.
    px, py, po, mass = .6, .2, .199, .999
    for k in (1, 4, 8):
        r = 1-k/8
        a, b, c = [(1-r)*v+r/3 for v in (px, py, po)]
        den = a+b+c*(1+3*(k-1))
        assert candidate_probabilities(px, py, po, mass, 3, k) == pytest.approx((a/den, b/den), abs=1e-12)
    allowed = torch.ones(32257, dtype=torch.bool)
    logits = torch.full((32257,), -16.)
    logits[0], logits[1] = 0., -3.
    q = reverse_probs(logits[None], torch.tensor([2]), allowed, t=1., s=.875)[0]
    actual = readout(logits, q, allowed, 2, 0, 1, 1)
    assert actual.sum32 == float(logits.softmax(-1).double().sum())
    assert actual.error < 2e-6
    assert actual.ideal_error == pytest.approx(max(abs(actual.qx-actual.px/8-.875/32257),
                                                  abs(actual.qy-actual.py/8-.875/32257)), abs=1e-12)
