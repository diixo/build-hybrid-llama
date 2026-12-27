"""Analytic checks for the vector contrasts and the one-coefficient bound."""
from copy import deepcopy
from itertools import product
from math import sqrt

import pytest
import torch


def states():
    # alpha varies with the question. gamma is not a scalar and E is nonzero.
    q, b, p = torch.tensor(list(product((1., -1.), repeat=3)), dtype=torch.float64).T
    pair = lambda a, z: torch.stack((a, z), 1)
    a1 = pair(2*q*b+3*p, q)
    m1 = pair(-q*b, 4*q*b)
    a2 = pair(b*p, 3*q*b*p)
    m2 = pair(q*p, b)
    e = pair(q*q*3, -q*q)
    h1 = e+a1+m1
    h2 = h1+a2+m2
    gamma = torch.tensor([.5, 2.], dtype=torch.float64)
    direction = torch.tensor([2., -1.], dtype=torch.float64)
    scale = (h2.square().mean(1)+.25).rsqrt()
    u = h2*gamma*scale[:, None]
    x = dict(input=e, attention1=a1, mlp1=m1, block1=h1, attention2=a2, mlp2=m2,
             block2=h2, normalized=u)
    return x, direction, gamma, .25, (u @ direction).tolist()


def test_contrasts_project_after_example_wise_rms_with_signed_branch_cancellation():
    from diffusion.binding_signal import analyze

    args = states()
    result = analyze(*args)
    raw = result["stages"]["block2"]
    assert raw["norm"] == pytest.approx([sqrt(10), 1, 1, 3, sqrt(17), 1, 1, 3])
    assert raw["dot"] == pytest.approx([7, -1, -1, 6, -2, 2, 2, -3])
    assert raw["without_input"] == pytest.approx([0, 0])
    assert result["branches"] == pytest.approx([2, sqrt(17), 0, 0])
    a = (args[0]["block2"].square().mean(1)+.25).rsqrt().mean().item()
    expected = sum(v*s for v, s in zip(args[-1], [1, 1, -1, -1, -1, -1, 1, 1]))/8
    assert result["pieces"] == pytest.approx([2*a, -9*a, 0, 0, expected+7*a])
    assert abs(result["pieces"][-1]) > .01
    assert result["stages"]["normalized"]["dot"][4] == pytest.approx(expected)
    assert result["qb"] == pytest.approx(expected)
    assert max(result["errors"].values()) < 1e-12


def test_reject_inconsistent_states_gaps_and_nonfinite_data():
    from diffusion.binding_signal import analyze

    for name in ("input", "mlp1", "block1", "attention2", "block2", "normalized"):
        args = states()
        args[0][name][0, 0] += .1
        with pytest.raises((ValueError, ArithmeticError)):
            analyze(*args)
    x, d, gamma, eps, gaps = states()
    # Changing the constant does not change qb, but it must still be detected.
    with pytest.raises(ArithmeticError):
        analyze(x, d, gamma, eps, [g+1 for g in gaps])
    with pytest.raises((ValueError, ArithmeticError)):
        analyze(x, d, gamma, eps, [float("nan")]+gaps[1:])


def test_bound_changes_only_qb_and_keeps_the_strict_tie():
    from diffusion.binding_signal import required, classify

    for scale in (0, 7, -3):
        gaps = [5-2*p+scale*q*b for q, b, p in product((1, -1), repeat=3)]
        assert required(gaps) == 7
    assert [classify(x) for x in (-.1, -2e-5, 0, 2e-5, .1)] == [-1, 0, 0, 0, 1]


def test_weighted_alignment_uses_each_pairs_width_and_cancels_within_windows():
    from diffusion.binding_signal import analyze, summarize

    r = analyze(*states())
    s = deepcopy(r)
    r["width"], s["width"] = 2, 3
    r["pieces"], s["pieces"] = [1, -2, 0, 0, 0], [1, 1, 0, 0, 0]
    r["qb"], s["qb"] = -1, 2
    r["required"], s["required"] = 2, 9
    for row, length in ((r, 1), (s, 2)):
        last = row["stages"]["normalized"]
        last["norm"][4], last["dot"][4] = length, row["qb"]
        last["norm"][3], last["dot"][3] = 2, row["width"]*2
    summary = summarize([r, s])
    final = summary["stages"]["normalized"]
    qb = final["terms"]["qb"]
    assert qb["N"] == pytest.approx(sqrt(2.5))
    assert qb["U"] == pytest.approx(sqrt(20))
    assert qb["L"] == pytest.approx(sqrt(2.5))
    assert qb["A"] == pytest.approx(sqrt(1/8))
    assert final["alignment_ratio"] == pytest.approx(sqrt(1/8))
    assert final["magnitude_ratio"] == pytest.approx(sqrt(2.5)/2)
    assert summary["cancellation"] == pytest.approx(.4)
    assert summary["bound"] == [1, 1, 0]
    assert summary["sign"] == [1, 0, 1]


def test_zero_norm_and_zero_denominators_are_not_success():
    from diffusion.binding_signal import analyze, summarize

    x, d, gamma, eps, _ = states()
    zero = analyze({k: v*0 for k, v in x.items()}, d*0, gamma, eps, [0.]*8)
    summary = summarize([zero])
    final = summary["stages"]["normalized"]
    assert final["terms"]["qb"]["A"] is None
    assert final["magnitude_ratio"] is final["alignment_ratio"] is None
    assert summary["cancellation"] is None
    assert summary["bound"] == summary["sign"] == [0, 1, 0]
    assert summarize([]) == {"n": 0}
