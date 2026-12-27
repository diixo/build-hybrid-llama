"""Checks on synthetic, exactly known attention products (ADR-0020)."""
from itertools import product
from math import sqrt

import pytest
import torch


def inputs():
    q, b, p = torch.tensor(list(product((1, -1), repeat=3)), dtype=torch.float64).T
    a = torch.zeros(8, 2, 20, dtype=torch.float64)
    a[:, :, 4] = (.5+.125*q*b*p)[:, None]
    a[:, :, 8] = 1-a[:, :, 4]
    u = torch.zeros(8, 2, 20, 2, dtype=torch.float64)
    u[:, 0, 4, 0] = 2*p
    u[:, 1, 4, 0] = -p
    u[:, :, 8] = -u[:, :, 4]
    return a, u, torch.zeros(2, 2, dtype=torch.float64), torch.tensor([3., 2.]).double()


def test_qbp_times_position_produces_pure_binding_and_partial_head_cancellation():
    from diffusion.binding_attention import decompose

    row = decompose(*inputs())
    assert row["lengths"]["qb"] == pytest.approx([.75, .75, .25, .75])
    assert row["heads"] == pytest.approx([1.5, -.75])
    assert row["terms"] == pytest.approx([0.]*7+[.25])
    assert row["signed"] == pytest.approx([0.]*7+[.75])
    assert row["mixed"] == pytest.approx(.25)
    assert row["map"][0][4] == pytest.approx([.5, .25, 1, .75])
    assert row["map"][1][8] == pytest.approx([.5, .125, .5, -.375])
    assert row["routes"]["letters"] == [[1, .25, 4, 4]]*2
    assert row["routes"]["keys"] == [[0, 0, 0, 0]]*2


def test_hidden_position_cancellation_and_constant_value_shift():
    from diffusion.binding_attention import decompose

    a, u, offset, direction = inputs()
    u[:, :, 8] = u[:, :, 4]
    r = decompose(a, u, offset, direction)
    assert r["lengths"]["qb"] == pytest.approx([.75, 0, 0, .75])
    assert r["heads"] == [0., 0.]
    # A common value offset can change the first length only.
    q, b, _ = torch.tensor(list(product((1., -1.), repeat=3))).T
    a[:, :, 4] = (.5+.125*q*b)[:, None]
    a[:, :, 8] = 1-a[:, :, 4]
    offset[:, 1] = 3.
    r = decompose(a, u+offset[:, None], offset, direction)
    assert r["lengths"]["qb"] == pytest.approx([1.5, 0, 0, 0])


def test_signed_product_terms_use_signs_instead_of_column_indices():
    from diffusion.binding_attention import decompose

    a, u, offset, direction = inputs()
    a.zero_()
    u.zero_()
    # A different strength on every sign column. Second slot transmits zero.
    for i, (q, b, p) in enumerate(product((1, -1), repeat=3)):
        basis = [1, q, b, p, q*b, q*p, b*p, q*b*p]
        a[i, 0, 2] = .5+sum(k*s for k, s in enumerate(basis))/64
        a[i, 0, 6] = 1-a[i, 0, 2]
        a[i, 1, 0] = 1
        u[i, 0, 2, 1] = sum((j+1)*s for j, s in enumerate(basis))
    r = decompose(a, u, offset, direction)
    assert r["signed"] == pytest.approx([5., 6/64, 8/64, 48/64, 8/64, 70/64, 72/64, 56/64])
    assert r["routes"]["keys"][0][1] == pytest.approx(14/64)


def test_route_requires_two_questions_and_one_fixed_head():
    from diffusion.binding_attention import decompose, summarize

    records = []
    for i in range(4):
        a, u, offset, direction = inputs()
        a[:, 0] = a[:, 0].flip(0)
        if i == 1:
            a[0, 1, 4], a[0, 1, 8] = .5+1e-6, .5-1e-6
        if i == 2:
            a[4, 1, 4], a[4, 1, 8] = .65, .35
        if i == 3:
            a[:, 1] = a[:, 0]
        records.append(decompose(a, u, offset, direction))
    first, second = summarize(records)["routes"]["letters"]
    assert first["pairs"] == first["eight"] == 0
    assert second["pairs"] == 10 and second["eight"] == 1
    assert second["strict_pairs"] == 11 and second["strict_eight"] == 2
    assert summarize(records[:2])["routes"]["letters"][1]["eight"] == 1


def test_rms_ordered_ratios_and_zero_denominators():
    from diffusion.binding_attention import decompose, summarize

    a, b = (decompose(*inputs()) for _ in range(2))
    a["lengths"] = dict(qb=[10, 8, 2, 8], p=[50, 25, 15, 30])
    b["lengths"] = dict(qb=[20, 6, 3, 12], p=[10, 5, 1, 10])
    a["map"][0][4] = [.1, 3., 4., -3.]
    b["map"][0][4] = [.5, 4., 0., 1.]
    s = summarize([a, b])
    assert s["map"][0][4] == pytest.approx([.3, sqrt(12.5), sqrt(8), -1.])
    f = s["factors"]
    assert f["initial"] == pytest.approx(sqrt(500/2600))
    assert f["positions"] == pytest.approx(sqrt(100/500)/.5)
    assert f["heads"] == pytest.approx(sqrt(13/100)/sqrt(226/650))
    assert f["total"] == pytest.approx(sqrt(13/226))
    assert f["initial_no_bias"] == pytest.approx(sqrt(208/1000))
    assert f["initial"]*f["positions"]*f["heads"] == pytest.approx(f["total"])
    x, v, bias, d = inputs()
    s = summarize([decompose(x, v*0, bias, d)])
    assert all(x is None for x in s["factors"].values())
    assert summarize([]) == {"n": 0}
