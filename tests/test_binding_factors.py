"""Exact signed contrasts for the matched eight-prefix controls, ADR-0018."""
from itertools import product

import pytest


CUBE = tuple(product((1, -1), repeat=3))


def test_all_eight_contrasts_reconstruct_an_asymmetric_cube():
    from diffusion.binding_factors import coefficients, legacy

    values = [2+3*q-5*b+7*p+11*q*b-13*q*p+17*b*p-19*q*b*p for q, b, p in CUBE]
    c = coefficients(values)
    assert c == dict(C=2., q=3., b=-5., p=7., qb=11., qp=-13., bp=17., qbp=-19.)
    assert sum(a*a for a in c.values()) == sum(v*v for v in values)/8
    assert legacy(c, 1) == (-2., -16.)
    assert legacy(c, -1) == (24., 22.)
    for bad in (values[:-1], values+[1], values[:-1]+[float("nan")]):
        with pytest.raises(ValueError):
            coefficients(bad)


def test_switch_requires_the_correct_sign_in_both_orders_and_the_full_winner():
    from diffusion.binding_factors import score

    low, high = 20, 10  # Lexical order need not agree with token ID order.
    ideal = [q*b for q, b, p in CUBE]
    tops = [low if g > 0 else high for g in ideal]
    def check(g, ids=tops):
        return score(g, ids, low, high)

    s = check(ideal)
    assert s["strict"] == s["full"] == dict(two=4, four=2, eight=True, constant=False)
    assert s["aligned"] and s["robust"] and s["centered"]
    outside = check(ideal, [77]+tops[1:])
    assert outside["strict"] == s["strict"]
    assert outside["full"] == dict(two=3, four=1, eight=False, constant=False)
    assert not check([0]+ideal[1:])["strict"]["eight"]
    biased = check([3+v for v in ideal], [low]*8)
    assert biased["strict"] == biased["full"] == dict(two=0, four=0, eight=False, constant=True)
    assert biased["centered"] and biased["aligned"]
    assert not check([1e-5*v for v in ideal])["robust"]
    assert not check([q*p for q, b, p in CUBE])["aligned"]
    assert not check([q*b*p for q, b, p in CUBE])["strict"]["four"]
    assert not check([q for q, b, p in CUBE])["centered"]
    assert not check([0.]*8, [77]*8)["full"]["constant"]


def test_variation_separates_pairs_families_and_windows_with_unit_weight():
    from diffusion.binding_factors import summarize

    def record(family, low, high, g, n):
        return dict(key=[family, low, high, n, 1], refs=[[101, 2, 0, 3]]*n,
                    g=[g+q*b for q, b, p in CUBE], top=[low]*8)

    rows = [record("AB", 20, 10, 1, 3), record("AB", 20, 10, 3, 2),
            record("CD", 20, 10, 8, 1), record("EF", 20, 7, -2, 4)]
    s = summarize(rows)
    # Pair means 4, -2. Within first pair the family means are 2 and 8.
    assert s["n"] == 4 and s["observations"] == 10
    assert s["squares"]["C"] == 78 and s["squares"]["qb"] == 4
    assert s["constant_parts"] == dict(pair=52., family=24., window=2.)
    assert s["share"]["C"] == pytest.approx(78/82)
    assert s["mean_abs"]["C"] == 3.5
    assert s["aligned"] == s["robust"] == s["centered"] == 4
    assert summarize([]) == {"n": 0}
    rows[0]["g"] = [0.]*8
    assert summarize(rows[:1])["share"] is None
