"""Matched effects on the eight existing two-fact prefixes, ADR-0018."""
from collections import defaultdict
from itertools import product
from math import fsum, isclose, isfinite
from statistics import fmean


POINTS = tuple(product((1, -1), repeat=3))
TERMS = ("C", "q", "b", "p", "qb", "qp", "bp", "qbp")
SIGNS = [(1, q, b, p, q*b, q*p, b*p, q*b*p) for q, b, p in POINTS]


def close(a, b):
    if not isclose(a, b, abs_tol=1e-12, rel_tol=1e-12):
        raise ArithmeticError("Inconsistent factor decomposition")


def coefficients(g):
    """Project low-minus-high logit gaps on the orthogonal sign columns."""
    if len(g) != 8 or not all(map(isfinite, g)):
        raise ValueError("Expected eight finite gaps")
    c = [fsum(v*s for v, s in zip(g, column))/8 for column in zip(*SIGNS)]
    for value, row in zip(g, SIGNS):
        close(value, fsum(a*b for a, b in zip(c, row)))
    close(fmean(v*v for v in g), fsum(v*v for v in c))
    return dict(zip(TERMS, c, strict=True))


def legacy(c, order):
    """J, Q from ADR-0014 at fixed key order w=b*p."""
    return c["qb"]+order*c["qp"], c["q"]+order*c["qbp"]


def _success(good, constant):
    pairs = [a and b for a, b in zip(good[:4], good[4:], strict=True)]
    return dict(two=sum(pairs), four=int(all(pairs[:2]))+int(all(pairs[2:])),
                eight=all(pairs), constant=constant)


def score(g, top, low, high):
    """Judge signs, full winners and two logit-only controls separately."""
    c = coefficients(g)
    margins = [q*b*v for (q, b, p), v in zip(POINTS, g)]
    d = [(a+b)/2 for a, b in zip(margins[:4], margins[4:])]
    winners = [v == (low if q == b else high) for (q, b, p), v in zip(POINTS, top, strict=True)]
    return dict(c=c,
                strict=_success([v > 0 for v in margins], min(g) > 0 or max(g) < 0),
                full=_success(winners, set(top) in ({low}, {high})),
                aligned=min(d) > 0, robust=min(d) > 1e-5,
                centered=all(q*b*(v-c["C"]) > 0 for (q, b, p), v in zip(POINTS, g)))


def constant_parts(records, values):
    """Split the constant sum of squares into nested means and residuals."""
    pairs, groups = defaultdict(list), defaultdict(list)
    for record, value in zip(records, values, strict=True):
        family, low, high = record["key"][:3]
        pair = (low, high)
        pairs[pair].append(value)
        groups[pair, family].append(value)
    overall = {k: fmean(v) for k, v in pairs.items()}
    means = {k: fmean(v) for k, v in groups.items()}
    parts = dict(pair=fsum(len(v)*overall[k]**2 for k, v in pairs.items()),
                 family=fsum(len(v)*(means[k]-overall[k[0]])**2 for k, v in groups.items()),
                 window=fsum((x-means[k])**2 for k, v in groups.items() for x in v))
    close(fsum(parts.values()), fsum(x*x for x in values))
    return parts


def summarize(records):
    """One unit per distinct model, split, family, letter pair and input window."""
    if not records:
        return {"n": 0}
    results = [score(r["g"], r["top"], *r["key"][1:3]) for r in records]
    squares = {k: fsum(s["c"][k]**2 for s in results) for k in TERMS}
    total = fsum(squares.values())
    return dict(n=len(results), observations=sum(len(r["refs"]) for r in records),
                squares=squares, share={k: v/total for k, v in squares.items()} if total else None,
                mean_abs={k: fmean(abs(s["c"][k]) for s in results) for k in TERMS},
                means={k: fmean(s["c"][k] for s in results) for k in TERMS},
                constant_parts=constant_parts(records, [s["c"]["C"] for s in results]),
                **{k: sum(s[k] for s in results) for k in ("aligned", "robust", "centered")},
                **{k: {m: sum(s[k][m] for s in results) for m in results[0][k]}
                   for k in ("strict", "full")})
