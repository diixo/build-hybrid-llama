"""Vector contrasts and frozen readout diagnostics for ADR-0019."""
from math import fsum, sqrt
from statistics import fmean

import torch

from .binding_factors import coefficients, SIGNS, TERMS
from .binding_readout import COMPONENTS


STAGES = ("block1", "block2", "normalized")
PIECES = (*COMPONENTS, "scale")
BASIS = torch.tensor(SIGNS, dtype=torch.float64)
QB = TERMS.index("qb")
TOL = 2e-5


def required(g):
    """Strict lower bound on a replacement qb coefficient at fixed other terms."""
    return coefficients(g)["qb"] - min(s[QB]*v for s, v in zip(SIGNS, g, strict=True))


def classify(x):
    return int(x > TOL) - int(x < -TOL)


def _check(actual, expected, tol=TOL, relative=1e-5):
    if not torch.allclose(actual, expected, atol=tol, rtol=relative):
        raise ArithmeticError("Inconsistent state or readout")
    return (actual-expected).abs().max().item()


def contrasts(x):
    """One row per term, preserving all coordinates until after projection."""
    h = BASIS.T @ x.double()/8
    _check(BASIS @ h, x.double(), 1e-12, 1e-12)
    _check(h.square().sum(), x.double().square().sum()/8, 1e-12, 1e-12)
    return h


def analyze(states, direction, gamma, eps, g):
    """Measure one eight-prefix group. Omit the activation vectors from the archive."""
    c = coefficients(g)
    d, gain = direction.double(), gamma.double()
    x = {k: v.double() for k, v in states.items()}
    if (d.ndim != 1 or not len(d) or gain.shape != d.shape or eps <= 0
            or any(v.shape != (8, len(d)) for v in x.values())
            or not all(torch.isfinite(v).all() for v in (*x.values(), d, gain))):
        raise ValueError("Expected eight finite states at each site")
    e, raw, u = x["input"], x["block2"], x["normalized"]
    if not torch.equal(e, e[0].expand_as(e)):
        raise ValueError("Nonconstant window embedding")
    errors = dict(block1=_check(e+x["attention1"]+x["mlp1"], x["block1"]),
                  block2=_check(x["block1"]+x["attention2"]+x["mlp2"], raw))
    scale = (raw.square().mean(1)+eps).rsqrt()
    errors["normalized"] = _check(raw*scale[:, None]*gain, u)
    errors["gap"] = _check(u @ d, torch.tensor(g, dtype=torch.float64))
    h = {k: contrasts(v) for k, v in x.items()}
    errors["coefficient"] = _check(h["normalized"] @ d,
                                   torch.tensor(list(c.values()), dtype=torch.float64))

    # At normalized, remove E using the full windows' mean final scale and gain.
    stages = {}
    for name in STAGES:
        common = e[0] if name != "normalized" else scale.mean()*gain*e[0]
        delta = h[name][0]-common
        stages[name] = dict(norm=h[name].norm(dim=1).tolist(), dot=(h[name] @ d).tolist(),
                            without_input=[delta.norm().item(), delta.dot(d).item()])

    v = gain*d
    branches = torch.stack([h[name][QB] for name in COMPONENTS])
    terms = scale.mean()*(branches @ v)
    correction = (BASIS[:, QB]*(scale-scale.mean())*(raw @ v)).mean()
    pieces = [*terms.tolist(), correction.item()]
    total = torch.tensor(fsum(pieces), dtype=torch.float64)
    errors["pieces"] = _check(total, torch.tensor(c["qb"], dtype=torch.float64))
    errors["projection"] = _check(total, h["normalized"][QB].dot(d))
    return dict(width=d.norm().item(), stages=stages, branches=branches.norm(dim=1).tolist(),
                qb=c["qb"], required=required(g), pieces=pieces, errors=errors)


def _ratio(a, b):
    return a/b if a is not None and b else None


def _rms(values):
    return sqrt(fmean(v*v for v in values))


def _stage(records, name):
    stages = [r["stages"][name] for r in records]
    terms = {}
    for i, term in enumerate(TERMS):
        length = _rms(s["norm"][i] for s in stages)
        capacity = _rms(r["width"]*s["norm"][i] for r, s in zip(records, stages))
        projection = _rms(s["dot"][i] for s in stages)
        terms[term] = dict(N=length, U=capacity, L=projection, A=_ratio(projection, capacity))
    qb, p = terms["qb"], terms["p"]
    return dict(terms=terms, magnitude_ratio=_ratio(qb["N"], p["N"]),
                query_ratio=_ratio(qb["N"], terms["q"]["N"]),
                capacity_ratio=_ratio(qb["U"], p["U"]),
                alignment_ratio=_ratio(qb["A"], p["A"]),
                projection_ratio=_ratio(qb["L"], p["L"]),
                without_input=[_rms(s["without_input"][j] for s in stages) for j in range(2)])


def _counts(values):
    bins = [0, 0, 0]
    for v in values:
        bins[classify(v)+1] += 1
    return bins


def summarize(records):
    """Each archive row has equal weight. Counts are negative, unresolved, positive."""
    if not records:
        return {"n": 0}
    pieces = {}
    for j, name in enumerate(PIECES):
        signed = [r["pieces"][j] for r in records]
        pieces[name] = dict(mean=fmean(signed), mean_abs=fmean(map(abs, signed)))
    total = fsum(abs(x) for r in records for x in r["pieces"])
    residual = fsum(abs(fsum(r["pieces"])) for r in records)
    bound = _counts(r["width"]*r["stages"]["normalized"]["norm"][QB]-r["required"]
                    for r in records)
    summary = dict(n=len(records), sign=_counts(r["qb"] for r in records), bound=bound,
                   mean_qb=fmean(r["qb"] for r in records),
                   stages={k: _stage(records, k) for k in STAGES},
                   branches={k: _rms(r["branches"][i] for r in records)
                             for i, k in enumerate(COMPONENTS)},
                   pieces=pieces, cancellation=1-residual/total if total else None,
                   errors={k: max(r["errors"][k] for r in records) for k in records[0]["errors"]})
    if "precision" in records[0]:
        summary["precision"] = {k: max(r["precision"][k] for r in records)
                                for k in records[0]["precision"]}
    return summary
