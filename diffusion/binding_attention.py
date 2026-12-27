"""Second-attention contributions at the answer slot, ADR-0020."""
from math import sqrt
from statistics import fmean

import torch

from .binding_factors import TERMS
from .binding_signal import BASIS, QB, TOL


P = TERMS.index("p")
TARGET = BASIS[:, TERMS.index("qbp")]
PAIRS = {"keys": (2, 6), "letters": (4, 8)}
MAP_FIELDS = ("mean_weight", "rms_qb", "rms_p", "mean_projected_qb")


def _transform(signs, x):
    return (signs.T @ x.flatten(1)/8).reshape(8, *x.shape[1:])


def _lengths(parts, shifted):
    heads = parts.sum(1)
    if not torch.allclose(heads, shifted.sum(1), atol=1e-12, rtol=1e-12):
        raise ArithmeticError("Value shift changed the head contrast")
    return [parts.norm(dim=-1).sum().item(), heads.norm(dim=-1).sum().item(),
            heads.sum(0).norm().item(), shifted.norm(dim=-1).sum().item()]


def _route(a, left, right):
    gap = TARGET[:, None]*(a[:, :, left]-a[:, :, right])
    mass = a[:, :, left]+a[:, :, right]
    columns = [mass.mean(0), gap.mean(0)]
    for threshold in (0., TOL):
        correct = gap > threshold
        columns.append((correct[:4] & correct[4:]).sum(0))
    return torch.stack(columns, dim=1).tolist()


def decompose(a, u, offset, direction):
    """a[s,h,j], u[s,h,j,:] = output-matrix slice times value. FP64 throughout."""
    if (a.shape != (8, 2, 20) or u.shape != (*a.shape, direction.numel())
            or offset.shape != (2, direction.numel()) or direction.ndim != 1
            or not all(t.dtype == torch.float64 and torch.isfinite(t).all()
                       for t in (a, u, offset, direction))
            or (a < 0).any() or (a.sum(-1)-1).abs().max() > 1e-12):
        raise ValueError("Expected two normalized attention rows per prompt and finite vectors")
    weights = _transform(BASIS, a)
    # R times qb is multiplication of sign columns, not XOR of column indices.
    paired = _transform(BASIS*BASIS[:, QB:QB+1], u)
    products = weights[..., None]*paired
    actual = _transform(BASIS, a[..., None]*u)
    if not torch.allclose(products.sum(0), actual[QB], atol=1e-12, rtol=1e-12):
        raise ArithmeticError("Mixed products did not reconstruct the binding contrast")
    lengths = {TERMS[t]: _lengths(actual[t], actual[t]-weights[t, :, :, None]*offset[:, None])
               for t in (QB, P)}
    projected = actual[QB] @ direction
    net = products.sum((1, 2))
    mixed = net[[j for j in range(8) if j not in (0, QB)]].sum(0)
    cells = torch.stack((weights[0], actual[QB].norm(dim=-1), actual[P].norm(dim=-1),
                         projected), dim=-1)
    return dict(lengths=lengths, heads=projected.sum(1).tolist(), terms=net.norm(dim=-1).tolist(),
                signed=(net @ direction).tolist(), mixed=mixed.norm().item(), map=cells.tolist(),
                routes={k: _route(a, *pair) for k, pair in PAIRS.items()})


def _rms(xs):
    return sqrt(fmean(x*x for x in xs))


def _div(a, b):
    return a/b if a is not None and b else None


def _levels(records, term):
    d, e, f, d0 = map(_rms, zip(*(r["lengths"][term] for r in records)))
    return dict(D=d, E=e, F=f, D0=d0, positions=_div(e, d), heads=_div(f, e),
                positions_no_bias=_div(e, d0))


def _routes(rows):
    mass, gap, strict, pairs = zip(*rows)
    return dict(mass=fmean(mass), margin=fmean(gap), relative=_div(fmean(gap), fmean(mass)),
                pairs=int(sum(pairs)), eight=pairs.count(4),
                strict_pairs=int(sum(strict)), strict_eight=strict.count(4))


def summarize(records):
    """RMS across cases only after summing the positions of each head."""
    if not records:
        return {"n": 0}
    levels = {k: _levels(records, k) for k in ("qb", "p")}
    fields = dict(initial="D", positions="positions", heads="heads", total="F",
                  initial_no_bias="D0", positions_no_bias="positions_no_bias")
    factors = {k: _div(levels["qb"][v], levels["p"][v]) for k, v in fields.items()}
    routes = {k: [_routes([r["routes"][k][h] for r in records]) for h in range(2)]
              for k in PAIRS}
    cells = torch.tensor([r["map"] for r in records], dtype=torch.float64)
    pooled = cells.mean(0)
    pooled[..., 1:3] = cells[..., 1:3].square().mean(0).sqrt()
    terms = {name: dict(rms=_rms(r["terms"][i] for r in records),
                        mean=fmean(r["signed"][i] for r in records),
                        mean_abs=fmean(abs(r["signed"][i]) for r in records))
             for i, name in enumerate(TERMS)}
    return dict(n=len(records), levels=levels, factors=factors, routes=routes, terms=terms,
                mixed_rms=_rms(r["mixed"] for r in records), map=pooled.tolist(),
                heads=[dict(mean=fmean(v), mean_abs=fmean(map(abs, v)))
                       for v in zip(*(r["heads"] for r in records))],
                errors={k: max(r["errors"][k] for r in records)
                        for k in records[0].get("errors", {})})
