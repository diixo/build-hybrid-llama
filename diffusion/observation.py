"""First-letter controls on frozen Uniform models, ADR-0016."""
import math
from typing import NamedTuple

import torch

from .binding import FAMILIES, contrasts
from .diagnose import REFERENCE_STEPS
from .sft import EOS, support
from .uniform import reverse_probs


class Pair(NamedTuple):
    i: int
    j: int
    x: int
    y: int
    low: int


def windows(tok, rows, prefix, noise):
    """Build observations from visible facts, without passing clean answers."""
    slots = len(FAMILIES)
    if prefix.shape != (len(rows), 18) or len(rows) % slots:
        raise ValueError("Expected triples with the original 18-token prefix")
    init = torch.tensor(noise)
    allowed = support(tok)
    eos = tok.token_to_id(EOS)
    if (init.shape != (slots, 2) or init.dtype != torch.long or init.min() < 0
            or init.max() >= len(allowed) or not allowed[init].all() or (init == eos).any()):
        raise ValueError("Invalid random window")
    base = init.repeat(len(rows)//slots, 1)
    obs = {a+b: base.clone() for a in "nlh" for b in "ne"}
    pairs = []
    for i, j in contrasts(rows)["key"]:
        a, b = rows[i], rows[j]
        if (i % slots != j % slots or a.family != FAMILIES[i % slots]
                or a.query+b.query != a.family or (prefix[i] != prefix[j]).nonzero().flatten().tolist() != [15]):
            raise ValueError("The two queries must differ only by the key")
        # Read letter IDs at memory positions. Lexical order is not token ID order.
        letters = prefix[i, [4, 8]].tolist()
        if (len(set(letters)) != 2 or any(v in init for v in letters)
                or any(tok.decode([v]) != " "+c for v, c in zip(letters, a.values, strict=True))):
            raise ValueError("Unexpected fact tokens or collision with initial noise")
        keys = prefix[i, [2, 6]].tolist()
        if len(set(keys)) != 2 or sorted(keys) != sorted([int(prefix[i, 15]), int(prefix[j, 15])]):
            raise ValueError("Queries do not match the displayed keys")
        x, y = (letters[keys.index(int(prefix[k, 15]))] for k in (i, j))
        low, high = (v for _, v in sorted(zip(a.values, letters)))
        pairs.append(Pair(i, j, x, y, low))
        for name, inputs in obs.items():
            if name[0] != "n":
                inputs[[i, j], 0] = low if name[0] == "l" else high
            if name[1] == "e":
                inputs[[i, j], 1] = eos
    if not pairs or len(pairs)*2 != sum(len(r.order) == 2 for r in rows):
        raise ValueError("Incomplete two-fact pairs")
    return pairs, obs


def effects(pair, low, high):
    """Records are [margin A, margin B, argmax A, argmax B, mean pair mass]."""
    xx, yy = (low, high) if pair.low == pair.x else (high, low)
    mx, nx, ax, bx, _ = xx
    my, ny, ay, by, _ = yy
    dx, dy = (mx+nx)/2, (my+ny)/2
    bx0, by0 = (mx-nx)/2, (my-ny)/2
    h, k, cross, c = (bx0-by0)/2, (dx+dy)/2, (dx-dy)/2, (bx0+by0)/2
    x, y = pair.x, pair.y
    return dict(H=h, K=k, I=cross, C=c, A_obs=max(abs(h), abs(cross)), A_key=max(abs(k), abs(cross)),
                both_seen=my < 0 and nx < 0, both_key=my > 0 and nx > 0, tie=my == 0 or nx == 0,
                always_seen=mx > 0 and nx < 0 and my < 0 and ny > 0,
                always_key=min(mx, nx, my, ny) > 0,
                full_seen=(ax, bx, ay, by) == (x, x, y, y),
                full_key=(ax, bx, ay, by) == (x, y, x, y),
                conflict_seen=int(bx == x)+int(ay == y), conflict_key=int(bx == y)+int(ay == x))


def first_hit(path, i, j, x, y):
    """Return the 1-based network call. The final sample is never an input."""
    if len(path) != REFERENCE_STEPS+1:
        raise ValueError("Expected initial window and all transitions")
    for step in range(1, REFERENCE_STEPS):
        a, b = path[step][i], path[step][j]
        if a == b and a[0] in (x, y):
            return step+1
    return None


def transition(logits, allowed, seen, target, call):
    """Measure the actual transition mode and check the analytic log odds bonus."""
    if not 1 <= call <= REFERENCE_STEPS or seen == target or not allowed[[seen, target]].all():
        raise ValueError("Invalid call or candidate IDs")
    t, s = 1-(call-1)/REFERENCE_STEPS, 1-call/REFERENCE_STEPS
    kernel = reverse_probs(logits, torch.tensor([seen]), allowed, t=t, s=s)[0]
    size = int(allowed.sum())
    clean = logits[0].double().masked_fill(~allowed, -torch.inf).softmax(-1)
    prior = (1-s)*clean + s/size
    bonus = math.log1p(size*(1-t)/(t-s))
    odds = math.log(kernel[seen]) - math.log(kernel[target])
    expected = math.log(prior[seen]) - math.log(prior[target]) + bonus
    if not math.isclose(odds, expected, abs_tol=1e-5, rel_tol=1e-6):
        raise ArithmeticError("Reverse transition differs from the log-odds identity")
    return dict(mode=int(kernel.argmax()), prob=float(kernel[seen]), bonus=bonus,
                odds=odds, error=abs(odds-expected))
