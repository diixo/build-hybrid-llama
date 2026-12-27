"""First appearance of either displayed letter in Uniform generation (ADR-0017)."""
from math import isclose, log
from typing import NamedTuple

import torch

from .diagnose import REFERENCE_STEPS


class Readout(NamedTuple):
    g: float
    top: int
    px: float
    py: float
    po: float
    mode: int
    qx: float
    qy: float
    error: float
    log_error: float
    sum32: float
    ideal_error: float
    ideal_log_error: float


def entry(path, pair, eos):
    """Track each at-risk input, even when the first candidate never appears."""
    i, j, x, y, _ = pair
    letters = (x, y)
    if (len(path) != REFERENCE_STEPS+1 or x == y or i == j
            or any(path[0][row][0] in letters for row in (i, j))):
        raise ValueError("Expected a noise start and all transitions")
    steps = []
    first, outcome, retained = None, "none", None
    for k in range(1, REFERENCE_STEPS+1):
        shared = path[k-1][i] == path[k-1][j]
        a, b = path[k][i][0], path[k][j][0]
        # Last two fields will hold the original network and kernel readouts.
        steps.append([shared, a, b, None, None])
        if a not in letters and b not in letters:
            continue
        first = k
        if a == b:
            outcome = "same"
            if k < REFERENCE_STEPS:
                retained = all(w[i][0] == w[j][0] == a for w in path[k+1:])
        elif a not in letters or b not in letters:
            outcome = "one"
        else:
            outcome = "correct" if (a, b) == letters else "reversed"
        break
    exact = path[-1][i] == [x, eos] and path[-1][j] == [y, eos]
    return dict(pair=pair[:4], step=first, outcome=outcome, exact=exact, retained=retained, steps=steps)


def candidate_probabilities(px, py, po, mass, size, k):
    """Evaluate the unseen-ID law allowing for the measured sum of the softmax."""
    r = 1-k/REFERENCE_STEPS
    a, b, c = ((1-r)*v+r/size for v in (px, py, po))
    den = (1-r)*mass+r+size*(k-1)*c
    return a/den, b/den


def readout(logits, posterior, allowed, o, x, y, k):
    """Compare the full-vocabulary FP32 kernel to the analytic law for two unseen IDs."""
    if (not 1 <= k <= REFERENCE_STEPS or len({o, x, y}) != 3
            or min(o, x, y) < 0 or max(o, x, y) >= len(allowed) or not allowed[[o, x, y]].all()):
        raise ValueError("Expected two distinct candidates and an observation outside them")
    scores = logits.double().masked_fill(~allowed, -torch.inf)
    px, py, po = scores.softmax(-1)[[x, y, o]].tolist()
    qx, qy = posterior[[x, y]].tolist()
    g = float(scores[x]-scores[y])
    size = int(allowed.sum())
    ideal_x, ideal_y = candidate_probabilities(px, py, po, 1., size, k)
    # The native FP32 softmax can sum to slightly less or more than one.
    native = scores.float().softmax(-1)
    mass = float(native.double().sum())
    expected_x, expected_y = candidate_probabilities(*native[[x, y, o]].tolist(), mass, size, k)
    if not (qx > 0 and qy > 0 and isclose(qx, expected_x, rel_tol=2e-5)
            and isclose(qy, expected_y, rel_tol=2e-5)):
        raise ArithmeticError("Unseen candidate mass differs from the analytic kernel")
    diff = log(qx)-log(qy)
    log_error = abs(diff-(log(expected_x)-log(expected_y)))
    if (log_error > 2e-5 or abs(diff) > abs(g)+2e-5
            or (diff*g < 0 and abs(diff) > 2e-5)):
        raise ArithmeticError("Unseen candidate log odds violate the contraction bound")
    return Readout(g, int(scores.argmax()), px, py, po, int(posterior.argmax()), qx, qy,
                   max(abs(qx-expected_x), abs(qy-expected_y)), log_error, mass,
                   max(abs(qx-ideal_x), abs(qy-ideal_y)), abs(diff-(log(ideal_x)-log(ideal_y))))


def bounds(u, v):
    """Any coupling, a hypothetical independent draw, and the upper bound."""
    return max(0., u+v-1), u*v, min(u, v)
