from itertools import product
from math import log

import pytest
import torch

from diffusion.objective import masked_loss


def test_oracle_weighting_excludes_forbidden_classes_and_unused_positions():
    probs = torch.tensor([.8, .99, .25, .5])
    scores = torch.stack((probs.log(), (1 - probs).log(), torch.full_like(probs, 25)), dim=1)
    logits = scores.unsqueeze(0).requires_grad_()
    x = torch.zeros(1, 4, dtype=torch.long)
    eligible = torch.ones_like(x, dtype=torch.bool)
    hidden = torch.tensor([[True, False, True, False]])
    allowed = torch.tensor([True, True, False])

    def compute(z):
        return masked_loss(z, x, eligible, hidden, torch.tensor([[.5]]), allowed)

    loss = compute(logits)
    assert loss.item() == pytest.approx(.8047189562)
    loss.backward()
    assert not logits.grad[~hidden].any()
    assert not logits.grad[..., 2].any()
    delta = torch.zeros_like(logits)
    delta[0, 2, 0] = .001
    finite_diff = (compute(logits + delta) - compute(logits - delta)) / .002
    assert finite_diff.item() == pytest.approx(logits.grad[0, 2, 0].item(), abs=1e-4)


@pytest.mark.parametrize("t", [.1, .5, .8])
def test_exact_expectation_over_all_eight_masks(t):
    p = torch.tensor([.8, .5, .25])
    z = torch.stack((p.log(), (1 - p).log()), dim=1).unsqueeze(0)
    x = torch.zeros(1, 3, dtype=torch.long)
    total = 0.
    for flags in product([False, True], repeat=3):
        k = sum(flags)
        loss = masked_loss(z, x, x == 0, torch.tensor([flags]), torch.tensor([[t]]),
                           torch.tensor([True, True]))
        total += t ** k * (1 - t) ** (3 - k) * loss.item()
    assert total == pytest.approx(-p.log().mean().item())


def test_example_normalization_and_empty_rows():
    z = torch.zeros(2, 3, 2, requires_grad=True)
    x = torch.zeros(2, 3, dtype=torch.long)
    eligible = torch.tensor([[True, False, False], [True, True, True]])
    t = torch.tensor([[.5], [1.]])
    allowed = torch.tensor([True, True])
    loss = masked_loss(z, x, eligible, eligible, t, allowed)
    assert loss.item() == pytest.approx(1.5 * log(2))
    hidden = torch.zeros_like(eligible)
    empty = masked_loss(z, x, eligible, hidden, t, allowed)
    empty.backward()
    assert empty.item() == 0. and not z.grad.any()
    hidden[1, 1] = True
    assert masked_loss(z, x, eligible, hidden, t, allowed).item() == pytest.approx(log(2) / 6)


def test_alignment_and_guards():
    x = torch.tensor([[0, 1, 0]])
    z = torch.tensor([[[0., 3.], [3., 0.], [0., 0.]]])
    eligible = x == 1
    t = torch.ones(1, 1)
    allowed = torch.tensor([True, True])
    args = z, x, eligible, eligible, t, allowed
    assert masked_loss(*args, shift=1).item() < .1
    assert masked_loss(*args).item() > 3.
    with pytest.raises(ValueError):
        masked_loss(*args, shift=1, segment_ids=torch.tensor([[0, 1, 1]]))
    with pytest.raises(ValueError):
        masked_loss(z, x, ~eligible, ~eligible, t, allowed, shift=1)
    for pos, bad in ((2, ~eligible), (2, eligible & False), (4, t * 0),
                     (4, t * 2), (4, t * float("nan")), (5, torch.tensor([True, False]))):
        invalid = list(args)
        invalid[pos] = bad
        with pytest.raises(ValueError):
            masked_loss(*invalid)
