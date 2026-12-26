"""Numerical controls for the retrospective CE bridge comparison."""
from math import log

import pytest
import torch


@pytest.mark.parametrize("t,s", [(1., .5), (.5, .25), (.5, 0.), (.125, 0.)])
def test_adjusted_ce_bridge_matches_explicit_marginalization(t, s):
    from tools.audit_ce_bridge import loo_logits
    from diffusion.uniform import reverse_probs

    allowed = torch.tensor([False, True, True])
    observed = torch.tensor([1])
    logits = torch.tensor([[100., log(.75), log(.25)]])
    posterior = torch.tensor([.75, .25])
    # Enumerate both possible original symbols and apply Bayes to each separately.
    retain = (1 - t) / (1 - s)
    likelihood = torch.tensor([(1 + retain) / 2, (1 - retain) / 2])
    joint = ((1 - s) * torch.eye(2) + s / 2) * likelihood
    expected = posterior @ (joint / joint.sum(1, keepdim=True))
    adjusted = loo_logits(logits, observed, allowed, t)
    result = reverse_probs(adjusted, observed, allowed, t=t, s=s)
    torch.testing.assert_close(result[0, 1:], expected)
    assert result[0, 0] == 0 and logits[0, 1] == log(.75)
    if t == 1:
        torch.testing.assert_close(adjusted, logits)
    if t == .5 and s == 0:
        raw = reverse_probs(logits, observed, allowed, t=t, s=s)
        torch.testing.assert_close(raw, torch.tensor([[0., .9, .1]]))


def test_pairs_require_both_correct_answers_with_the_same_draw():
    from tools.audit_ce_bridge import paired

    pairs = [("a", "b")]
    assert paired({"a"}, {"a"}, pairs) == 0
    assert paired({"a"}, {"b"}, pairs) == 1
    assert paired({"a", "b"}, {"a", "b"}, pairs) == 2
