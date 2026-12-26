"""Analytic oracles and sampler parity for the frozen-weight binding probe."""
import math
from types import SimpleNamespace

import pytest
import torch


def test_pair_decomposition_and_strict_query_switch():
    from tools.audit_binding import log_panel, pair_metrics

    allowed = torch.tensor([False, True, True, True, True])
    # A large forbidden score, and an allowed letter that wins outside the pair.
    scores = torch.tensor([[99, 2, 0, 5, 0], [99, 1, 0, 5, 0]], dtype=torch.float64)
    left, right = log_panel(scores, allowed, [1, 2, 3])
    z = math.exp(2) + 2 + math.exp(5)
    assert math.exp(left[1]) == pytest.approx(math.exp(2)/z, rel=1e-12)
    assert math.exp(left[3]) > math.exp(left[1])
    r = pair_metrics(left, right, 1, 2)
    assert r["D"] == pytest.approx(.5)
    assert r["abs_B"] == pytest.approx(1.5)
    assert r["positive"] and not r["both"]
    assert r["choice_nll"] == pytest.approx((math.log1p(math.exp(-2))+math.log1p(math.exp(1)))/2)
    assert r["nll"] == pytest.approx(-(left[1] + right[2])/2)
    assert r["nll"] == pytest.approx(r["outside_nll"] + r["choice_nll"])
    assert r == pair_metrics(right, left, 2, 1)
    assert not pair_metrics(left, {1: -1., 2: -1.}, 1, 2)["both"]
    assert pair_metrics(left, {1: -5., 2: -4.}, 1, 2)["both"]
    close = pair_metrics({1: -1500., 2: -3000.}, {1: -1700., 2: -2800.}, 1, 2)
    assert close["nll"] == 2150 and close["choice_nll"] == 550
    with pytest.raises(ValueError):
        log_panel(scores, allowed, [0, 1])
    scores[1, 2] = torch.nan
    with pytest.raises(ValueError):
        log_panel(scores, allowed, [1, 2])


def test_uniform_endpoints_are_not_clean_argmax_rules():
    from diffusion.uniform import reverse_probs

    # The final mode can change even for the same clean distribution.
    allowed = torch.tensor([False, True, True, True])
    z = torch.tensor([2])
    logits = torch.tensor([[500., math.log(.6), math.log(.1), math.log(.3)]])
    first = reverse_probs(logits, z, allowed, t=1., s=7/8)
    p = torch.tensor([[0., .6, .1, .3]])
    torch.testing.assert_close(first, p/8 + allowed.float()*7/24)
    last = reverse_probs(logits, z, allowed, t=1/8, s=0.)
    target = torch.tensor([[0., .6, 2.2, .3]])
    torch.testing.assert_close(last, target / target.sum())
    assert last.argmax().item() == 2


def test_probe_replays_all_calls_and_rejects_archive_mismatch():
    from tools.audit_binding import observe
    from diffusion.binding_experiment import decode

    class Tiny(torch.nn.Module):
        config = SimpleNamespace(block_size=12)
        allowed_tokens = torch.tensor([False, True, True, True, True, True])

        def forward(self, tokens, attention_mask, logits_to_keep):
            scores = torch.nn.functional.one_hot(tokens[:, -logits_to_keep:], 6).float() * 2
            scores[:, :, 0] = 100.
            return SimpleNamespace(logits=scores)

    net = Tiny().eval()
    x = torch.tensor([[1], [2], [3], [4], [5], [1]])
    valid = x.ne(0)
    ref = decode(net, x, valid, seed=105)
    state = torch.random.get_rng_state()
    got = observe(net, x, valid, 105, list(range(1, 6)), ref)
    assert len(got["clean"]) == len(got["draw"]) == 8
    assert got["clean"][0] == ref["first"] and got["draw"][-1] == ref["sample"]
    assert got["clean"][1:] == got["draw"][:-1]
    assert got["mode"] == got["clean"][-1]
    assert [max(r, key=r.get) for r in got["logp"]] == [w[0] for w in ref["noise"]]*2
    assert torch.equal(state, torch.random.get_rng_state())
    for key in ("sample", "first", "noise"):
        with pytest.raises(ValueError, match="archive"):
            observe(net, x, valid, 105, [1, 2], {**ref, key: []})
        assert not net._forward_hooks

    class NearlyFlat(Tiny):
        def forward(self, tokens, attention_mask, logits_to_keep):
            logits = torch.zeros((*tokens[:, -logits_to_keep:].shape, 6))
            logits[:, :, 1] = .2
            return SimpleNamespace(logits=logits)

    flat = NearlyFlat().eval()
    ref = decode(flat, x, valid, seed=105)
    got = observe(flat, x, valid, 105, list(range(1, 6)), ref)
    # At t=1/8 the observed ID gets a likelihood ratio of 36, exceeding exp(.2).
    assert got["clean"][-1] == [[1, 1]] * len(x)
    assert got["mode"] == got["draw"][-2] != got["clean"][-1]
