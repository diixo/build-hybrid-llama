"""Frozen sampler comparison with a posterior mixture, ADR-0021."""
from copy import deepcopy
from math import log1p
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from diffusion.binding_experiment import decode


class Model(nn.Module):
    allowed_tokens = torch.tensor([False, True, True, True])
    config = SimpleNamespace(block_size=20)

    def forward(self, tokens, attention_mask, logits_to_keep):
        assert tokens.shape == attention_mask.shape == (3, 20)
        assert logits_to_keep == 2
        z = torch.tensor([100., 1., 2., -1.]).expand(3, 2, 4).clone()
        return SimpleNamespace(logits=z)


def test_posterior_adjusts_both_current_ids_and_resets_for_each_triple():
    from tools.audit_binding_bridge import Mixture

    proxy = Mixture(Model().eval())
    for n in range(16):
        tokens = torch.ones(3, 20, dtype=torch.long)
        tokens[:, -2:] = torch.tensor([[1, 3], [3, 2], [2, 1]]).roll(n, 0)
        z = proxy(tokens, torch.ones_like(tokens, dtype=torch.bool), 2).logits
        reference = torch.tensor([100., 1., 2., -1.]).expand(3, 2, 4).clone()
        t = (8-n%8)/8
        for row in range(3):
            for slot in range(2):
                reference[row, slot, tokens[row, slot-2]] -= log1p(3*(1-t)/t)
        torch.testing.assert_close(z, reference)
    assert proxy.calls == 16


def test_raw_paths_are_replayed_before_a_paired_comparison(monkeypatch):
    from tools.audit_binding_bridge import paired

    model = Model().eval()
    prefix = torch.ones(6, 18, dtype=torch.long)
    valid = torch.ones_like(prefix, dtype=torch.bool)
    path = [[] for _ in range(8)]
    ticks = []

    def record(module, args, output):
        path[len(ticks) % 8].extend(args[0][:, -2:].tolist())
        ticks.append(1)

    with model.register_forward_hook(record):
        source = decode(model, prefix, valid, seed=42)
    path.append(source["sample"])
    old = dict(source, first=[w[0] for w in source["first"]], decode_seed=42)
    result = paired(model, prefix, valid, path, old)
    assert len(result) == 9 and result[:2] == path[:2]
    # Uniform final time s=0 recovers the original posterior prediction.
    assert result != path
    assert paired(model, prefix, valid, path, old) == result
    assert (prefix == 1).all() and valid.all() and not model._forward_hooks
    from tools import audit_binding_bridge as audit

    def wrong_first_draw(proxy, *args, **kwargs):
        alt = decode(proxy, *args, **kwargs)
        proxy.path[1][0][0] = 1+proxy.path[1][0][0] % 3
        return alt

    with monkeypatch.context() as env:
        env.setattr(audit, "decode", wrong_first_draw)
        with pytest.raises(ValueError, match="first draws"):
            paired(model, prefix, valid, path, old)
    changed = deepcopy(path)
    changed[4][2][1] = 0
    with pytest.raises(ValueError):
        paired(model, prefix, valid, changed, old)
    with pytest.raises(ValueError):
        paired(model, prefix, valid, path, dict(old, sample=path[0][:-1]))
    with pytest.raises(ValueError):
        paired(model.train(), prefix, valid, path, old)


def test_gains_losses_and_eos_require_complete_pairs():
    from tools.audit_binding_bridge import changes

    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    expected = [[1, 0], [2, 0]]*4
    a, b = deepcopy(expected), deepcopy(expected)
    a[1] = [2, 1]   # Right letter, wrong EOS.
    b[2] = [1, 1]
    a[5] = b[5] = [3, 0]
    assert changes(pairs, expected, a, b) == dict(both=1, gained=1, lost=1, neither=1)
    assert changes(pairs, expected, a, expected) == dict(both=2, gained=2, lost=0, neither=0)
    with pytest.raises(ValueError):
        changes(pairs, expected, a[:-1], b)
