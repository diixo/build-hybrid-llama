"""Replay the frozen archive, including the invisible-question control."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Identity()
        self.mlp = nn.Identity()

    def forward(self, x):
        a = self.attn(x[:, 15:16].expand_as(x))
        return x+a+self.mlp(x*0)


class Probe(nn.Module):
    def __init__(self, leak=False):
        super().__init__()
        self.leak = leak
        self.transformer = nn.ModuleDict(dict(h=nn.ModuleList([Block(), Block()]),
                                              ln_f=nn.Identity()))
        self.transformer.ln_f.eps = 0.
        self.transformer.ln_f.weight = nn.Parameter(torch.ones(2))
        self.lm_head = nn.Linear(2, 5, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[4, 0] = 1
        self.allowed_tokens = torch.ones(5, dtype=torch.bool)
        self.eval().requires_grad_(False)

    def forward(self, tokens, attention_mask, logits_to_keep):
        assert logits_to_keep == 2 and not torch.is_grad_enabled()
        hidden = torch.stack((tokens*attention_mask, tokens if self.leak else tokens*attention_mask), -1)
        x = hidden.to(self.lm_head.weight.dtype)
        for layer in self.transformer.h:
            x = layer(x)
        out = self.transformer.ln_f(x[:, -2:])
        return SimpleNamespace(logits=self.lm_head(out))


def inputs():
    prefix = torch.zeros(24, 18, dtype=torch.long)
    prefix[2::3, 15] = torch.tensor([1]*4+[3]*4)
    row = dict(rows=list(range(2, 24, 3)), key=["EF", 4, 1, 2, 3],
               g=[5.]*4+[11.]*4, top=[4]*8)
    return prefix, torch.ones_like(prefix, dtype=torch.bool), row


def test_hooks_keep_original_slot_and_reject_invisible_leaks_even_with_equal_logits():
    from tools.audit_signal import capture

    model = Probe()
    prefix, valid, row = inputs()
    x, g, top = capture(model, prefix, valid, row)
    assert g == row["g"] and top == row["top"]
    assert x["input"].tolist() == [[2., 2.]]*8
    assert x["attention1"][:, 0].tolist() == [1.]*4+[3.]*4
    assert x["block1"][:, 0].tolist() == [3.]*4+[5.]*4
    assert x["attention2"][:, 0].tolist() == [2.]*4+[6.]*4
    assert x["normalized"][:, 0].tolist() == g
    assert valid.all() and not any(m._forward_hooks for m in model.modules())
    leaked = Probe(True)
    with pytest.raises(ValueError, match="hidden"):
        capture(leaked, prefix, valid, row)
    assert not any(m._forward_hooks for m in leaked.modules())
    model.train()
    with pytest.raises(ValueError, match="frozen"):
        capture(model, prefix, valid, row)
    assert not any(m._forward_hooks for m in model.modules())


def test_exact_replay_checks_top_gaps_and_first_membership():
    from tools.audit_signal import replay, first

    assert first(dict(refs=[[100, 2, 1, 2], [101, 1, 1, 2]]))
    assert not first(dict(refs=[[100, 3, 1, 2]]))
    prefix, valid, row = inputs()
    for key in ("top", "g"):
        bad = dict(row, **{key: row[key][:-1]+[0]})
        with pytest.raises(ValueError, match="0018"):
            replay(Probe(), prefix, valid, bad)


def test_replay_checks_the_double_copy_with_real_rmsnorm():
    from copy import deepcopy
    from math import sqrt
    from modeling_gptr import RMSNorm
    from tools.audit_signal import replay

    model = Probe()
    model.transformer.ln_f = RMSNorm(2, eps=1.).eval().requires_grad_(False)
    prefix, valid, row = inputs()
    prefix[2::3, 15] = torch.tensor([1, 1, 2, 2, 3, 3, 3, 3])
    values = torch.tensor([5., 5., 8., 8., 11., 11., 11., 11.])
    row["g"] = (values/torch.sqrt(values.square()+1)).tolist()
    ordinary = replay(model, prefix, valid, row)
    assert "precision" not in ordinary
    precise = deepcopy(model).double()
    result = replay(model, prefix, valid, row, precise)
    expected = (5/sqrt(26)-8/sqrt(65))/4
    difference = abs(result["qb"]-expected)
    assert 0 < difference < 1e-6
    assert result["precision"] == pytest.approx(dict(
        qb=difference, normalized=sqrt(2)*difference, block1=0., block2=0.), abs=1e-13)
    assert model.lm_head.weight.dtype == torch.float32


def test_precision_uses_paired_contrasts_not_just_vector_lengths():
    from tools.audit_signal import capture, sensitivity

    x, g, _ = capture(Probe(), *inputs())
    y = {k: v.double() for k, v in x.items()}
    y["block1"][0, 1] += .25
    z = sensitivity(x, g, y, g[:-1]+[g[-1]-.125])
    assert z["block1"] == pytest.approx(.25/8)
    assert z["normalized"] == z["block2"] == 0
    assert z["qb"] == pytest.approx(.125/8)


def test_signal_pins_factors_archive_and_checks_distinct_first_inputs(monkeypatch):
    from tools import audit_signal as audit

    models, rows, _ = audit.reference()
    assert len(models) == 6 and len(rows) == 4023
    held = [t for t in rows if t["split"] == "held" and audit.first(t)]
    assert len(held) == 810
    assert len({tuple(r["key"]) for r in held}) == 135
    with monkeypatch.context() as env:
        env.setattr(audit, "SOURCE_SHA256", "0"*64)
        with pytest.raises(ValueError, match="report"):
            audit.reference()
    with monkeypatch.context() as env:
        read = Path.read_bytes
        env.setattr(Path, "read_bytes", lambda p: b"[]" if p == audit.SOURCE/"trials.jsonl" else read(p))
        with pytest.raises(ValueError, match="trials"):
            audit.reference()
