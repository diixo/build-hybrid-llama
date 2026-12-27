"""Replay constraints for the second bidirectional attention branch."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from modeling_diffusion import UniformDiffusionTransformer


def example():
    from tools.audit_factors import measure

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(321)
        model = UniformDiffusionTransformer(n_layer=2, n_head=2, n_embd=8, block_size=20,
                                            vocab_size=32, bos_token_id=0, eos_token_id=0,
                                            pad_token_id=31, attention_bias=True, use_rope=True)
        a = model.transformer.h[1].attn
        a.c_attn.weight.data.mul_(8)
        a.c_attn.bias.data.uniform_(-.2, .2)
        a.c_proj.bias.data.uniform_(-.25, .25)
    model.eval().requires_grad_(False)
    prefix = torch.arange(18)[None].repeat(24, 1)
    prefix[2::3, 15] = torch.tensor([7]*4+[19]*4)
    prefix[2::3, 4] = torch.tensor([25, 5, 25, 5]*2)
    prefix[2::3, 2] = torch.tensor([7, 19, 19, 7]*2)
    valid = torch.ones_like(prefix, dtype=torch.bool)
    row = dict(rows=list(range(2, 24, 3)), key=["EF", 25, 5, 2, 3])
    row["g"], row["top"] = measure(model, prefix, valid, row["rows"], [2, 3], 25, 5)
    return model, prefix, valid, row


def test_two_heads_reconstruct_sdpa_rope_and_both_window_positions():
    from tools.audit_attention import inspect
    from tools.audit_signal import replay

    model, prefix, valid, row = example()
    ref = replay(model, prefix, valid, row)
    result = inspect(model, prefix, valid, row, ref)
    assert max(result["errors"].values()) < 1e-6
    assert result["lengths"]["qb"][2] == pytest.approx(ref["branches"][2], abs=1e-7)
    assert sum(result["heads"]) == pytest.approx(ref["pieces"][2], abs=1e-7)
    assert max(inspect(deepcopy(model).double(), prefix, valid, row)["errors"].values()) < 1e-12
    assert valid.all() and not any(m._forward_hooks for m in model.modules())
    a = model.transformer.h[1].attn
    qkv = []
    with a.c_attn.register_forward_hook(lambda m, args, y: qkv.append(y[2].clone())):
        replay(model, prefix, valid, row)
    # Direct RoPE rotation via the model at every position. Check both head maps.
    q, k, v = [z.reshape(8, 20, 2, 4).transpose(1, 2) for z in torch.stack(qkv[:8]).chunk(3, -1)]
    q = a.rope.apply_rotary(q, 20).double()
    k = a.rope.apply_rotary(k, 20).double()
    weights = ((q @ k.transpose(-1, -2))/2).softmax(-1)[:, :, 18]
    from tools.audit_signal import capture

    states, _, _ = capture(model, prefix, valid, row)
    norm = model.transformer.ln_f
    scale = (states["block2"].double().square().mean(1)+norm.eps).rsqrt().mean()
    weight = model.lm_head.weight.double()
    d = scale*norm.weight.double()*(weight[25]-weight[5])
    for h in range(2):
        z = (weights[:, h, :, None]*v[:, h].double()).sum(1)
        diff = z[:4]-z[4:]
        qb = (diff[0]+diff[1]-diff[2]-diff[3])/8
        projection = d @ a.c_proj.weight[:, 4*h:4*h+4].double() @ qb
        assert result["heads"][h] == pytest.approx(projection.item(), abs=1e-13)
        assert [x[0] for x in result["map"][h]] == pytest.approx(weights[:, h].mean(0).tolist(), abs=1e-12)
        assert min(x[0] for x in result["map"][h][-2:]) > 0
    for key in ("branches", "pieces"):
        bad = deepcopy(ref)
        bad[key][2] += .01
        with pytest.raises(ArithmeticError):
            inspect(model, prefix, valid, row, bad)
    with pytest.raises(ValueError, match="0018"):
        inspect(model, prefix, valid, dict(row, g=[1.]*8), ref)
    model.train()
    with pytest.raises(ValueError, match="frozen"):
        inspect(model, prefix, valid, row, ref)
    assert not any(m._forward_hooks for m in model.modules())


def test_hidden_control_rejects_unmasked_keys_and_value_leaks():
    from tools.audit_attention import hidden

    a = torch.full((8, 2, 20), 1/19, dtype=torch.float64)
    a[:, :, 15] = 0
    u = torch.ones(8, 2, 20, 4, dtype=torch.float64)
    u[0, :, 15] = 7  # Invisible raw values need not match.
    y = torch.ones(8, 4, dtype=torch.float64)
    hidden(a, u, y)
    with pytest.raises(ValueError):
        hidden(a+1e-6, u*0, y)
    change = a.clone()
    change[0, 0, 3] += .01
    with pytest.raises(ValueError):
        hidden(change, u*0, y)
    u[0, :, 4] += .01
    with pytest.raises(ValueError):
        hidden(a, u, y)
    y[0, 0] = 2
    with pytest.raises(ValueError):
        hidden(a, u*0, y)


def test_attention_archive_pins_rows_and_checks_fp64_scope(monkeypatch):
    from tools import audit_attention as audit

    models, joined, _ = audit.reference()
    assert len(joined) == 4023 and len(models) == 6
    assert sum(audit.primary(r) for r, ref in joined) == 810
    assert all(r["key"] == ref["key"] for r, ref in joined)
    with monkeypatch.context() as env:
        env.setattr(audit, "SOURCE_SHA256", "f"*64)
        with pytest.raises(ValueError, match="report"):
            audit.reference()
    with monkeypatch.context() as env:
        read = Path.read_bytes
        env.setattr(Path, "read_bytes", lambda p: b"[]" if p == audit.SOURCE/"trials.jsonl" else read(p))
        with pytest.raises(ValueError, match="trials"):
            audit.reference()


def test_precision_replays_only_initial_held_records(monkeypatch):
    from tools import audit_attention as audit

    model, prefix, valid, row = example()
    precise = deepcopy(model).double()
    calls = []

    def check(m, *args):
        calls.append(m.lm_head.weight.dtype)
        return dict(net=len(calls))

    monkeypatch.setattr(audit, "inspect", check)
    row.update(split="held", refs=[[123, 5], [111, 1]])
    assert audit.replay(model, precise, prefix, valid, row, {}) == dict(net=1, double=dict(net=2))
    row["split"] = "common"
    assert audit.replay(model, precise, prefix, valid, row, {}) == dict(net=3)
    row.update(split="held", refs=[[111, 3]])
    assert audit.replay(model, precise, prefix, valid, row, {}) == dict(net=4)
    assert calls == [torch.float32, torch.float64, torch.float32, torch.float32]
