"""Check the gradient paths and signed position contrasts on frozen models."""
from copy import deepcopy

import pytest
import torch


def test_two_score_paths_include_normalization_and_equal_value_limit():
    from tools.diagnose_decoding import gradients

    gen = torch.Generator().manual_seed(29)
    def sample(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    z, g = sample(3, 20), sample(3, 32)
    z[:, 4] = z[:, 8]
    labels = torch.tensor([0, 1, 0])
    for v in (sample(3, 1, 32).expand(-1, 20, -1), sample(3, 20, 32)):
        token, route = gradients(z, v, g, labels)
        expected = (2*labels-1)/12.
        torch.testing.assert_close(route[:, 4], expected.double(), atol=1e-8, rtol=0)
        torch.testing.assert_close(route[:, 8], -expected.double(), atol=1e-8, rtol=0)
        assert torch.count_nonzero(route) == 6
        if v.stride(1) == 0:
            assert token.abs().max() < 1e-13
        else:
            assert token.norm() > .001
        torch.testing.assert_close(token.sum(-1), torch.zeros(3, dtype=torch.float64))


def test_projection_recovers_output_and_cancels_value_bias():
    from tools.diagnose_decoding import inspect_batch
    from diffusion.real import _build
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer, support
    from diffusion.training import weight_digest

    tok = noomo_tokenizer()
    m = _build("uniform_diffusion", tok, support(tok), 17).eval().requires_grad_(False)
    held = comparison_data(tok)[1]["held"][1].batch
    x = held.tokens[-3:].clone()
    target = x[:, -2:].clone()
    x[:, -2:] = 335
    state = weight_digest(m)
    result = inspect_batch(m, x, target)
    assert weight_digest(m) == state
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    ref = m(x, held.valid[-3:], logits_to_keep=2).logits
    assert result["first"] == ref.masked_fill(~support(tok), -torch.inf).argmax(-1).tolist()
    assert result["terms"].shape == (3, 20, 64)
    assert result["weights"].shape == (3, 2, 20)
    # Independent readout of dCE / d(output), then apply the projection and
    # softmax in a separate differentiable graph for the first head.
    layer = m.transformer.h[1].attn
    taps, outputs = [], []

    def output_hook(module, inputs, out):
        outputs.append(out.detach().requires_grad_())
        return outputs[-1]

    with layer.c_attn.register_forward_hook(lambda mod, args, out: taps.append(out)), \
            layer.c_proj.register_forward_hook(output_hook):
        actual = m(x, held.valid[-3:], logits_to_keep=2).logits
    loss = (actual[:, :, support(tok)].logsumexp(-1) - actual.gather(-1, target[..., None]).squeeze(-1))
    upstream, = torch.autograd.grad(loss.sum()/6, outputs[0])
    q, k, v = [a.reshape(3, 20, 2, 32).transpose(1, 2) for a in taps[0].chunk(3, -1)]
    q, k = (layer.rope.apply_rotary(a, 20)[:, 0].double() for a in (q, k))
    z = ((q[:, 18:19] @ k.transpose(1, 2)).squeeze(1)/32**.5).requires_grad_()
    selected = (z.softmax(-1).unsqueeze(1) @ v[:, 0].double()).squeeze(1)
    y = selected @ layer.c_proj.weight[:, :32].double().T
    derivative, = torch.autograd.grad((upstream[:, 18]*y).sum(), z)
    torch.testing.assert_close(result["token"], derivative.norm(dim=-1), rtol=5e-5, atol=1e-8)
    altered = deepcopy(m)
    altered.transformer.h[1].attn.c_attn.bias[128:].add_(.25)
    changed = inspect_batch(altered, x, target)
    torch.testing.assert_close(changed["terms"], result["terms"], atol=3e-7, rtol=1e-5)
    assert not m.transformer.h[1].attn.c_attn._forward_hooks
    assert not m.transformer.h[1].attn.c_proj._forward_hooks
    with pytest.raises(ValueError):
        inspect_batch(m.train(), x, target)


def test_grouped_contrast_uses_answer_sign_and_sums_vectors_before_norms():
    from tools.diagnose_decoding import components
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer
    rows, _ = comparison_data(noomo_tokenizer())[1]["held"]
    rows = [r for r in rows if len(r.order) == 2]
    parts = torch.zeros(len(rows), 20, 3, dtype=torch.float64)
    for i, row in enumerate(rows):
        sign = 1 if row.values[row.order.index(row.query)] == min(row.values) else -1
        parts[i, 2, 0], parts[i, 8, 0] = sign, -sign
        parts[i, 15, 1], parts[i, 18, 2] = -3*sign, 4*sign
    out = components(rows, parts, parts.sum(1)+10)
    assert out == {"keys": 1., "values": 1., "question": 3., "window": 4., "other": 0., "total": 5.}
    with pytest.raises(ValueError):
        components(rows[:-1], parts[:-1], parts[:-1].sum(1))
    with pytest.raises(ArithmeticError):
        components(rows, parts, parts.sum(1)*2)


def test_exact_two_way_derivative_survives_softplus_linear_tail():
    from tools.diagnose_decoding import gradients
    z = torch.zeros(3, 20, dtype=torch.float64)
    z[:, 8] = 21.
    v = torch.zeros(3, 20, 32, dtype=z.dtype)
    token, direct = gradients(z, v, v[:, 0], torch.zeros(3, dtype=torch.long))
    assert not token.any()
    assert 0 < 1/6-direct[0, 8].item() < 4e-10
    assert direct[0, 4].item() == pytest.approx(-direct[0, 8].item(), abs=1e-15)
