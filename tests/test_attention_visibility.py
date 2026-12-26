import pytest
import torch

from modeling_gptr import Block, CausalSelfAttention, GPTConfig


def attention(heads, sdpa):
    module = CausalSelfAttention(GPTConfig(
        n_embd=4, n_head=heads, block_size=8, flash_attn=sdpa, attention_bias=False,
    ))
    with torch.no_grad():
        module.c_attn.weight.zero_()
        module.c_attn.weight[8:].copy_(torch.eye(4))
        module.c_proj.weight.copy_(torch.eye(4))
    return module


@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("sdpa", [False, True])
def test_visible_keys_have_uniform_weight_and_padding_is_inert(heads, sdpa):
    attn = attention(heads, sdpa)
    x = torch.tensor([99., 2., 8., 12., 99.]).view(1, 5, 1).expand(1, 5, 4).requires_grad_()
    valid = torch.tensor([[0, 1, 1, 1, 0]])
    segments = torch.tensor([[0, 0, 0, 1, 1]])
    causal = attn(x, valid, segment_ids=segments)
    full = attn(x, valid, segment_ids=segments, causal=False)
    torch.testing.assert_close(causal[0, :, 0], torch.tensor([0., 2., 5., 12., 0.]))
    torch.testing.assert_close(full[0, :, 0], torch.tensor([0., 5., 5., 12., 0.]))
    (causal + full).sum().backward()
    assert x.grad.isfinite().all()
    assert not x.grad[:, [0, -1]].any()


@pytest.mark.parametrize("sdpa", [False, True])
def test_single_head_can_run_without_padding(sdpa):
    attn = attention(1, sdpa)
    x = torch.tensor([2., 8.]).view(1, 2, 1).expand(1, 2, 4)
    torch.testing.assert_close(attn(x)[0, :, 0], torch.tensor([2., 5.]))
    torch.testing.assert_close(attn(x, causal=False)[0, :, 0], torch.tensor([5., 5.]))


def test_projection_bias_does_not_reactivate_padding():
    attn = CausalSelfAttention(GPTConfig(n_embd=4, n_head=2, block_size=8, attention_bias=True))
    with torch.no_grad():
        attn.c_proj.bias.fill_(1)
    x = torch.ones(1, 3, 4)
    assert not attn(x, torch.tensor([[0, 1, 0]]))[:, [0, 2]].any()
    with pytest.raises(ValueError):
        attn(x, torch.zeros(1, 3))
    with pytest.raises(ValueError):
        attn(x, torch.ones(1, 2))
    with pytest.raises(ValueError):
        attn(x, segment_ids=torch.ones(1, 2))


def test_block_default_causality_and_backend_parity():
    torch.manual_seed(21)
    config = dict(n_embd=8, n_head=2, block_size=8, n_layer=1)
    manual = Block(GPTConfig(**config, flash_attn=False))
    sdpa = Block(GPTConfig(**config, flash_attn=True))
    state = manual.state_dict()
    state.pop("attn.bias")  # legacy causal buffer in the manual checkpoint
    sdpa.load_state_dict(state)
    x = torch.randn(2, 4, 8)
    valid = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1]])
    changed = x.clone()
    changed[:, 2] *= -1
    for block in (manual, sdpa):
        torch.testing.assert_close(block(x, valid)[:, 1], block(changed, valid)[:, 1])
        assert not torch.allclose(block(x, valid, causal=False)[:, 1],
                                  block(changed, valid, causal=False)[:, 1])
    for causal in (True, False):
        torch.testing.assert_close(manual(x, valid, causal=causal), sdpa(x, valid, causal=causal))
