"""Project just the required suffix for large-vocabulary SFT."""
import pytest
import torch

from modeling_diffusion import UniformDiffusionTransformer
from modeling_gptr import GPTRForCausalLM


@pytest.mark.parametrize("cls", [GPTRForCausalLM, UniformDiffusionTransformer])
def test_suffix_projection_preserves_logits_and_gradients(cls):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = cls(n_layer=1, n_head=2, n_embd=16, block_size=12, vocab_size=19,
                    pad_token_id=0, eos_token_id=1)
    tokens = torch.tensor([[0, 2, 3, 4], [1, 3, 4, 2]])
    reference = model(tokens, tokens != 0).logits[:, -2:]
    reference.square().sum().backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    widths = []
    model.lm_head.register_forward_pre_hook(lambda _, args: widths.append(args[0].size(1)))
    result = model(tokens, tokens != 0, logits_to_keep=2).logits
    assert widths == [2]
    torch.testing.assert_close(result, reference)
    result.square().sum().backward()
    torch.testing.assert_close([p.grad for p in model.parameters()], grads)
    for invalid in (-1, 5, 1.5):
        with pytest.raises(ValueError):
            model(tokens, logits_to_keep=invalid)
    if cls is GPTRForCausalLM:
        with pytest.raises(ValueError):
            model(tokens, labels=tokens, logits_to_keep=2)
