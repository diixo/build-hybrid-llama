import pytest
import torch

from diffusion.noise import corrupt


def test_forward_endpoints_preserve_prompt_padding_and_input():
    tokens = torch.tensor([[1, 2, 3, 0], [1, 2, 3, 0]])
    valid = tokens != 0
    eligible = tokens > 1
    t = torch.tensor([[0.], [1.]])
    noisy, hidden, times = corrupt(tokens, valid, eligible, mask_id=4, times=t)
    assert noisy.tolist() == [[1, 2, 3, 0], [1, 4, 4, 0]]
    assert torch.equal(times, t)
    assert torch.equal(hidden, noisy == 4)
    assert tokens[1, 2] == 3


def test_independent_corruption_uses_one_time_per_example():
    tokens = torch.ones(2, 20000, dtype=torch.long)
    valid = tokens.bool()
    def sample():
        return corrupt(tokens, valid, valid, mask_id=2, times=torch.tensor([[0.2], [0.8]]),
                       generator=torch.Generator().manual_seed(81))
    _, hidden, _ = sample()
    assert torch.equal(hidden, sample().hidden)
    torch.testing.assert_close(hidden.float().mean(1), torch.tensor([0.2, 0.8]), atol=.012, rtol=0)
    auto = corrupt(tokens, valid, valid, mask_id=2, generator=torch.Generator().manual_seed(5))
    assert auto.times.shape == (2, 1)
    assert ((auto.times >= 1e-3) & (auto.times <= 1)).all()


def test_corruption_rejects_invalid_targets_and_time():
    x = torch.tensor([[1, 2, 0]])
    valid = x > 0
    for eligible in (~valid, torch.zeros_like(valid)):
        with pytest.raises(ValueError):
            corrupt(x, valid, eligible, mask_id=3)
    for t in (float("nan"), -.1, 1.01):
        with pytest.raises(ValueError):
            corrupt(x, valid, valid, mask_id=3, times=torch.tensor([[t]]))
    with pytest.raises(ValueError):
        corrupt(x, valid, valid, mask_id=2)
