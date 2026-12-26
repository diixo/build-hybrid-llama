"""Independent scalar checks for pure uniform GIDD and its reverse kernel."""
from math import log
from types import SimpleNamespace

import pytest
import torch

from auto_config import AutoConfigModel


@pytest.fixture(autouse=True)
def fixed_cpu_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        yield


def test_registry_recognizes_uniform_without_changing_legacy_default():
    cls = AutoConfigModel._resolve_model_class("UniformDiffusionTransformer")
    assert cls.__name__ == "UniformDiffusionTransformer"
    assert AutoConfigModel._resolve_model_class(None).__name__ == "GPTRForCausalLM"


def test_uniform_checkpoint_no_mask_and_no_cross_loading(tmp_path):
    from modeling_diffusion import (DiffusionTransformer, UniformDiffusionConfig,
                                    UniformDiffusionTransformer)

    cfg = UniformDiffusionConfig(vocab_size=8, pad_token_id=0, eos_token_id=1, excluded_ids=(3,),
                                 n_layer=1, n_head=2, n_embd=8, block_size=8)
    model = UniformDiffusionTransformer(cfg)
    assert isinstance(model, DiffusionTransformer)
    assert "mask_token_id" not in cfg.to_dict()
    assert model.get_input_embeddings().num_embeddings == 8
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight
    assert model.allowed_tokens.tolist() == [False, True, True, False, True, True, True, True]
    x = torch.tensor([[1, 4, 2]])
    assert not torch.equal(model(x).logits[:, 1], model(torch.tensor([[1, 4, 6]])).logits[:, 1])
    model.save_pretrained(tmp_path)
    loaded = AutoConfigModel.from_pretrained(tmp_path, local_files_only=True)
    assert type(loaded) is UniformDiffusionTransformer
    torch.testing.assert_close(loaded(x).logits, model(x).logits)
    path = tmp_path / "model.pt"
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["architecture"] = "MaskedDiffusionTransformer"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="architecture"):
        AutoConfigModel.from_pretrained(path)


def test_corruption_endpoints_frequency_and_uniform_self_replacement():
    from diffusion.uniform import corrupt_uniform

    x = torch.full((3, 12002), 2, dtype=torch.long)
    x[:, :2] = torch.tensor([0, 4])
    allowed = torch.tensor([False, True, True, True, False])
    rates = torch.tensor([[0.], [.6], [1.]])
    def draw():
        return corrupt_uniform(x, x != 0, x == 2, allowed, times=rates,
                               generator=torch.Generator().manual_seed(101))
    noisy, times = draw()
    assert torch.equal(noisy, draw().tokens) and torch.equal(times, rates)
    assert torch.equal(noisy[:, :2], x[:, :2])
    assert torch.equal(noisy[0], x[0])
    assert allowed[noisy[:, 2:]].all()
    for row, expected in [(1, [.2, .6, .2]), (2, [1/3] * 3)]:
        freq = noisy[row, 2:].bincount(minlength=4)[1:].float() / 12000
        torch.testing.assert_close(freq, torch.tensor(expected), atol=.018, rtol=0)
    # With identical random numbers, full noise reveals nothing about the target.
    other = x.clone()
    other[:, 2:] = 1
    alt = corrupt_uniform(other, x != 0, x == 2, allowed, times=rates,
                          generator=torch.Generator().manual_seed(101))
    assert torch.equal(noisy[-1], alt.tokens[-1])


def _scalar_loss(clean, seen, prob, t):
    # Scaling Behavior of Discrete Diffusion LMs, eq. 5 with p(lambda)=1.
    base = t / len(prob)
    q = [base + (1 - t) * (j == clean) for j in range(len(prob))]
    pred = [base + (1 - t) * p for p in prob]
    kl = sum(a * log(a / b) for a, b in zip(q, pred))
    ratio = q[seen] / pred[seen]
    return base / q[seen] * (kl + ratio - 1 - log(ratio))


def test_gidd_loss_matches_scalar_including_unchanged_tokens():
    from diffusion.uniform import gidd_loss

    x = torch.tensor([[0, 1, 2], [1, 2, 0]])
    noisy = torch.tensor([[0, 1, 1], [1, 1, 0]])
    eligible = torch.tensor([[False, True, True], [False, True, False]])
    times = torch.tensor([[.4], [.7]])
    allowed = torch.tensor([False, True, True])
    z = torch.tensor([30., log(.75), log(.25)]).repeat(2, 3, 1).requires_grad_()
    expected = ((_scalar_loss(0, 0, [.75, .25], .4) + _scalar_loss(1, 0, [.75, .25], .4)) / 2
                + _scalar_loss(1, 0, [.75, .25], .7)) / 2
    result = gidd_loss(z, x, noisy, eligible, times, allowed)
    assert result.item() == pytest.approx(expected, abs=1e-6)
    result.backward()
    assert torch.isfinite(z.grad).all() and z.grad[0, 1, 1] != 0
    assert not z.grad[~eligible].any() and not z.grad[..., 0].any()


def test_uniform_rejects_bad_inputs_and_handles_extreme_scores():
    from diffusion.uniform import corrupt_uniform, gidd_loss

    x = torch.tensor([[1, 2]])
    e = x > 0
    allowed = torch.tensor([False, True, True])
    t = torch.tensor([[.5]])
    z = torch.tensor([[[0., -1000., 1000.], [0., 1000., -1000.]]], requires_grad=True)
    for bad in (t * 0, t * 2, t * float("nan")):
        with pytest.raises(ValueError):
            gidd_loss(z, x, x, e, bad, allowed)
    with pytest.raises(ValueError):
        corrupt_uniform(x, ~e, e, allowed)
    with pytest.raises(ValueError):
        gidd_loss(z, x, torch.zeros_like(x), e, t, allowed)
    with pytest.raises(ValueError):
        corrupt_uniform(x, e, e, ~allowed)
    loss = gidd_loss(z, x, x, e, t * .00025, allowed)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


def test_reverse_kernel_matches_bayes_and_full_noise_prior():
    from diffusion.uniform import reverse_probs

    logits = torch.tensor([[50., log(.7), log(.3)]])
    allowed = torch.tensor([False, True, True])
    z = torch.tensor([2])
    # t=.8, s=.4. At s, prior is [.62,.38]. Observation 2 has likelihoods [1/3,2/3].
    posterior = reverse_probs(logits, z, allowed, t=.8, s=.4)
    expected = torch.tensor([[0., .62 / 1.38, .76 / 1.38]])
    torch.testing.assert_close(posterior, expected)
    torch.testing.assert_close(reverse_probs(logits, z, allowed, t=1., s=0.),
                               torch.tensor([[0., .7, .3]]))
    with pytest.raises(ValueError):
        reverse_probs(logits, z, allowed, t=.4, s=.5)


def test_generation_starts_from_noise_keeps_prefix_and_revisits_every_position():
    from diffusion.uniform import sample_uniform

    seen = []
    class FakeModel:
        allowed_tokens = torch.tensor([False, True, True, True])
        config = SimpleNamespace(block_size=6, eos_token_id=1)
        def __call__(self, x, attention_mask):
            seen.append(x.clone())
            assert torch.equal(attention_mask, x.ne(0))
            z = torch.full((*x.shape, 4), -1000.)
            z[..., 0] = 2000.  # PAD must never be sampled.
            z[..., 2] = 1000.
            return SimpleNamespace(logits=z)

    prefix = torch.tensor([[0, 1, 3], [1, 2, 1]])
    def run():
        return sample_uniform(FakeModel(), prefix, prefix != 0, capacity=3, steps=4,
                              generator=torch.Generator().manual_seed(3))
    first = run()
    assert len(seen) == 4
    assert all(torch.equal(x[:, :3], prefix) for x in seen)
    assert all((x[:, 3:] > 0).all() for x in seen)
    assert torch.equal(first, torch.full((2, 3), 2))
    assert torch.equal(first, run()) and torch.equal(seen[0], seen[4])


def test_training_schedule_strictly_inside_log_snr_bounds_and_replayable():
    from diffusion.uniform import corrupt_uniform

    x = torch.full((1000, 2), 1)
    e = x > 0
    allowed = torch.tensor([False, True, True])
    def draw():
        return corrupt_uniform(x, e, e, allowed, generator=torch.Generator().manual_seed(8))
    a, b = draw(), draw()
    assert torch.equal(a.times, b.times) and torch.equal(a.tokens, b.tokens)
    assert a.times.shape == (1000, 1)
    assert torch.logit(a.times).abs().max() <= 9.001
    assert abs(a.times.mean() - .5) < .04
