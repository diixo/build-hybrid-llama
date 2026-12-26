"""Experimental Gaussian diffusion on token embeddings, with clean-token prediction."""
from math import sqrt

import torch

from .noise import validate_times


# Match the initial standard deviation of GPT-R token embeddings.
NOISE_SCALE = .02


def corrupt_embeddings(embeddings, valid, eligible, times, *, generator=None):
    """Sample sqrt(1-t) * x0 + sqrt(t) * epsilon only on the answer."""
    if embeddings.ndim != 3 or not embeddings.is_floating_point():
        raise ValueError("Expected floating point embeddings [batch, length, width]")
    if (eligible.shape != embeddings.shape[:2] or eligible.dtype != torch.bool
            or valid.shape != eligible.shape or valid.dtype != torch.bool
            or (eligible & ~valid).any() or not eligible.any(dim=1).all()):
        raise ValueError("Expected nonempty targets inside the valid sequence")
    validate_times(times, len(embeddings))
    t = times.to(embeddings).unsqueeze(-1)
    noise = torch.randn(embeddings.shape, dtype=embeddings.dtype,
                        device=embeddings.device, generator=generator) * NOISE_SCALE
    noisy = (1 - t).sqrt() * embeddings + t.sqrt() * noise
    return torch.where(eligible.unsqueeze(-1), noisy, embeddings)


@torch.no_grad()
def sample_continuous(model, prefix, valid, *, capacity, steps, generator=None):
    """DDIM-style deterministic updates after a random initial answer window."""
    if prefix.ndim != 2 or valid.shape != prefix.shape or valid.dtype != torch.bool:
        raise ValueError("Expected prefix and valid mask shaped [batch, length]")
    if steps < 1 or capacity < 1 or prefix.size(1) + capacity > model.config.block_size:
        raise ValueError("Invalid sampling steps or window")
    embedding = model.get_input_embeddings()
    context = embedding(prefix)
    answer = torch.randn((len(prefix), capacity, model.config.n_embd),
                         dtype=context.dtype, device=context.device,
                         generator=generator) * NOISE_SCALE
    visible = valid.new_ones((len(prefix), capacity))
    attention = torch.cat((valid, visible), dim=1)
    for k in range(steps, 0, -1):
        t, s = k / steps, (k - 1) / steps
        inputs = torch.cat((context, answer), dim=1)
        logits = model(inputs, attention_mask=attention).logits[:, -capacity:].float()
        scores = logits.masked_fill(~model.allowed_tokens, -torch.inf)
        if k == 1:
            return scores.argmax(-1)
        clean = scores.softmax(-1) @ embedding.weight.float()
        residual = (answer - sqrt(1 - t) * clean) / sqrt(t)
        answer = (sqrt(1 - s) * clean + sqrt(s) * residual).to(context.dtype)
