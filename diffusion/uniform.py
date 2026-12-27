"""Uniform token diffusion, with t = 1 - alpha (the probability of redrawing)."""
from math import exp
from typing import NamedTuple

import torch

from .noise import validate_targets, validate_times


class UniformDraw(NamedTuple):
    tokens: torch.Tensor
    times: torch.Tensor


def _check_ids(tokens, allowed):
    if (tokens.dtype != torch.long or allowed.ndim != 1 or allowed.dtype != torch.bool
            or allowed.sum() < 2 or (tokens < 0).any() or (tokens >= len(allowed)).any()
            or not allowed[tokens].all()):
        raise ValueError("Expected clean vocabulary IDs with at least two allowed classes")


def _uniform_ids(shape, allowed, generator):
    choices = allowed.nonzero(as_tuple=True)[0]
    if choices.numel() < 2:
        raise ValueError("Uniform noise needs at least two classes")
    index = torch.randint(len(choices), shape, device=allowed.device, generator=generator)
    return choices[index]


def corrupt_uniform(tokens, valid, eligible, allowed, *, times=None, generator=None, pairs=()):
    """Redraw from the entire clean support, including the original token.

    Each (source, partner) shares the source's time, redraw decisions and random
    IDs. Both examples retain their own clean tokens on every other position.
    """
    validate_targets(tokens, eligible)
    if valid.shape != tokens.shape or valid.dtype != torch.bool or (eligible & ~valid).any():
        raise ValueError("Only valid targets can be noised")
    _check_ids(tokens[eligible], allowed)
    if pairs:
        sources = list(range(len(tokens)))
        used = set()
        for left, right in pairs:
            if (left == right or left in used or right in used
                    or not 0 <= left < len(tokens) or not 0 <= right < len(tokens)
                    or not torch.equal(eligible[left], eligible[right])):
                raise ValueError("Expected disjoint row pairs with aligned targets")
            used.update((left, right))
            sources[right] = left
    if times is None:
        # Linear noise schedule truncated to log-SNR in [-9, 9].
        low = 1 / (1 + exp(9))
        times = low + (1 - 2 * low) * torch.rand(
            (len(tokens), 1), device=tokens.device, generator=generator,
        )
    else:
        validate_times(times, len(tokens))
        times = times.to(device=tokens.device, dtype=torch.float32)
    redraw = torch.rand(tokens.shape, device=tokens.device, generator=generator) < times
    candidates = _uniform_ids(tokens.shape, allowed, generator)
    if pairs:
        # Draw for all rows first so unrelated examples and future batches keep their RNG stream.
        times, redraw, candidates = times[sources], redraw[sources], candidates[sources]
    return UniformDraw(torch.where(eligible & redraw, candidates, tokens), times)


def gidd_loss(logits, clean, observed, eligible, times, allowed):
    """GIDD surrogate, eq. 5 of arXiv:2512.10858 with p(lambda) set to 1.

    The pointwise Itakura-Saito term and weight use the *observed* token.
    All eligible positions count, including redraws that happen to match.
    """
    validate_targets(clean, eligible)
    validate_times(times, len(clean))
    if (times <= 0).any() or (times >= 1).any():
        raise ValueError("Training requires noise strictly between zero and one")
    if logits.shape != (*clean.shape, allowed.numel()) or observed.shape != clean.shape:
        raise ValueError("Incompatible logits or token shapes")
    rows, cols = eligible.nonzero(as_tuple=True)
    x, z = clean[rows, cols], observed[rows, cols]
    _check_ids(x, allowed)
    _check_ids(z, allowed)

    # Compress the vocabulary to its support to avoid log(0) for forbidden IDs.
    ids = allowed.long().cumsum(0) - 1
    scores = logits[rows, cols][:, allowed].float()
    t = times[rows].to(device=scores.device, dtype=scores.dtype)
    base = t / scores.size(-1)
    truth = base.expand_as(scores).clone()
    truth.scatter_add_(1, ids[x, None], 1 - t)
    prediction = base + (1 - t) * scores.softmax(-1)
    log_ratio = truth.log() - prediction.log()
    kl = (truth * log_ratio).sum(-1).clamp_min(0)
    index = ids[z, None]
    log_r = log_ratio.gather(1, index).squeeze(1)
    divergence = log_r.expm1() - log_r
    weight = (base / truth.gather(1, index)).squeeze(1)
    counts = eligible.sum(1)
    return (weight * (kl + divergence) / counts[rows]).sum() / len(clean)


def reverse_probs(logits, observed, allowed, *, t, s):
    """One Bayes reverse transition, GIDD eq. 12 with uniform mixing."""
    if not 0 <= s < t <= 1:
        raise ValueError("Expected 0 <= s < t <= 1")
    if logits.shape != (*observed.shape, allowed.numel()):
        raise ValueError("Expected one logit vector per observed token")
    _check_ids(observed, allowed)
    uniform = allowed.float() / allowed.sum()
    pred = logits.float().masked_fill(~allowed, -torch.inf).softmax(-1)
    prior = (1 - s) * pred + s * uniform
    retain = (1 - t) / (1 - s)
    likelihood = ((1 - retain) * uniform).expand_as(prior).clone()
    likelihood.scatter_add_(-1, observed.unsqueeze(-1),
                            torch.full_like(observed.unsqueeze(-1), retain, dtype=prior.dtype))
    posterior = prior * likelihood
    return posterior / posterior.sum(-1, keepdim=True)


@torch.no_grad()
def sample_uniform(model, prefix, valid, *, capacity, steps, generator=None, final="sample", observe=None):
    """Sample all positions. Optional final argmax applies to the reverse distribution.

    A read-only observer receives (steps_left, input_ids, logits, probabilities, output_ids).
    """
    if final not in ("sample", "argmax") or (observe is not None and not callable(observe)):
        raise ValueError("Expected a terminal rule and an optional callable observer")
    if prefix.ndim != 2 or valid.shape != prefix.shape or valid.dtype != torch.bool:
        raise ValueError("Expected prefix and boolean validity mask of shape [batch, length]")
    if steps < 1 or capacity < 1 or prefix.size(1) + capacity > model.config.block_size:
        raise ValueError("Invalid sampling steps or answer window")
    allowed = model.allowed_tokens
    answer = _uniform_ids((len(prefix), capacity), allowed, generator)
    attention = torch.cat((valid, torch.ones_like(answer, dtype=torch.bool)), dim=1)
    for k in range(steps, 0, -1):
        tokens = torch.cat((prefix, answer), dim=1)
        logits = model(tokens, attention_mask=attention).logits[:, -capacity:]
        probs = reverse_probs(logits, answer, allowed, t=k / steps, s=(k - 1) / steps)
        if k == 1 and final == "argmax":
            chosen = probs.argmax(-1)
        else:
            chosen = torch.multinomial(probs.flatten(0, 1), 1, generator=generator).view_as(answer)
        if observe is not None:
            observe(k, answer, logits, probs, chosen)
        answer = chosen
    return answer
