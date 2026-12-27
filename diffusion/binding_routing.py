"""Train one attention head to select a field, without changing generation (ADR-0022)."""
from math import sqrt

import torch
from torch.nn import functional as F

from modeling_gptr import GPTRForCausalLM
from modeling_diffusion import ContinuousDiffusionTransformer


BLOCK, HEAD = 1, 0
KEYS, VALUES = (2, 6), (4, 8)
QUESTION, ANSWER = 15, 18


def labels(prefix, valid):
    """Return -1 for a single fact, 0 or 1 for the visible field matching the question."""
    if (prefix.ndim != 2 or prefix.size(1) != ANSWER or prefix.shape != valid.shape
            or valid.dtype != torch.bool or not valid[:, 4:].all()
            or not (valid[:, :4] == valid[:, :1]).all()):
        raise ValueError("Expected visible questions with zero or four leading pad slots")
    match = (prefix[:, KEYS] == prefix[:, QUESTION, None]) & valid[:, KEYS]
    if not (match.sum(1) == 1).all():
        raise ValueError("Expected one visible key matching the question")
    return match[:, 1].long().masked_fill(~valid[:, 0], -1)


def penalty(scores, which):
    """Binary CE conditional on the two fields, normalized over every letter and EOS."""
    if (scores.ndim != 2 or scores.size(1) != 2 or not len(scores)
            or which.shape != (len(scores),) or which.dtype != torch.long
            or (which < -1).any() or (which > 1).any()):
        raise ValueError("Expected two value scores and a label -1, 0 or 1 per example")
    rows = (which >= 0).nonzero(as_tuple=True)[0]
    target = which[rows]
    delta = scores[rows, 1-target] - scores[rows, target]
    return F.softplus(delta).sum() / (2 * len(scores))


def forward_scores(model, tokens, valid):
    """Keep the native SDPA path. The extra graph branches from the same packed QKV."""
    attn = model.transformer.h[BLOCK].attn
    length = 19 if isinstance(model, GPTRForCausalLM) else 20
    shape = (len(valid), length)
    expected = (*shape, 64) if isinstance(model, ContinuousDiffusionTransformer) else shape
    if tokens.shape != expected or valid.shape != shape or attn.n_head != 2 or not attn.use_rope:
        raise ValueError("Expected the two-head RoPE binding model and a two-token window")
    captured = []
    with attn.c_attn.register_forward_hook(lambda module, args, out: captured.append(out)):
        logits = model(tokens, valid, logits_to_keep=2).logits
    packed, = captured
    if packed.shape != (len(tokens), length, 192):
        raise ValueError("Expected two 32-dimensional heads")
    q, k, _ = packed.chunk(3, -1)

    def rotate(x):
        heads = x.reshape(len(tokens), length, 2, 32).transpose(1, 2)
        return attn.rope.apply_rotary(heads[:, HEAD:HEAD+1], length)[:, 0]

    # The penultimate input predicts the letter, at position 17 for GPT-R and 18 otherwise.
    scores = (rotate(q)[:, -2:-1] @ rotate(k).transpose(1, 2)).squeeze(1) / sqrt(32)
    return logits, scores
