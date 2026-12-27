"""S06 only: integrate the two-token linear masking loss and field penalty (ADR-0034)."""
from math import exp

import torch
from torch.nn import functional as F

from modeling_diffusion import MaskedDiffusionTransformer
from . import binding_routing as route
from .memory_order import MICROBATCH_SIZE
from .noise import validate_targets


# t ~ U[a,1-a] as in binding_families.paired_draw. These weights apply ONLY to routing.
_A = 1 / (1 + exp(9))
_BOTH = (1 - _A + _A**2) / 3
BRANCHES = (
    ((False, False), _BOTH),
    ((True, False), .5 - _BOTH),
    ((False, True), .5 - _BOTH),
    ((True, True), _BOTH),
)


def backward_exact(model, batch):
    """Accumulate the expected gradient without an optimizer step. Return token and field losses.

    Assumes ADR-0030's deterministic per-row Masked network without a time input.
    Each branch needs its own logits and attention scores, including the clean input.
    """
    x, valid, eligible = batch
    validate_targets(x, eligible)
    if (not isinstance(model, MaskedDiffusionTransformer) or x.size(1) != 20
            or valid.shape != x.shape or valid.dtype != torch.bool or (eligible & ~valid).any()
            or not eligible[:, -2:].all() or eligible[:, :-2].any()):
        raise ValueError("Expected Masked S06 with a complete two-token answer window")
    mask = model.config.mask_token_id
    allowed = model.allowed_tokens
    if (allowed[mask] or (x < 0).any() or (x >= mask).any() or not allowed[x[:, -2:]].all()
            or (x[:, -1] != model.config.eos_token_id).any() or (x[:, -2] == model.config.eos_token_id).any()):
        raise ValueError("Expected clean inputs, a permitted letter and EOS")
    which = route.labels(x[:, :-2], valid[:, :-2])
    token_total = field_total = 0.
    for start in range(0, len(x), MICROBATCH_SIZE):
        part = slice(start, start+MICROBATCH_SIZE)
        targets = x[part, -2:]
        for bits, probability in BRANCHES:
            hidden = x.new_tensor(bits, dtype=torch.bool)
            inputs = x[part].clone()
            inputs[:, -2:].masked_fill_(hidden, mask)
            logits, scores = route.forward_scores(model, inputs, valid[part])
            # E[1{m} / (2t)] = 1/4 for each hidden target after integrating over t.
            if any(bits):
                z = logits[:, hidden].float().masked_fill(~allowed, -torch.inf)
                # Use the same 2-D input with vocabulary last as objective.masked_loss.
                token = F.cross_entropy(z.flatten(0, 1), targets[:, hidden].flatten(),
                                        reduction="sum") / (4*len(x))
            else:
                token = logits[..., :0].sum()
            field = probability * route.penalty(scores[:, route.VALUES], which[part]) * (len(targets)/len(x))
            loss = token + field
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite exact loss")
            loss.backward()
            token_total += token.item()
            field_total += field.item()
    return token_total, field_total
