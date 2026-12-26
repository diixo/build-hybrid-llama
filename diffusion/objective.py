"""Per-example masked cross entropy for the linear schedule (M2–M4)."""
import torch
from torch.nn import functional as F

from .noise import validate_targets, validate_times


def masked_loss(logits, tokens, eligible, hidden, times, allowed, *, shift=0, segment_ids=None):
    """Estimate mean CE over eligible targets, including examples with no sampled masks."""
    validate_targets(tokens, eligible)
    validate_times(times, len(tokens))
    if logits.ndim != 3 or logits.shape[:2] != tokens.shape:
        raise ValueError("Logits must be shaped [batch, length, vocabulary]")
    if allowed.dtype != torch.bool or allowed.shape != (logits.size(-1),):
        raise ValueError("Expected one boolean per vocabulary entry")
    if hidden.dtype != torch.bool or hidden.shape != tokens.shape or (hidden & ~eligible).any():
        raise ValueError("Hidden positions must be eligible targets")
    if (tokens < 0).any() or (tokens >= logits.size(-1)).any():
        raise ValueError("Token outside the model vocabulary")
    if not allowed[tokens[eligible]].all():
        raise ValueError("A forbidden token is marked as a target")
    times = times.to(device=logits.device, dtype=torch.float32)
    if (times <= 0).any():
        raise ValueError("The loss requires strictly positive times")
    if shift not in (0, 1) or (shift and eligible[:, 0].any()):
        raise ValueError("Invalid shift or missing preceding token")
    if segment_ids is not None:
        if segment_ids.shape != tokens.shape:
            raise ValueError("Expected one segment ID per token")
        if shift and (eligible[:, 1:] & (segment_ids[:, 1:] != segment_ids[:, :-1])).any():
            raise ValueError("Prediction would cross a segment boundary")

    rows, cols = hidden.nonzero(as_tuple=True)
    if not rows.numel():
        # Retain a differentiable zero for an empty draw, before vocabulary filtering.
        return logits[..., :0].float().sum()
    scores = logits[rows, cols - shift].float().masked_fill(~allowed, -torch.inf)
    ce = F.cross_entropy(scores, tokens[rows, cols], reduction="none")
    lengths = eligible.sum(dim=1)
    return (ce / (times[rows, 0] * lengths[rows])).sum() / len(tokens)
