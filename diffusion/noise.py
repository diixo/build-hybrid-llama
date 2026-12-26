"""Linear absorbing-mask process, with one noise level per example (M1)."""
from typing import NamedTuple

import torch


class Corruption(NamedTuple):
    tokens: torch.Tensor
    hidden: torch.Tensor
    times: torch.Tensor


def validate_targets(tokens, eligible):
    if tokens.ndim != 2 or not tokens.numel() or tokens.dtype != torch.long:
        raise ValueError("Expected nonempty int64 token IDs shaped [batch, length]")
    if eligible.dtype != torch.bool or eligible.shape != tokens.shape:
        raise ValueError("Expected a boolean target mask matching the token IDs")
    if not eligible.any(dim=1).all():
        raise ValueError("Every example needs at least one eligible target")


def validate_times(times, batch):
    if times.shape != (batch, 1) or not times.is_floating_point():
        raise ValueError("Expected one floating point time per example, shaped [batch, 1]")
    if not ((times >= 0) & (times <= 1)).all():
        raise ValueError("Times must be finite and in [0, 1]")


def corrupt(tokens, valid, eligible, *, mask_id, times=None, generator=None):
    """Hide eligible tokens independently. At time zero the input is unchanged."""
    validate_targets(tokens, eligible)
    if valid.shape != tokens.shape or valid.dtype != torch.bool or (eligible & ~valid).any():
        raise ValueError("Eligible positions must be a subset of valid positions")
    if mask_id < 0 or (tokens < 0).any() or (tokens == mask_id).any():
        raise ValueError("Clean token IDs must be nonnegative and cannot contain MASK")
    if times is None:
        times = torch.rand((len(tokens), 1), generator=generator, device=tokens.device)
        times = .001 + .999 * times
    else:
        validate_times(times, len(tokens))
        times = times.to(device=tokens.device, dtype=torch.float32)
    draws = torch.rand(tokens.shape, device=tokens.device, generator=generator)
    hidden = eligible & (draws < times)
    return Corruption(tokens.masked_fill(hidden, mask_id), hidden, times)
