"""D2F training-code adaptation for S06 only. Two singleton answer blocks (ADR-0035)."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from modeling_diffusion import MaskedDiffusionTransformer
from modeling_gptr import CausalSelfAttention


MODES = ("rising", "independent")
LR = 1e-5
RANK = 32


class _Adapted(nn.Module):
    """One independent rank-32 adapter per projection, alpha/rank = 1."""

    def __init__(self, base, parts):
        super().__init__()
        self.base = base
        width = base.in_features
        self.adapters = nn.ModuleList()
        for _ in range(parts):
            up = nn.Linear(RANK, width, bias=False)
            nn.init.zeros_(up.weight)
            self.adapters.append(nn.Sequential(nn.Dropout(.1), nn.Linear(width, RANK, bias=False), up))

    def forward(self, x):
        return self.base(x) + torch.cat([f(x) for f in self.adapters], dim=-1)


class _PrefixAttention(CausalSelfAttention):
    def _visibility(self, x, attention_mask, segment_ids, causal):
        # The base layer handles padding, including the safe key for a padded query.
        allowed, valid = super()._visibility(x, attention_mask, segment_ids, causal)
        allowed[:, :, :-2, -2:] = False
        allowed[:, :, -2, -1] = False
        return allowed, valid


class Student(nn.Module):
    """Keep the original teacher completely separate. No change to its checkpoint format."""

    def __init__(self, teacher, seed):
        super().__init__()
        if (not isinstance(teacher, MaskedDiffusionTransformer) or teacher.training
                or not teacher.config.use_rope or teacher.config.n_embd != 64
                or teacher.config.n_layer != 2 or any(p.requires_grad for p in teacher.parameters())):
            raise ValueError("Expected a frozen S06 Masked teacher")
        self.backbone = deepcopy(teacher)
        self.config = self.backbone.config
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for layer in self.backbone.transformer.h:
                attn = _PrefixAttention(self.config)
                attn.load_state_dict(layer.attn.state_dict())
                attn.requires_grad_(False)
                attn.c_attn = _Adapted(attn.c_attn, 3)
                attn.c_proj = _Adapted(attn.c_proj, 1)
                layer.attn = attn

    @property
    def allowed_tokens(self):
        return self.backbone.allowed_tokens

    def tunable(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, tokens, valid, *, hidden=None):
        if (tokens.ndim != 2 or tokens.size(1) != 20 or valid.shape != tokens.shape
                or valid.dtype != torch.bool or not valid[:, -2:].all()):
            raise ValueError("Expected an 18-token prefix and two valid answer positions")
        trunk = self.backbone.transformer
        x = trunk.wte(tokens)
        for layer in trunk.h:
            x = layer(x, attention_mask=valid, causal=False)
        x = trunk.ln_f(x[:, -2:])
        if hidden is not None:
            if hidden.shape != x.shape[:2] or hidden.dtype != torch.bool:
                raise ValueError("Invalid hidden positions")
            x = x[hidden]
        return self.backbone.lm_head(x)


def corruption(tokens, mask, mode, generator):
    if mode not in MODES or tokens.ndim != 2 or tokens.size(1) != 20 or (tokens == mask).any():
        raise ValueError("Expected an uncorrupted S06 window and a registered schedule")
    u, v, w, a, b = torch.rand(5, len(tokens), generator=generator)
    first = .2 + .5*u
    base = first if mode == "rising" else .2 + .5*w
    rates = torch.stack((first, base+(.7-base)*v), dim=1)
    hidden = torch.stack((a, b), dim=1) < rates
    noisy = tokens.clone()
    noisy[:, -2:].masked_fill_(hidden, mask)
    return noisy, hidden, rates


def distill(student, teacher, rates, allowed):
    """Forward KL up to teacher entropy. Mean over the hidden tokens of the entire batch."""
    if (student.ndim != 2 or not len(student) or teacher.shape != student.shape
            or rates.shape != (len(student),) or not ((rates > 0) & (rates <= 1)).all()
            or allowed.dtype != torch.bool or allowed.shape != student.shape[1:] or not allowed.any()):
        raise ValueError("Invalid or empty distillation inputs")
    support = allowed.nonzero(as_tuple=True)[0]
    target = teacher.detach().index_select(1, support).float().softmax(-1)
    loss = F.cross_entropy(student.index_select(1, support).float(), target, reduction="none")
    return (loss / rates).mean()


def update(student, teacher, batch, optimizer, mode, generator):
    x, valid, eligible = batch
    if (teacher.training or not student.training or not eligible[:, -2:].all() or eligible[:, :-2].any()
            or not teacher.allowed_tokens[x[:, -2:]].all() or (x[:, -1] != teacher.config.eos_token_id).any()):
        raise ValueError("Unexpected distillation mode or targets")
    noisy, hidden, rates = corruption(x, teacher.config.mask_token_id, mode, generator)
    if not hidden.any():
        raise ValueError("No masked targets in this update")
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        reference = teacher(noisy, valid, logits_to_keep=2).logits[hidden]
    loss = distill(student(noisy, valid, hidden=hidden), reference, rates[hidden], student.allowed_tokens)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite distillation loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.tunable(), float("inf"), error_if_nonfinite=True)
    optimizer.step()
    return loss.item(), int(hidden.sum()), hidden
