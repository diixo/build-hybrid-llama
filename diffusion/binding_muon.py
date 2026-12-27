"""FP32 pilot for the fixed S06 model only. See ADR-0026 for equations and sources."""
from math import sqrt

import torch


MATRICES = {
    "attn.c_attn.weight": (192, 64),
    "attn.c_proj.weight": (64, 64),
    "mlp.c_fc1.weight": (256, 64),
    "mlp.c_fc2.weight": (256, 64),
    "mlp.c_proj.weight": (64, 256),
}


def direction(h):
    """Five polynomial steps on a single matrix, scaled for a shared base LR."""
    rows, cols = h.shape
    x = h.T if rows > cols else h
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445*x + (2.0315*(a @ a) - 4.775*a) @ x
    return (x.T if rows > cols else x) * (.2 * sqrt(max(rows, cols)))


class Hybrid:
    """Keep the tied token matrix in exactly one group. Split QKV by projection."""
    def __init__(self, model):
        shared = model.transformer.wte.weight
        if shared is not model.lm_head.weight:
            raise ValueError("Expected tied token weights")
        shapes = {f"transformer.h.{block}.{name}": dims
                  for block in range(2) for name, dims in MATRICES.items()}
        adam, self.matrices = [], {}
        for name, p in model.named_parameters():
            if p.device.type != "cpu" or p.dtype != torch.float32:
                raise ValueError("S06 pilot requires CPU FP32")
            if p is shared or p.ndim == 1:
                adam.append(p)
            elif tuple(p.shape) == shapes.pop(name, None):
                self.matrices[p] = 3 if name.endswith(".c_attn.weight") else 1
            else:
                raise ValueError(f"Unexpected hidden matrix {name}")
        if shapes:
            raise ValueError("Missing hidden matrices")
        self.adam = torch.optim.AdamW(adam, lr=.001, weight_decay=0.)
        self.buffers = {p: torch.zeros_like(p) for p in self.matrices}

    def zero_grad(self, *, set_to_none):
        if not set_to_none:
            raise ValueError("Expected fresh gradients")
        self.adam.zero_grad(set_to_none=True)
        for p in self.matrices:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for p, parts in self.matrices.items():
            buf = self.buffers[p]
            buf.mul_(.95).add_(p.grad, alpha=.05)
            h = .05*p.grad + .95*buf
            update = torch.cat([direction(part) for part in h.chunk(parts)])
            p.add_(update, alpha=-.001)
        self.adam.step()
