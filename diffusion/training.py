"""One fixed-order CPU SFT update over all task windows, with exact resumption."""
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from modeling_diffusion import UniformDiffusionTransformer
from modeling_gptr import GPTRForCausalLM
from .sft import autoregressive_targets
from .uniform import corrupt_uniform, gidd_loss


def targets(model, batch):
    if isinstance(model, GPTRForCausalLM):
        return autoregressive_targets(batch, model.config.eos_token_id)
    if isinstance(model, UniformDiffusionTransformer):
        return batch.eligible
    raise ValueError("Only GPT-R and Uniform are supported for toy8")


def backward_window(model, groups, allowed, generator, microbatch_size):
    """Accumulate the mean over examples, including a smaller final microbatch."""
    total = sum(len(g.ids) for g in groups)
    loss_sum, changed = 0., 0
    for ids, batch, width in groups:
        clean = batch.tokens[:, -width:]
        eligible = targets(model, batch)[:, -width:]
        if isinstance(model, GPTRForCausalLM):
            inputs, valid = batch.tokens[:, :-1], batch.valid[:, :-1]
            draw = None
        else:
            # Draw once before splitting so RNG consumption does not depend on the split.
            draw = corrupt_uniform(*batch, allowed, generator=generator)
            inputs, valid = draw.tokens, batch.valid
            changed += int((inputs != batch.tokens).sum())
        for start in range(0, len(ids), microbatch_size):
            part = slice(start, start + microbatch_size)
            logits = model(inputs[part], valid[part], logits_to_keep=width).logits
            x, mask = clean[part], eligible[part]
            if draw is None:
                scores = logits.masked_fill(~allowed, -torch.inf)
                ce = F.cross_entropy(scores.transpose(1, 2), x, reduction="none")
                mean = ((ce * mask).sum(1) / mask.sum(1)).mean()
            else:
                mean = gidd_loss(logits, x, inputs[part, -width:], mask, draw.times[part], allowed)
            if not torch.isfinite(mean):
                raise FloatingPointError("Non-finite training loss")
            scaled = mean * (len(x) / total)
            scaled.backward()
            loss_sum += scaled.item()
    return loss_sum, changed


def _setup(model, groups, allowed, seed, microbatch_size):
    # Bind the fixed data order, template, capacity and clean vocabulary to the checkpoint.
    data = [(g.ids, g.capacity, [x.tolist() for x in g.batch]) for g in groups]
    digest = sha256(json.dumps([data, allowed.tolist()]).encode()).hexdigest()
    return {
        "version": 1, "architecture": type(model).__name__, "config": model.config.to_dict(),
        "data": digest, "seed": seed, "microbatch_size": microbatch_size,
    }


def train(model, groups, allowed, *, steps, seed, microbatch_size, save=None, resume=None):
    """Run to a total number of updates. Fixed LR, CPU FP32, no dropout or shuffling."""
    if not groups or not 1 <= steps <= 500 or not 1 <= microbatch_size <= 8:
        raise ValueError("Expected examples, 1–500 updates and a microbatch size of 1–8")
    if save is not None and Path(save).exists():
        raise FileExistsError(save)
    setup = _setup(model, groups, allowed, seed, microbatch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    generator = torch.Generator().manual_seed(seed)
    start = changed = 0
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["setup"] != setup:
            raise ValueError("Saved and requested SFT settings differ")
        start = state["step"]
        if not 1 <= start <= steps:
            raise ValueError("Requested total precedes the checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["rng"])
        changed, loss = state["changed"], state["loss"]

    model.train()
    for _ in range(start, steps):
        optimizer.zero_grad(set_to_none=True)
        loss, replacements = backward_window(model, groups, allowed, generator, microbatch_size)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        changed += replacements

    if save is not None:
        with Path(save).open("xb") as stream:
            torch.save({
                "setup": setup, "step": steps, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "rng": generator.get_state(),
                "loss": loss, "changed": changed,
            }, stream)
    count = sum(int(targets(model, g.batch).sum()) for g in groups)
    content = sum(int((g.batch.eligible & g.batch.tokens.ne(model.config.eos_token_id)).sum())
                  for g in groups)
    inputs = sum(int(g.batch.valid.sum()) for g in groups)
    examples = sum(len(g.ids) for g in groups)
    if isinstance(model, GPTRForCausalLM):
        inputs -= examples
    return {
        "updates": steps, "examples_seen": steps * examples, "input_tokens_seen": steps * inputs,
        "targets_seen": steps * count, "changed_tokens": changed, "last_training_loss": loss,
        "content_tokens": content, "eos_targets": count - content,
    }
