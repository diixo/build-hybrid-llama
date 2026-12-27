"""One fixed-order CPU SFT update over all task windows, with exact resumption."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from modeling_diffusion import UniformDiffusionTransformer
from modeling_gptr import GPTRForCausalLM
from . import binding_routing
from .sft import autoregressive_targets
from .uniform import corrupt_uniform, gidd_loss


def weight_digest(model):
    """Fingerprint the current state dict for matched initialization and replay checks."""
    with BytesIO() as stream:
        torch.save(model.state_dict(), stream)
        return sha256(stream.getbuffer()).hexdigest()


def targets(model, batch):
    if isinstance(model, GPTRForCausalLM):
        return autoregressive_targets(batch, model.config.eos_token_id)
    if isinstance(model, UniformDiffusionTransformer):
        return batch.eligible
    raise ValueError("Only GPT-R and Uniform are supported for toy8")


def _pair_rows(model, groups, noise_pairs):
    """Resolve stable example IDs before splitting a task window into microbatches."""
    result = [[] for _ in groups]
    if not noise_pairs:
        return result
    if not isinstance(model, UniformDiffusionTransformer):
        raise ValueError("Shared noise requires Uniform")
    positions = {key: (i, j) for i, group in enumerate(groups) for j, key in enumerate(group.ids)}
    if len(positions) != sum(len(g.ids) for g in groups):
        raise ValueError("Noise pairing needs unique example IDs")
    for left, right in noise_pairs:
        if left not in positions or right not in positions or positions[left][0] != positions[right][0]:
            raise ValueError("Each pair must belong to the same task window")
        group, row = positions[left]
        result[group].append((row, positions[right][1]))
    return result


def _check_uniform_loss(model, uniform_loss):
    if uniform_loss not in ("gidd", "ce"):
        raise ValueError("Expected Uniform loss 'gidd' or 'ce'")
    if uniform_loss == "ce" and not isinstance(model, UniformDiffusionTransformer):
        raise ValueError("The denoising CE loss requires Uniform")


def choice_penalty(scores, clean, other):
    """Extra binary CE on the clean letter, averaged over all letter/EOS targets."""
    if (scores.ndim != 3 or scores.size(1) != 2 or clean.shape != scores.shape[:2]
            or other.shape != (len(clean),) or other.dtype != torch.long or not len(clean)
            or (other < -1).any() or (other >= scores.size(-1)).any()
            or (other[:, None] == clean).any()):
        raise ValueError("Expected a distinct alternative letter or -1 for single facts")
    rows = (other >= 0).nonzero(as_tuple=True)[0]
    positive = scores[rows, 0, clean[rows, 0]]
    negative = scores[rows, 0, other[rows]]
    if not (torch.isfinite(negative).all() and torch.isfinite(positive).all()):
        raise ValueError("Expected allowed, finite letter scores")
    # A sum over the active rows keeps mixed and all-single microbatches consistent.
    return F.softplus(negative - positive).sum() / clean.numel()


def backward_window(model, groups, allowed, generator, microbatch_size, *,
                    noise_pairs=(), uniform_loss="gidd", choice_ids=None, route=False):
    """Accumulate the mean over examples, including a smaller final microbatch."""
    _check_uniform_loss(model, uniform_loss)
    if route:
        if (uniform_loss != "ce" or choice_ids is not None or len(groups) != 1
                or groups[0].capacity != 2 or noise_pairs
                or not groups[0].batch.eligible[:, -2:].all()
                or groups[0].batch.eligible[:, :-2].any()):
            raise ValueError("Routing requires one two-token Uniform CE group and independent noise")
        batch = groups[0].batch
        which = binding_routing.labels(batch.tokens[:, :-2], batch.valid[:, :-2])
    if choice_ids is not None:
        if uniform_loss != "ce" or len(groups) != 1:
            raise ValueError("Choice supervision requires one Uniform CE group")
        block, = groups
        if (block.capacity != 2 or choice_ids.shape != (len(block.ids),)
                or not block.batch.eligible[:, -2:].all()):
            raise ValueError("Expected one alternative per letter/EOS example")
    total = sum(len(g.ids) for g in groups)
    loss_sum, changed = 0., 0
    by_group = _pair_rows(model, groups, noise_pairs)
    for (ids, batch, width), pairs in zip(groups, by_group, strict=True):
        clean = batch.tokens[:, -width:]
        eligible = targets(model, batch)[:, -width:]
        if isinstance(model, GPTRForCausalLM):
            inputs, valid = batch.tokens[:, :-1], batch.valid[:, :-1]
            draw = None
        else:
            # Draw once before splitting so RNG consumption does not depend on the split.
            draw = corrupt_uniform(*batch, allowed, generator=generator, pairs=pairs)
            inputs, valid = draw.tokens, batch.valid
            changed += int((inputs != batch.tokens).sum())
        for start in range(0, len(ids), microbatch_size):
            part = slice(start, start + microbatch_size)
            if route:
                logits, attention = binding_routing.forward_scores(model, inputs[part], valid[part])
            else:
                logits = model(inputs[part], valid[part], logits_to_keep=width).logits
            x, mask = clean[part], eligible[part]
            # AR has already shifted its inputs. Uniform uses the noisy window
            # and predicts every clean target in place, including repeated EOS.
            if draw is None or uniform_loss == "ce":
                scores = logits.masked_fill(~allowed, -torch.inf)
                ce = F.cross_entropy(scores.transpose(1, 2), x, reduction="none")
                mean = ((ce * mask).sum(1) / mask.sum(1)).mean()
                if choice_ids is not None:
                    mean = mean + choice_penalty(scores, x, choice_ids[part])
                if route:
                    mean = mean + binding_routing.penalty(attention[:, binding_routing.VALUES], which[part])
            else:
                mean = gidd_loss(logits, x, inputs[part, -width:], mask, draw.times[part], allowed)
            if not torch.isfinite(mean):
                raise FloatingPointError("Non-finite training loss")
            scaled = mean * (len(x) / total)
            scaled.backward()
            loss_sum += scaled.item()
    return loss_sum, changed


def _setup(model, groups, allowed, seed, microbatch_size, *, noise_pairs=(), uniform_loss="gidd"):
    _check_uniform_loss(model, uniform_loss)
    # Bind the fixed data order, template, capacity and clean vocabulary to the checkpoint.
    data = [(g.ids, g.capacity, [x.tolist() for x in g.batch]) for g in groups]
    digest = sha256(json.dumps([data, allowed.tolist()]).encode()).hexdigest()
    setup = {
        "version": 1, "architecture": type(model).__name__, "config": model.config.to_dict(),
        "data": digest, "seed": seed, "microbatch_size": microbatch_size,
    }
    # Keep independent-noise checkpoints compatible with the original setup.
    if noise_pairs:
        setup["noise_pairs"] = noise_pairs
    if uniform_loss != "gidd":
        setup["uniform_loss"] = uniform_loss
    return setup


def train(model, groups, allowed, *, steps, seed, microbatch_size, save=None, resume=None,
          noise_pairs=(), uniform_loss="gidd"):
    """Run to a total number of updates. Fixed LR, CPU FP32, no dropout or shuffling."""
    if not groups or not 1 <= steps <= 500 or not 1 <= microbatch_size <= 8:
        raise ValueError("Expected examples, 1–500 updates and a microbatch size of 1–8")
    if save is not None and Path(save).exists():
        raise FileExistsError(save)
    noise_pairs = tuple(tuple(pair) for pair in noise_pairs)
    setup = _setup(model, groups, allowed, seed, microbatch_size,
                   noise_pairs=noise_pairs, uniform_loss=uniform_loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    generator = torch.Generator().manual_seed(seed)
    start = changed = 0
    initial = weight_digest(model) if save is not None and resume is None else None
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["setup"] != setup:
            raise ValueError("Saved and requested SFT settings differ")
        # A legacy checkpoint cannot tell us which initial weights were used.
        initial = state.get("initial_sha256")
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
        loss, replacements = backward_window(model, groups, allowed, generator, microbatch_size,
                                             noise_pairs=noise_pairs, uniform_loss=uniform_loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        changed += replacements

    if save is not None:
        with Path(save).open("xb") as stream:
            torch.save({
                "setup": setup, "step": steps, "model": model.state_dict(),
                "initial_sha256": initial,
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
