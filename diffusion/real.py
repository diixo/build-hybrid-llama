"""Paired E0 experiment on all eight local prompts with the original tokenizer."""
from hashlib import sha256
import json

import torch
from torch.nn import functional as F

from modeling_diffusion import UniformDiffusionTransformer
from modeling_gptr import GPTRForCausalLM
from .sft import EOS, PAD, TOKENIZER, grade, noomo_tokenizer, support, toy_groups
from .tiny import TOY
from .training import train
from .uniform import corrupt_uniform, sample_uniform


MODELS = ("gptr", "uniform_diffusion")
DECODE_SEED = 101


def _build(name, tokenizer, allowed, seed):
    eos, pad = tokenizer.token_to_id(EOS), tokenizer.token_to_id(PAD)
    kwargs = dict(n_layer=2, n_head=2, n_embd=64, block_size=128, vocab_size=len(allowed),
                  bos_token_id=eos, eos_token_id=eos, pad_token_id=pad)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if name == "gptr":
            return GPTRForCausalLM(**kwargs)
        encoded = json.dumps(tokenizer.get_vocab(), sort_keys=True, ensure_ascii=False).encode()
        return UniformDiffusionTransformer(
            **kwargs, excluded_ids=tuple(i for i in (~allowed).nonzero().flatten().tolist() if i != pad),
            vocab_sha256=sha256(encoded).hexdigest(),
        )


@torch.no_grad()
def content_ce(model, groups, allowed):
    """Token mean over content, excluding EOS. AR teacher-forces, Uniform uses t=1."""
    model.eval()
    rng = torch.Generator().manual_seed(DECODE_SEED)
    total, count = 0., 0
    for ids, batch, width in groups:
        if isinstance(model, GPTRForCausalLM):
            x, valid = batch.tokens[:, :-1], batch.valid[:, :-1]
        else:
            x = corrupt_uniform(*batch, allowed, times=torch.ones(len(ids), 1), generator=rng).tokens
            valid = batch.valid
        scores = model(x, valid, logits_to_keep=width).logits.masked_fill(~allowed, -torch.inf)
        target = batch.tokens[:, -width:]
        content = target.ne(model.config.eos_token_id)
        total += F.cross_entropy(scores[content], target[content], reduction="sum").item()
        count += int(content.sum())
    return total / count


def _greedy(model, prefix, valid, allowed, width, *, fixed_width=False):
    eos = model.config.eos_token_id
    tokens = prefix
    done = torch.zeros(len(prefix), dtype=torch.bool)
    for _ in range(width):
        scores = model(tokens, valid, logits_to_keep=1).logits[:, 0]
        word = scores.masked_fill(~allowed, -torch.inf).argmax(-1).masked_fill(done, eos)
        tokens = torch.cat((tokens, word[:, None]), dim=1)
        valid = torch.cat((valid, (~done)[:, None]), dim=1)
        done |= word.eq(eos)
        if not fixed_width and done.all():
            break
    return tokens[:, prefix.size(1):]


@torch.no_grad()
def evaluate(model, tokenizer, groups, allowed, decode_steps):
    """Generate each task bucket from the prefix, without passing the reference length."""
    model.eval()
    rng = torch.Generator().manual_seed(DECODE_SEED)
    answers = {}
    calls = 0

    def record(module, args, output):
        nonlocal calls
        calls += 1

    hook = model.register_forward_hook(record)
    try:
        for ids, batch, width in groups:
            prefix, valid = batch.tokens[:, :-width], batch.valid[:, :-width]
            if isinstance(model, GPTRForCausalLM):
                generated = _greedy(model, prefix, valid, allowed, width)
            else:
                generated = sample_uniform(model, prefix, valid, capacity=width,
                                           steps=decode_steps, generator=rng)
            for key, window, target in zip(ids, generated.tolist(), batch.tokens[:, -width:].tolist(),
                                           strict=True):
                answers[key] = grade(tokenizer, window, target)
    finally:
        hook.remove()
    counts = {field: sum(a[field] for a in answers.values()) for field in ("exact", "empty", "truncated")}
    return {**counts, "answers": answers, "nfe": calls}


def compare_toy8(models=MODELS, *, seeds=(17,), steps=100, microbatch_size=4,
                 decode_steps=8, save=None, resume=None):
    if not models or len(set(models)) != len(models) or set(models) - set(MODELS):
        raise ValueError("toy8 requires distinct models from gptr and uniform_diffusion")
    if not seeds or len(set(seeds)) != len(seeds) or not 1 <= decode_steps <= 128:
        raise ValueError("Provide distinct seeds and 1–128 decoding steps")
    if (save is not None or resume is not None) and len(models) * len(seeds) != 1:
        raise ValueError("Select exactly one seed and model for checkpointing")
    tokenizer = noomo_tokenizer()
    allowed = support(tokenizer)
    groups = toy_groups(tokenizer)
    runs = []
    for seed in seeds:
        for name in models:
            model = _build(name, tokenizer, allowed, seed)
            initial = content_ce(model, groups, allowed)
            history = train(model, groups, allowed, steps=steps, seed=seed,
                            microbatch_size=microbatch_size, save=save, resume=resume)
            runs.append({
                "seed": seed, "model": name, **history,
                "initial_content_ce": initial, "content_ce": content_ce(model, groups, allowed),
                **evaluate(model, tokenizer, groups, allowed, decode_steps),
            })
    return {
        "experiment": "E0", "dataset": "toy8", "vocab_size": len(allowed),
        "tokenizer_sha256": sha256(TOKENIZER.read_bytes()).hexdigest(),
        "data_sha256": sha256(TOY.read_bytes()).hexdigest(),
        "microbatch_size": microbatch_size, "decode_steps": decode_steps,
        "decode_seed": DECODE_SEED, "runs": runs,
    }
