"""Compare text Transformers on four synthetic or eight locally tokenized E0 examples."""
import argparse
import json
from time import perf_counter

import torch
from torch.nn import functional as F

from diffusion.continuous import corrupt_embeddings, sample_continuous
from diffusion.noise import corrupt
from diffusion.objective import masked_loss
from diffusion.tiny import EOS, MASK, PAD, toy_examples
from diffusion.uniform import corrupt_uniform, gidd_loss, sample_uniform
from modeling_diffusion import (
    ContinuousDiffusionTransformer, MaskedDiffusionTransformer, UniformDiffusionTransformer,
)
from modeling_gptr import GPTRForCausalLM


MODELS = {
    "gptr": GPTRForCausalLM,
    "masked_diffusion": MaskedDiffusionTransformer,
    "uniform_diffusion": UniformDiffusionTransformer,
    "continuous_diffusion": ContinuousDiffusionTransformer,
}
CAPACITY = 2  # Exactly one content token and one EOS in E0.
DECODE_SEED = 101


def _new_model(name):
    extra = {"mask_token_id": MASK} if name == "masked_diffusion" else {}
    return MODELS[name](
        n_layer=2, n_head=2, n_embd=64, block_size=128, vocab_size=MASK + int(name == "masked_diffusion"),
        pad_token_id=PAD, eos_token_id=EOS, bos_token_id=EOS, **extra,
    )


def _scores(name, model, logits):
    if name == "gptr":
        allowed = torch.arange(logits.size(-1), device=logits.device) != PAD
    else:
        allowed = model.allowed_tokens
    return logits.float().masked_fill(~allowed, -torch.inf)


def _training_loss(name, model, batch, generator):
    tokens, valid, eligible = batch
    if name == "gptr":
        logits = model(tokens, valid).logits[:, :-1][eligible[:, 1:]]
        return F.cross_entropy(_scores(name, model, logits), tokens[eligible])
    if name == "masked_diffusion":
        draw = corrupt(*batch, mask_id=MASK, generator=generator)
        if not draw.hidden.any():
            return None  # Empty global window on this single-process path.
        logits = model(draw.tokens, valid).logits
        return masked_loss(logits, tokens, eligible, draw.hidden, draw.times, model.allowed_tokens)
    if name == "uniform_diffusion":
        draw = corrupt_uniform(*batch, model.allowed_tokens, generator=generator)
        logits = model(draw.tokens, valid).logits
        return gidd_loss(logits, tokens, draw.tokens, eligible, draw.times, model.allowed_tokens)
    times = torch.rand((len(tokens), 1), generator=generator)
    inputs = corrupt_embeddings(model.get_input_embeddings()(tokens), valid, eligible, times,
                                generator=generator)
    logits = model(inputs, valid).logits[eligible]
    return F.cross_entropy(_scores(name, model, logits), tokens[eligible])


@torch.no_grad()
def _decode(name, model, prefix, valid, steps):
    """Generate from the prefix alone. No training labels or answer lengths."""
    generator = torch.Generator().manual_seed(DECODE_SEED)
    if name == "gptr":
        tokens = prefix
        for _ in range(CAPACITY):
            scores = _scores(name, model, model(tokens, valid).logits[:, -1])
            tokens = torch.cat((tokens, scores.argmax(-1, keepdim=True)), dim=1)
            valid = torch.cat((valid, valid.new_ones((len(prefix), 1))), dim=1)
        return tokens[:, -CAPACITY:]
    if name == "masked_diffusion":
        answer = prefix.new_full((len(prefix), CAPACITY), MASK)
        attention = torch.cat((valid, valid.new_ones(answer.shape)), dim=1)
        for k in range(steps, 0, -1):
            logits = model(torch.cat((prefix, answer), dim=1), attention).logits[:, -CAPACITY:]
            probs = _scores(name, model, logits).softmax(-1)
            choice = torch.multinomial(probs.flatten(0, 1), 1, generator=generator).view_as(answer)
            reveal = torch.rand(answer.shape, generator=generator) < 1 / k
            answer = torch.where((answer == MASK) & reveal, choice, answer)
        return answer
    sampler = sample_uniform if name == "uniform_diffusion" else sample_continuous
    return sampler(model, prefix, valid, capacity=CAPACITY, steps=steps, generator=generator)


def _answer_text(ids, decode):
    content = ids[:ids.index(EOS)] if EOS in ids else ids
    return " ".join(decode.get(i, "<unknown>") for i in content)


@torch.no_grad()
def _evaluate(name, model, batch, decode, steps):
    """Count actual forward calls and inspect the first distribution before sampling."""
    model.eval()
    first = None
    calls = 0

    def record(module, args, output):
        nonlocal calls, first
        calls += 1
        if calls == 1:
            width = 1 if name == "gptr" else CAPACITY
            first = output.logits[:, -width:].clone()

    hook = model.register_forward_hook(record)
    try:
        start = perf_counter()
        answer = _decode(name, model, batch.tokens[:, :-CAPACITY], batch.valid[:, :-CAPACITY], steps)
        elapsed = perf_counter() - start
    finally:
        hook.remove()
    target = batch.tokens[:, -CAPACITY:]
    scores = _scores(name, model, first)
    content_ce = F.cross_entropy(scores[:, 0], target[:, 0])
    if not torch.isfinite(content_ce):
        raise FloatingPointError("Non-finite E0 content CE")
    windows = answer.tolist()
    return {
        "content_ce": content_ce.item(),
        "one_pass_exact": None if name == "gptr" else int((scores.argmax(-1) == target).all(1).sum()),
        "exact": int((answer == target).all(1).sum()),
        "answers": [_answer_text(ids, decode) for ids in windows],
        "generated_ids": windows,
        "nfe": calls, "decode_seconds": elapsed,
    }


def compare(models=tuple(MODELS), *, steps=100, replicas=1, seed=17, decode_steps=8):
    """Return an E0 report. Equal example counts do not imply equal computation."""
    if not models or len(set(models)) != len(models) or set(models) - MODELS.keys():
        raise ValueError("Select distinct known models")
    if not (1 <= steps <= 500 and 1 <= replicas <= 16 and 1 <= decode_steps <= 128):
        raise ValueError("E0 supports 1–500 updates, 1–16 replicas and 1–128 decoding steps")
    batch, decode = toy_examples()
    data = type(batch)(*(x.repeat_interleave(replicas, dim=0) for x in batch))
    runs = {}
    for name in models:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = _new_model(name)
        generator = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
        initial = _evaluate(name, model, batch, decode, 1)
        model.train()
        skipped = 0
        last_loss = None
        start = perf_counter()
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = _training_loss(name, model, data, generator)
            if loss is None:
                skipped += 1
                continue
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite objective for {name}")
            loss.backward()
            optimizer.step()
            last_loss = loss.item()
        duration = perf_counter() - start
        runs[name] = {
            "vocab_size": model.config.vocab_size,
            "parameters": sum(p.numel() for p in model.parameters()),
            "updates": steps - skipped, "skipped_empty": skipped,
            "examples_seen": steps * len(data.tokens),
            "training_seconds": duration, "last_training_loss": last_loss,
            "initial_content_ce": initial["content_ce"],
            **_evaluate(name, model, batch, decode, decode_steps),
        }
    return {
        "experiment": "E0", "seed": seed, "decode_seed": DECODE_SEED,
        "replicas": replicas, "decode_steps": decode_steps,
        "targets": [decode[int(i)] for i in batch.tokens[:, -CAPACITY]],
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("toy4", "toy8"), default="toy4")
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--replicas", type=int, default=1, help="Copies per toy4 example per update")
    seed_args = parser.add_mutually_exclusive_group()
    seed_args.add_argument("--seed", type=int, default=17)
    seed_args.add_argument("--seeds", nargs="+", type=int, help="List of toy8 training seeds")
    parser.add_argument("--decode-steps", type=int, default=8, help="Only for diffusion models")
    parser.add_argument("--microbatch-size", type=int, help="toy8 examples per forward, default 4")
    parser.add_argument("--save", help="New toy8 checkpoint file for a single run")
    parser.add_argument("--resume", help="Continue a toy8 run up to --steps total updates")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.dataset == "toy8":
        from diffusion.real import MODELS as real_models, compare_toy8

        if args.replicas != 1:
            parser.error("--replicas is only supported for toy4")
        report = compare_toy8(
            args.models or real_models, steps=args.steps, seeds=args.seeds or [args.seed],
            microbatch_size=4 if args.microbatch_size is None else args.microbatch_size,
            decode_steps=args.decode_steps, save=args.save, resume=args.resume,
        )
    else:
        if args.seeds or args.save or args.resume or args.microbatch_size is not None:
            parser.error("--seeds, --save, --resume and --microbatch-size require --dataset toy8")
        report = compare(args.models or tuple(MODELS), steps=args.steps, seed=args.seed,
                         replicas=args.replicas, decode_steps=args.decode_steps)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
