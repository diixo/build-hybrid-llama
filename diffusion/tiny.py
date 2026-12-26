"""E0 CPU memorization check. No external model, dataset, tokenizer or GPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import torch
from torch.nn import functional as F

from diffusion.data import answer_batch
from diffusion.noise import corrupt
from diffusion.objective import masked_loss
from modeling_diffusion import DiffusionConfig, MaskedDiffusionTransformer


TOY = Path(__file__).resolve().parents[1] / "docs/gptr-diffusion/templates/toy.jsonl"
PAD, EOS, MASK = 0, 1, 64


def toy_examples():
    rows = [json.loads(line) for line in TOY.read_text(encoding="utf-8").splitlines()[:4]]
    # Build the synthetic vocabulary from the prompts alone. The answers are
    # single words already present in memory, never inputs to the encoder.
    words = [re.findall(r"\w+|[^\w\s]", r["memory"] + " " + r["user"]) for r in rows]
    vocab = sorted({word for prompt in words for word in prompt})
    ids = {word: i for i, word in enumerate(vocab, start=2)}
    if len(ids) > MASK - 2:
        raise ValueError("E0 vocabulary exceeds the tiny configuration")
    prefixes = [[EOS] + [ids[w] for w in prompt] for prompt in words]
    answers = [[ids[r["answer"]]] for r in rows]
    batch = answer_batch(prefixes, answers, capacity=2, block_size=128, pad=PAD, eos=EOS)
    return batch, {index: word for word, index in ids.items()}


@torch.no_grad()
def _measure(model, inputs, batch):
    logits = model(inputs, batch.valid).logits[:, -2:].float()
    scores = logits.masked_fill(~model.allowed_tokens, -torch.inf)
    content_ce = F.cross_entropy(scores[:, 0], batch.tokens[:, -2]).item()
    return content_ce, scores.argmax(dim=-1)


def run_tiny(*, steps=100, manual=False, save=None, resume=None):
    """Train one fixed batch to a total step count, optionally resuming on CPU."""
    if not 0 <= steps <= 500:
        raise ValueError("E0 requires 0 to 500 steps")
    batch, decode = toy_examples()
    digest = sha256(TOY.read_bytes()).hexdigest()
    config = DiffusionConfig(
        n_layer=2, n_head=2, n_embd=64, block_size=128, vocab_size=MASK + 1,
        mask_token_id=MASK, pad_token_id=PAD, eos_token_id=EOS, bos_token_id=EOS,
        flash_attn=not manual,
        vocab_sha256=sha256(json.dumps(decode, sort_keys=True).encode()).hexdigest(),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = MaskedDiffusionTransformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    generator = torch.Generator().manual_seed(17)
    # At t=1 all answer positions, including EOS, are hidden on every step.
    draw = corrupt(*batch, mask_id=MASK, times=torch.ones(len(batch.tokens), 1),
                   generator=generator)
    initial_ce, _ = _measure(model, draw.tokens, batch)
    start = 0
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["data"] != digest or state["config"] != config.to_dict():
            raise ValueError("The saved E0 setup differs from this run")
        start = state["step"]
        if not 0 <= start <= steps:
            raise ValueError("The requested total precedes the saved step")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["rng"])

    for _ in range(start, steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(draw.tokens, batch.valid).logits
        loss = masked_loss(logits, batch.tokens, batch.eligible, draw.hidden, draw.times,
                           model.allowed_tokens)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite E0 objective")
        loss.backward()
        optimizer.step()

    if save is not None:
        with Path(save).open("xb") as output:
            torch.save({
                "config": config.to_dict(), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "step": steps,
                "rng": generator.get_state(), "data": digest,
            }, output)
    model.eval()
    final_ce, predicted = _measure(model, draw.tokens, batch)
    correct = (predicted == batch.tokens[:, -2:]).all(dim=1)
    return {
        "experiment": "E0", "backend": "manual" if manual else "sdpa", "steps": steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "initial_ce": initial_ce, "content_ce": final_ce,
        "answers": [decode.get(int(i), "<unknown>") for i in predicted[:, 0]],
        "exact": int(correct.sum()), "examples": len(correct),
        "passed": bool(correct.all()) and final_ce <= .2 * initial_ce,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100, help="Total training steps, including resumed steps")
    parser.add_argument("--manual", action="store_true", help="Use manual attention instead of SDPA")
    parser.add_argument("--save", type=Path, help="New checkpoint path, never overwritten")
    parser.add_argument("--resume", type=Path, help="A local checkpoint from this experiment")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run_tiny(**vars(args))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
