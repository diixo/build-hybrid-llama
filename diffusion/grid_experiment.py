"""Compare Uniform GIDD with denoising CE on the frozen E0 memory grid."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from .diagnose import DECODE_SEEDS, REFERENCE_STEPS, SEEDS, weight_digest
from .memory_grid import MANIFEST, load_grid
from .memory_noise import exchanged_groups, final_probe, memory_pairs
from .memory_order import MICROBATCH_SIZE, _cli, _load_or_train, _validate_run, reference_trial
from .real import _build
from .sft import noomo_tokenizer, support


CHECKPOINTS = Path(__file__).resolve().parents[1] / "train_products/memory-grid-v1"


def score_trial(trial, swapped, rows, pairs):
    """Count ordinary answers once, and two matched-noise attempts per contrast."""
    first = set(trial["first"]["correct_ids"])
    sample = trial["sample"]
    final = set(sample["correct_ids"])
    paired = final_probe(sample, swapped["sample"], rows, pairs)
    return {
        "denominator": len(rows),
        "initial_pairs": sum(p["switches"] for p in trial["memory_probe"].values()),
        "final_pairs": sum(p["switches"] for p in paired.values()),
        "first": len(first), "sample": len(final),
        "lost": len(first - final), "gained": len(final - first),
        "empty": sample["empty"], "truncated": sample["truncated"],
    }


def _evaluate(model, tokenizer, data, decode_seeds, windows):
    scores = {}
    for split, (group, rows) in data.items():
        pairs = memory_pairs(rows)
        other = exchanged_groups([group], pairs)
        total = Counter()
        for seed in decode_seeds:
            trial, noise = reference_trial(model, tokenizer, [group], rows, decode_seed=seed)
            swapped, extra = reference_trial(model, tokenizer, other, rows, decode_seed=seed)
            expected = windows.setdefault((split, seed), noise[0])
            if not torch.equal(noise[0], expected) or not torch.equal(noise[0], extra[0]):
                raise RuntimeError("Initial decoding noise changed across paired runs")
            total.update(score_trial(trial, swapped, rows, pairs))
        scores[split] = dict(total)
    return scores


def compare_grid(checkpoint_dir=CHECKPOINTS, *, steps=500, seeds=SEEDS,
                 decode_seeds=DECODE_SEEDS, train_missing=False):
    _validate_run(steps, seeds, decode_seeds)
    tokenizer = noomo_tokenizer()
    data, manifest = load_grid(tokenizer)
    allowed = support(tokenizer)
    training = [data["train"][0]]
    totals = {loss: {name: Counter() for name in data} for loss in ("gidd", "ce")}
    runs, windows = [], {}
    for seed in seeds:
        signature = None
        for loss in totals:
            model = _build("uniform_diffusion", tokenizer, allowed, seed)
            initial = weight_digest(model)
            path = Path(checkpoint_dir) / f"{loss}-{seed}.pt"
            changed, rng = _load_or_train(path, model, training, allowed, seed, steps,
                                          train_missing, uniform_loss=loss)
            current = initial, changed, rng
            if signature is not None and signature != current:
                raise RuntimeError("Initialization, replacement count or training RNG changed")
            signature = current
            frozen = weight_digest(model)
            scores = _evaluate(model, tokenizer, data, decode_seeds, windows)
            if frozen != weight_digest(model):
                raise RuntimeError("Weights changed during evaluation")
            for split, counts in scores.items():
                totals[loss][split].update(counts)
            runs.append({
                "seed": seed, "uniform_loss": loss, "checkpoint": path.name,
                "initial_sha256": initial, "changed_tokens": changed, "rng_sha256": rng,
                "weights_sha256": frozen, "summary": scores,
            })

    return {
        "experiment": "E0", "model": "uniform_diffusion", "dataset": manifest["dataset"],
        "manifest_sha256": sha256(MANIFEST.read_bytes()).hexdigest(),
        "steps": steps, "microbatch_size": MICROBATCH_SIZE, "noise": "independent",
        "decode_steps": REFERENCE_STEPS, "decode_seeds": list(decode_seeds),
        "summary": totals, "runs": runs,
    }


if __name__ == "__main__":
    _cli(compare_grid, __doc__, checkpoint_dir=CHECKPOINTS)
