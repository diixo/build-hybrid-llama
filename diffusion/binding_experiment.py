"""Replay the frozen S06 binding conditions with a common stream per key family."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from .binding import FAMILIES, INPUTS, SPLITS, contrasts, load_data
from .binding_training import CHECKPOINTS, load_model
from .diagnose import DECODE_SEEDS, REFERENCE_STEPS, SEEDS
from .memory_order import MICROBATCH_SIZE, _validate_run
from .sft import TOKENIZER, noomo_tokenizer
from .training import weight_digest
from .uniform import sample_uniform


class _Window:
    """Run the original sampler, projecting only the two answer positions."""

    def __init__(self, model):
        self.model = model
        self.config = model.config
        self.allowed_tokens = model.allowed_tokens
        self.noise = None

    def __call__(self, tokens, attention_mask):
        out = self.model(tokens, attention_mask=attention_mask, logits_to_keep=2)
        if self.noise is None:
            self.noise = tokens[:, -2:].clone()
            self.first = out.logits.masked_fill(~self.allowed_tokens, -torch.inf).argmax(-1)
        return out


@torch.no_grad()
def decode(model, prefix, valid, *, seed):
    n = len(FAMILIES)
    if len(prefix) == 0 or len(prefix) % n or prefix.shape != valid.shape:
        raise ValueError("Expected complete aligned triples of prefixes")
    first, sample, noise = [], [], None
    for start in range(0, len(prefix), n):
        part = slice(start, start + n)
        window = _Window(model)
        generated = sample_uniform(window, prefix[part], valid[part], capacity=2,
                                   steps=REFERENCE_STEPS, generator=torch.Generator().manual_seed(seed))
        if noise is not None and not torch.equal(noise, window.noise):
            raise ValueError("Different noise within a family")
        noise = window.noise
        first.extend(window.first.tolist())
        sample.extend(generated.tolist())
    return {"first": first, "sample": sample, "noise": noise.tolist()}


def score(rows, expected, first, sample):
    """A window must contain the exact value and EOS. Count each edge only once."""
    if not len(rows) == len(expected) == len(first) == len(sample):
        raise ValueError("Incomplete binding trial")
    good = [a == b for a, b in zip(first, expected)]
    final = [a == b for a, b in zip(sample, expected)]
    totals = {}
    singles = {}
    for name, arity in (("single", 1), ("double", 2)):
        indices = [i for i, row in enumerate(rows) if len(row.order) == arity]
        totals[name + "_n"] = len(indices)
        totals[name + "_first"] = sum(good[i] for i in indices)
        totals[name + "_final"] = sum(final[i] for i in indices)
        totals[name + "_lost"] = sum(good[i] and not final[i] for i in indices)
        totals[name + "_gained"] = sum(final[i] and not good[i] for i in indices)
        if arity == 1:
            singles = {(rows[i].query, expected[i][0]): final[i] for i in indices}

    edges = contrasts(rows)
    for name, pairs in edges.items():
        totals[name + "_n"] = len(pairs)
        totals[name + "_first"] = sum(good[i] and good[j] for i, j in pairs)
        totals[name + "_final"] = sum(final[i] and final[j] for i, j in pairs)
    if "distractor" in edges:
        totals["distractor_same_wrong"] = sum(
            not final[i] and not final[j] and sample[i] == sample[j] for i, j in edges["distractor"]
        )
    conditioned = [(i, j) for i, j in edges["key"]
                   if all(singles[rows[k].query, expected[k][0]] for k in (i, j))]
    totals["key_given_copy_n"] = len(conditioned)
    totals["key_given_copy_final"] = sum(final[i] and final[j] for i, j in conditioned)
    return totals


def compare(*, directory=CHECKPOINTS, train_missing=False, seeds=SEEDS,
            decode_seeds=DECODE_SEEDS, steps=500):
    _validate_run(steps, seeds, decode_seeds)
    tokenizer = noomo_tokenizer()
    data = load_data(tokenizer)
    totals = {loss: {s: Counter() for s in SPLITS} for loss in ("gidd", "ce")}
    runs, trials, windows = [], [], {}
    for seed in seeds:
        common = None
        for loss in totals:
            model, info = load_model(tokenizer, data, loss, seed=seed, steps=steps,
                                     directory=directory, train_missing=train_missing)
            evidence = tuple(info[k] for k in ("initial_sha256", "inputs_sha256", "rng_sha256",
                                                "novel_draws", "changed_tokens"))
            if common is not None and evidence != common:
                raise ValueError("Expected matched training inputs and initialization")
            common = evidence
            scores = {}
            for name, (rows, group) in data.items():
                batch = group.batch
                counts = Counter()
                for draw in decode_seeds:
                    result = decode(model, batch.tokens[:, :-2], batch.valid[:, :-2], seed=draw)
                    if windows.setdefault(draw, result["noise"]) != result["noise"]:
                        raise ValueError("Decoding noise changed across models or conditions")
                    counts.update(score(rows, batch.tokens[:, -2:].tolist(),
                                        result["first"], result["sample"]))
                    trials.append({"seed": seed, "loss": loss, "split": name,
                                   "decode_seed": draw, **result})
                scores[name] = dict(counts)
                totals[loss][name].update(counts)
            if weight_digest(model) != info["weights_sha256"]:
                raise RuntimeError("Evaluation changed the frozen weights")
            runs.append({"seed": seed, "loss": loss, **info, "summary": scores})
    return {
        "experiment": "E0", "dataset": "binding-v1", "model": "uniform_diffusion",
        "inputs_sha256": sha256(INPUTS.read_bytes()).hexdigest(),
        "tokenizer_sha256": sha256(TOKENIZER.read_bytes()).hexdigest(),
        "steps": steps, "microbatch_size": MICROBATCH_SIZE, "decode_steps": REFERENCE_STEPS,
        "decode_seeds": list(decode_seeds), "summary": totals, "runs": runs,
    }, trials


def save(directory, report, trials):
    directory.mkdir()
    # Each array follows binding-v1.jsonl in the order of its own split.
    raw = "".join(json.dumps(t, separators=(",", ":")) + "\n" for t in trials).encode()
    (directory / "trials.jsonl").write_bytes(raw)
    full = {**report, "trials_sha256": sha256(raw).hexdigest()}
    (directory / "report.json").write_bytes((json.dumps(full, indent=2, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINTS)
    parser.add_argument("--train-missing", action="store_true")
    parser.add_argument("--output", type=Path, help="New directory for report.json and trials.jsonl")
    args = parser.parse_args()
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("Use a new output directory inside an existing directory")
    torch.set_num_threads(1)
    report, trials = compare(directory=args.checkpoint_dir, train_missing=args.train_missing)
    if args.output:
        save(args.output, report, trials)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
