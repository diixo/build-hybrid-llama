"""Compare the order of memory and question on fixed Uniform checkpoints (toy8)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .diagnose import DECODE_SEEDS, REFERENCE_STEPS, SEEDS, _measure, _trace, memory_probe, weight_digest
from .real import _build
from .sft import MEMORY_ORDERS, TOKENIZER, noomo_tokenizer, support, toy_groups
from .tiny import TOY
from .training import _setup, train


CHECKPOINTS = Path(__file__).resolve().parents[1] / "train_products/toy8-layout"
MICROBATCH_SIZE = 4


def _rows():
    return {r["id"]: r for r in map(json.loads, TOY.read_text(encoding="utf-8").splitlines())}


@torch.no_grad()
def reference_trial(model, tokenizer, groups, rows, *, decode_seed):
    """Evaluate one checkpoint on the reference trajectory and return its initial noise."""
    model.eval()
    generator = torch.Generator().manual_seed(decode_seed)
    first, sample, pairs, noise = [], [], {}, []
    for group in groups:
        observed, initial, answer, _, _ = _trace(model, group, REFERENCE_STEPS, generator)
        noise.append(observed[:, -group.capacity:])
        pairs.update(memory_probe(model, tokenizer, group, observed, rows))
        first.append(initial)
        sample.append(answer)
    return {
        "memory_probe": pairs,
        "first": _measure(tokenizer, groups, rows, first),
        "sample": _measure(tokenizer, groups, rows, sample),
    }, noise


def check_controls(previous, current, keys):
    """A decoded string can hide a different leading-space ID or missing EOS."""
    for mode in ("first", "sample"):
        for key in keys:
            if (current[mode]["text"][key] != previous[mode]["text"][key]
                    or (key in current[mode]["correct_ids"]) != (key in previous[mode]["correct_ids"])):
                raise ValueError(f"Mismatch with the original reference control {key} in {mode}")


def paired_trial(model, tokenizer, inputs, *, decode_seed):
    """Change only the prompt layout and reuse the eight-step sampler's random stream."""
    rows = _rows()
    result = {}
    noise = None
    for order in MEMORY_ORDERS:
        result[order], windows = reference_trial(model, tokenizer, inputs[order], rows,
                                                 decode_seed=decode_seed)
        if noise is not None and any(not torch.equal(a, b) for a, b in zip(noise, windows, strict=True)):
            raise RuntimeError("Initial noise differs across prompt layouts")
        noise = windows
    controls = [key for key, row in rows.items() if not row["memory"]]
    check_controls(result["memory_first"], result["user_first"], controls)
    return result


def summarize(trials):
    """Keep arithmetic, memory pairs and JSON correctness separate."""
    qa = {key for key, row in _rows().items() if row["task"] == "qa"}
    pairs = [t["memory_probe"] for t in trials]
    summary = {
        "trials": len(trials),
        "switches": {name: sum(p[name]["switches"] for p in pairs) for name in pairs[0]},
        "pair_trials": sum(len(pair["margins"]) for p in pairs for pair in p.values()),
    }
    for mode in ("first", "sample"):
        fields = ("exact", "memory", "json_valid", "json_match", "empty", "truncated")
        counts = {k: sum(t[mode][k] for t in trials) for k in fields}
        counts["qa"] = sum(len(qa.intersection(t[mode]["correct_ids"])) for t in trials)
        summary[mode] = counts
    return summary


def _load_or_train(path, model, groups, allowed, seed, steps, train_missing, *,
                   noise_pairs=(), uniform_loss="gidd"):
    """Always evaluate the serialized checkpoint, including on the first run."""
    initial = weight_digest(model)
    if train_missing and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        train(model, groups, allowed, steps=steps, seed=seed,
              microbatch_size=MICROBATCH_SIZE, save=path, noise_pairs=noise_pairs,
              uniform_loss=uniform_loss)
    state = torch.load(path, map_location="cpu", weights_only=True)
    setup = _setup(model, groups, allowed, seed, MICROBATCH_SIZE,
                   noise_pairs=noise_pairs, uniform_loss=uniform_loss)
    if state["setup"] != setup:
        raise ValueError(f"Training settings differ for {path.name}")
    if state["step"] != steps:
        raise ValueError(f"Expected {steps} steps, got {state['step']} in {path.name}")
    if state.get("initial_sha256") is not None and state["initial_sha256"] != initial:
        raise ValueError(f"Unexpected initial weights for {path.name}")
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    return state["changed"], sha256(bytes(state["rng"].tolist())).hexdigest()


def _validate_run(steps, seeds, decode_seeds):
    for values in (seeds, decode_seeds):
        if not values or len(set(values)) != len(values):
            raise ValueError("Provide distinct seeds in each nonempty list")
    if not 1 <= steps <= 500:
        raise ValueError("Expected 1–500 training steps")


def _report(steps, summary, runs):
    return {
        "experiment": "E0", "dataset": "toy8", "model": "uniform_diffusion",
        "tokenizer_sha256": sha256(TOKENIZER.read_bytes()).hexdigest(),
        "data_sha256": sha256(TOY.read_bytes()).hexdigest(),
        "steps": steps, "microbatch_size": MICROBATCH_SIZE, "decode_steps": REFERENCE_STEPS,
        "summary": summary, "runs": runs,
    }


def compare_orders(checkpoint_dir=CHECKPOINTS, *, steps=500, seeds=SEEDS,
                   decode_seeds=DECODE_SEEDS, train_missing=False):
    """Cross the two training layouts with both prompt layouts on each frozen model."""
    _validate_run(steps, seeds, decode_seeds)
    tokenizer = noomo_tokenizer()
    allowed = support(tokenizer)
    inputs = {order: toy_groups(tokenizer, memory_order=order) for order in MEMORY_ORDERS}
    runs, summary = [], {}
    paired = {}
    for order in MEMORY_ORDERS:
        totals = {layout: [] for layout in MEMORY_ORDERS}
        for seed in seeds:
            model = _build("uniform_diffusion", tokenizer, allowed, seed)
            initial = weight_digest(model)
            path = Path(checkpoint_dir) / f"{order}-{seed}.pt"
            changed, rng = _load_or_train(path, model, inputs[order], allowed, seed, steps,
                                          train_missing)
            signature = initial, changed, rng
            if paired.setdefault(seed, signature) != signature:
                raise RuntimeError("Different initialization, replacement counts or random streams")
            frozen = weight_digest(model)
            trials = []
            for decode_seed in decode_seeds:
                trial = paired_trial(model, tokenizer, inputs, decode_seed=decode_seed)
                for layout in totals:
                    totals[layout].append(trial[layout])
                trials.append({"decode_seed": decode_seed, **trial})
            if weight_digest(model) != frozen:
                raise RuntimeError("Weights changed while evaluating prompts")
            runs.append({"seed": seed, "training_order": order, "checkpoint": path.name,
                         "initial_sha256": initial, "weights_sha256": frozen,
                         "changed_tokens": changed, "trials": trials})
        for layout, trials in totals.items():
            summary[f"{order}/{layout}"] = summarize(trials)
    return _report(steps, summary, runs)


def _cli(compare, description, *, checkpoint_dir=CHECKPOINTS):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint-dir", type=Path, default=checkpoint_dir)
    parser.add_argument("--steps", type=int, default=500, help="Expected updates per checkpoint")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--decode-seeds", nargs="+", type=int, default=DECODE_SEEDS)
    parser.add_argument("--train-missing", action="store_true", help="Train missing checkpoints once")
    parser.add_argument("--output", type=Path, help="Optional new file for the full report")
    args = vars(parser.parse_args())
    output = args.pop("output")
    if output and (output.exists() or not output.parent.is_dir()):
        parser.error("Use a new output filename inside an existing directory")
    torch.set_num_threads(1)
    report = compare(**args)
    if output:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


def main():
    _cli(compare_orders, __doc__)


if __name__ == "__main__":
    main()
