"""Paired CPU decoding diagnostics on the eight local examples, with frozen weights."""
import argparse
from hashlib import sha256
from io import BytesIO
import json

import torch

from .real import DECODE_SEED, _build
from .sft import TOKENIZER, grade, noomo_tokenizer, support, toy_groups
from .tiny import TOY
from .training import train
from .uniform import reverse_probs, sample_uniform


BUDGETS = (1, 4, 8, 16)
REFERENCE_STEPS = 8
SEEDS = (17, 23, 42)
DECODE_SEEDS = tuple(range(DECODE_SEED, DECODE_SEED + 5))


def weight_digest(model):
    """In-process guard against updating parameters between decoding runs."""
    with BytesIO() as stream:
        torch.save(model.state_dict(), stream)
        return sha256(stream.getbuffer()).hexdigest()


def json_scores(text, expected):
    """Report strict JSON syntax and matching fields, rejecting duplicate-key matches."""
    def reject_constant(token):
        raise ValueError(token)

    duplicate = False

    def object_from_pairs(pairs):
        nonlocal duplicate
        result = dict(pairs)
        duplicate |= len(result) != len(pairs)
        return result

    try:
        decoded = json.loads(text, parse_constant=reject_constant, object_pairs_hook=object_from_pairs)
    except ValueError:
        return False, False
    return True, not duplicate and decoded == json.loads(expected)


def _measure(tokenizer, groups, rows, windows):
    results = {}
    for group, generated in zip(groups, windows, strict=True):
        targets = group.batch.tokens[:, -group.capacity:].tolist()
        for key, ids, ref in zip(group.ids, generated.tolist(), targets, strict=True):
            results[key] = grade(tokenizer, ids, ref)
    correct = [k for k, result in results.items() if result["exact"]]
    objects = [json_scores(a["text"], rows[k]["answer"]) for k, a in results.items()
               if rows[k]["task"] in ("ner", "srl")]
    return {
        "exact": len(correct), "correct_ids": correct,
        "memory": sum(rows[k]["task"] == "memory" for k in correct),
        "json_valid": sum(valid for valid, _ in objects),
        "json_match": sum(match for _, match in objects),
        "empty": sum(a["empty"] for a in results.values()),
        "truncated": sum(a["truncated"] for a in results.values()),
        "text": {k: a["text"] for k, a in results.items()},
    }


def memory_probe(model, tokenizer, group, observed, rows):
    """Cross both prompts with both original noise draws. Only memory varies in each pair."""
    pairs = {}
    for index, key in enumerate(group.ids):
        row = rows[key]
        if row["task"] == "memory":
            pairs.setdefault(row["group"], []).append(index)
    result = {}
    width = group.capacity
    for name, pair in pairs.items():
        left, right = pair
        ids = [group.ids[i] for i in pair]
        a, b = (rows[key] for key in ids)
        if a["user"] != b["user"] or a["memory"] == b["memory"]:
            raise ValueError("Expected a fixed question with two different memories")
        order = [left, right, left, right]
        tokens = observed[order].clone()
        tokens[:, -width:] = observed[[left, left, right, right], -width:]
        logits = model(tokens, attention_mask=group.batch.valid[order], logits_to_keep=width).logits
        scores = logits[:, 0].masked_fill(~model.allowed_tokens, -torch.inf)
        # Look up reference IDs only after the forward pass.
        x, y = group.batch.tokens[pair, -width].tolist()
        margins = (scores[:, x] - scores[:, y]).view(2, 2)
        best = scores.argmax(-1).view(2, 2)
        result[name] = {
            "ids": ids,
            "predictions": [[tokenizer.decode([i]).removeprefix(" ") for i in trial]
                            for trial in best.tolist()],
            "margins": margins.tolist(),
            "switches": int(((best[:, 0] == x) & (best[:, 1] == y)).sum()),
        }
    return result


def _trace(model, group, steps, rng):
    """Inspect the first and last clean predictions in the existing sampler."""
    width = group.capacity
    batch = group.batch
    start = None
    predictions = []
    posterior_mode = None
    calls = 0

    def record(module, args, output):
        nonlocal start, calls, posterior_mode
        calls += 1
        if calls == 1:
            start = args[0].clone()
        if calls in (1, steps):
            scores = output.logits[:, -width:].masked_fill(~model.allowed_tokens, -torch.inf)
            predictions.append(scores.argmax(-1))
        if calls == steps:
            # At the final transition t=1/steps, s=0, the likelihood still matters.
            posterior_mode = reverse_probs(
                output.logits[:, -width:], args[0][:, -width:], model.allowed_tokens,
                t=1 / steps, s=0.,
            ).argmax(-1)

    hook = model.register_forward_hook(record)
    try:
        sampled = sample_uniform(model, batch.tokens[:, :-width], batch.valid[:, :-width],
                                 capacity=width, steps=steps, generator=rng)
    finally:
        hook.remove()
    if calls != steps:
        raise RuntimeError("Unexpected number of model calls")
    return start, predictions[0], sampled, posterior_mode, predictions[-1]


@torch.no_grad()
def probe(model, tokenizer, groups, *, decode_seed):
    model.eval()
    rows = {r["id"]: r for r in map(json.loads, TOY.read_text(encoding="utf-8").splitlines())}
    reference = torch.Generator().manual_seed(decode_seed)
    first, memory = [], {}
    sampled = {n: [] for n in BUDGETS}
    greedy = {n: [] for n in BUDGETS}
    clean = {n: [] for n in BUDGETS}
    for group in groups:
        # Only the original eight-step run advances the stream between task groups.
        # Every other budget starts from exactly the same generator state for this group.
        state = reference.get_state()
        observed = None
        for n in BUDGETS:
            rng = reference if n == REFERENCE_STEPS else torch.Generator().set_state(state)
            inputs, initial, answer, last, raw = _trace(model, group, n, rng)
            if observed is None:
                observed = inputs
                first.append(initial)
            elif not torch.equal(inputs, observed) or not torch.equal(initial, first[-1]):
                raise RuntimeError("Initial noise or first prediction differs across budgets")
            sampled[n].append(answer)
            greedy[n].append(last)
            clean[n].append(raw)
        memory.update(memory_probe(model, tokenizer, group, observed, rows))

    def score(windows):
        return _measure(tokenizer, groups, rows, windows)

    return {
        "decode_seed": decode_seed, "memory_probe": memory, "first": score(first),
        "sample": {str(n): score(sampled[n]) for n in BUDGETS},
        "last_argmax": {str(n): score(greedy[n]) for n in BUDGETS},
        "last_clean": {str(n): score(clean[n]) for n in BUDGETS},
    }


def diagnose(*, seeds=SEEDS, decode_seeds=DECODE_SEEDS, steps=500):
    """Train once per seed. No files are written or downloaded."""
    for values in (seeds, decode_seeds):
        if not values or len(set(values)) != len(values):
            raise ValueError("Expected distinct seeds in each nonempty list")
    tokenizer = noomo_tokenizer()
    allowed, groups = support(tokenizer), toy_groups(tokenizer)
    runs = []
    for seed in seeds:
        model = _build("uniform_diffusion", tokenizer, allowed, seed)
        history = train(model, groups, allowed, steps=steps, seed=seed, microbatch_size=4)
        model.eval().requires_grad_(False)
        digest = weight_digest(model)
        trials = [probe(model, tokenizer, groups, decode_seed=s) for s in decode_seeds]
        if weight_digest(model) != digest:
            raise RuntimeError("Model weights changed during decoding")
        runs.append({"seed": seed, "weights_sha256": digest, "training": history, "trials": trials})
        del model
    return {
        "experiment": "E0", "dataset": "toy8", "model": "uniform_diffusion",
        "tokenizer_sha256": sha256(TOKENIZER.read_bytes()).hexdigest(),
        "data_sha256": sha256(TOY.read_bytes()).hexdigest(),
        "microbatch_size": 4, "budgets": list(BUDGETS), "reference_steps": REFERENCE_STEPS,
        "runs": runs,
    }


def summarize(report):
    """Count paired outcomes over the same prompts, training seeds and noise draws."""
    trials = [trial for run in report["runs"] for trial in run["trials"]]

    def totals(rows):
        fields = ("exact", "memory", "json_valid", "json_match", "truncated", "empty")
        return {field: sum(row[field] for row in rows) for field in fields}

    summary = {
        "trials": len(trials), "first": totals([t["first"] for t in trials]),
        "sample": {}, "last_argmax": {}, "last_clean": {}, "paired": {}, "memory_probe": {},
    }
    for key in map(str, report["budgets"]):
        for mode in ("sample", "last_argmax", "last_clean"):
            summary[mode][key] = totals([t[mode][key] for t in trials])
        argmax_only = sample_only = 0
        for trial in trials:
            greedy = set(trial["last_argmax"][key]["correct_ids"])
            random = set(trial["sample"][key]["correct_ids"])
            argmax_only += len(greedy - random)
            sample_only += len(random - greedy)
        summary["paired"][key] = {"argmax_only": argmax_only, "sample_only": sample_only}
    for name in trials[0]["memory_probe"]:
        pairs = [t["memory_probe"][name] for t in trials]
        changes = [a - b for pair in pairs for a, b in pair["margins"]]
        summary["memory_probe"][name] = {
            "trials": len(changes), "switches": sum(p["switches"] for p in pairs),
            "mean_margin_change": sum(changes) / len(changes),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500, help="Training updates per seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--decode-seeds", nargs="+", type=int, default=DECODE_SEEDS)
    parser.add_argument("--summary", action="store_true", help="Show aggregate paired counts only")
    args = vars(parser.parse_args())
    compact = args.pop("summary")
    torch.set_num_threads(1)
    report = diagnose(**args)
    print(json.dumps(summarize(report) if compact else report, allow_nan=False,
                     indent=2 if compact else None))


if __name__ == "__main__":
    main()
