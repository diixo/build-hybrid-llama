"""Share Uniform training noise within memory pairs and compare with independent draws."""
from pathlib import Path

import torch

from .data import AnswerBatch
from .diagnose import DECODE_SEEDS, SEEDS, weight_digest
from .memory_order import (
    CHECKPOINTS, _cli, _load_or_train, _report, _rows, _validate_run, reference_trial, summarize,
)
from .real import _build
from .sft import noomo_tokenizer, support, toy_groups


def memory_pairs(rows):
    """Pair by task metadata, never by adjacency or answer ID."""
    groups = {}
    for key, row in rows.items():
        if row["task"] == "memory":
            groups.setdefault(row["group"], []).append(key)
    if not groups:
        raise ValueError("No memory pairs")
    for ids in groups.values():
        if len(ids) != 2:
            raise ValueError("Expected two examples per memory group")
        a, b = (rows[key] for key in ids)
        if (a["user"] != b["user"] or a["memory"] == b["memory"]
                or a["answer"] == b["answer"]):
            raise ValueError("Expected a fixed question with two facts and different targets")
    return tuple(tuple(ids) for ids in groups.values())


def exchanged_groups(groups, pairs):
    """Exchange prompts and grading targets. Each batch slot keeps its random stream."""
    partners = {a: b for a, b in pairs}
    partners.update({b: a for a, b in pairs})
    result = []
    for group in groups:
        ids = tuple(partners.get(key, key) for key in group.ids)
        order = [group.ids.index(key) for key in ids]
        batch = AnswerBatch(*(tensor[order] for tensor in group.batch))
        result.append(group._replace(ids=ids, batch=batch))
    return result


def final_probe(original, exchanged, rows, pairs):
    """Two trials per pair, both scored in the original fact order, including EOS."""
    results = {}
    for left, right in pairs:
        predictions, exact = [], []
        for a, b in ((original, exchanged), (exchanged, original)):
            predictions.append([a["text"][left], b["text"][right]])
            exact.append([left in a["correct_ids"], right in b["correct_ids"]])
        results[rows[left]["group"]] = {
            "predictions": predictions, "exact": exact, "switches": sum(map(all, exact)),
        }
    return results


def summarize_noise(trials):
    summary = summarize(trials)
    summary["final_switches"] = {
        name: sum(t["final_probe"][name]["switches"] for t in trials)
        for name in summary["switches"]
    }
    return summary


def compare_noise(checkpoint_dir=CHECKPOINTS, **options):
    """Vary only the coupling of the Uniform noise in memory pairs."""
    return _compare_memory(checkpoint_dir, vary_loss=False, **options)


def _compare_memory(checkpoint_dir, *, vary_loss, steps=500, seeds=SEEDS,
                    decode_seeds=DECODE_SEEDS, train_missing=False):
    """Keep the original prompt, sampler, initialization and draw budget in both arms."""
    _validate_run(steps, seeds, decode_seeds)
    rows = _rows()
    pairs = memory_pairs(rows)
    tokenizer = noomo_tokenizer()
    allowed = support(tokenizer)
    groups = toy_groups(tokenizer, memory_order="memory_first")
    exchanged = exchanged_groups(groups, pairs)
    runs = []
    if vary_loss:
        factor = "uniform_loss"
        variants = (("gidd", "memory_first", (), "gidd"), ("ce", "denoise_ce", (), "ce"))
    else:
        factor = "noise"
        variants = (("independent", "memory_first", (), "gidd"), ("shared", "paired_noise", pairs, "gidd"))
    totals = {mode: [] for mode, *_ in variants}
    for seed in seeds:
        signature = None
        windows = {}
        for mode, name, links, objective in variants:
            model = _build("uniform_diffusion", tokenizer, allowed, seed)
            initial = weight_digest(model)
            path = Path(checkpoint_dir) / f"{name}-{seed}.pt"
            changed, rng = _load_or_train(path, model, groups, allowed, seed, steps, train_missing,
                                          noise_pairs=links, uniform_loss=objective)
            # Shared draws can change the number of actual replacements. A change
            # of loss alone must preserve it as well as the full draw budget.
            current = initial, rng, changed if vary_loss else None
            if signature is not None and signature != current:
                raise RuntimeError("Different initialization, random streams or replacement counts")
            signature = current
            frozen = weight_digest(model)
            trials = []
            for decode_seed in decode_seeds:
                result, noise = reference_trial(model, tokenizer, groups, rows, decode_seed=decode_seed)
                reference = windows.setdefault(decode_seed, noise)
                if any(not torch.equal(x, y) for x, y in zip(reference, noise, strict=True)):
                    raise RuntimeError("Initial noise differs across checkpoints")
                other, extra = reference_trial(model, tokenizer, exchanged, rows, decode_seed=decode_seed)
                if any(not torch.equal(x, y) for x, y in zip(noise, extra, strict=True)):
                    raise RuntimeError("Initial noise differs after exchanging facts")
                final = final_probe(result["sample"], other["sample"], rows, pairs)
                trials.append({"decode_seed": decode_seed, **result, "final_probe": final})
            if weight_digest(model) != frozen:
                raise RuntimeError("Weights changed while evaluating prompts")
            totals[mode].extend(trials)
            runs.append({factor: mode, "seed": seed, "checkpoint": path.name,
                         "initial_sha256": initial, "weights_sha256": frozen, "rng_sha256": rng,
                         "changed_tokens": changed, "summary": summarize_noise(trials), "trials": trials})
    summary = {mode: summarize_noise(trials) for mode, trials in totals.items()}
    report = _report(steps, summary, runs)
    report["memory_order"] = "memory_first"
    if vary_loss:
        report["noise"] = "independent"
    else:
        report["shared_pairs"] = [list(pair) for pair in pairs]
    return report


if __name__ == "__main__":
    _cli(compare_noise, __doc__)
