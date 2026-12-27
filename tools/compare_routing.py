"""Paired supervised attention experiment. Only --fit-seed trains (ADR-0022)."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import math
from pathlib import Path
from statistics import fmean

import torch

from diffusion.binding import FAMILIES, contrasts
from diffusion.binding_control import comparison_data, manifest
from diffusion.binding_experiment import decode, save
from diffusion.binding_routing import BLOCK, HEAD, QUESTION, VALUES, forward_scores
from diffusion.binding_schedule import CHECKPOINTS, STEPS, fit
from diffusion.diagnose import DECODE_SEEDS, REFERENCE_STEPS, SEEDS
from diffusion.sft import TOKENIZER, noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.compare_binding import run_trial
from tools.compare_choice import REPORT_SHA256, check_model, check_trace, reference


DIRECTORY = CHECKPOINTS.parent / "binding-routing-v1"
METHODS = ("ce", "ce_route")
SIZES = {"common": 90, "held": 270}
MARGIN = 2e-5


@torch.no_grad()
def letter_weights(model, allowed, prefix, valid, trace, *, observe=None):
    """Replay the first call with the original triplet shape and no target tokens."""
    window = torch.tensor(trace["noise"], dtype=torch.long)
    slots = len(FAMILIES)
    candidates = prefix[:, VALUES][valid[:, 0]]
    if window.shape != (slots, 2) or torch.isin(window, candidates).any():
        raise ValueError("Expected three full-noise windows without either letter")
    visible = torch.ones_like(window, dtype=torch.bool)
    weights = []
    for start in range(0, len(prefix), slots):
        part = slice(start, start + slots)
        tokens = torch.cat((prefix[part], window), 1)
        mask = torch.cat((valid[part], visible), 1)
        logits, scores = forward_scores(model, tokens, mask)
        first = logits[:, 0].masked_fill(~allowed, -torch.inf).argmax(-1)
        if first.tolist() != trace["first"][part]:
            raise ValueError("First prediction changed under observation")
        attention = scores.double().masked_fill(~mask, -torch.inf).softmax(-1)
        weights.extend(attention[:, VALUES].tolist())
        if observe is not None:
            observe(part, logits, scores[:, VALUES])
    return weights


def check_hidden(rows, noise, hidden):
    if (hidden["noise"] != noise or len(hidden["sample"]) != len(rows)
            or len(hidden["first"]) != len(rows)):
        raise ValueError("Unmatched hidden control")
    for a, b in contrasts(rows)["key"]:
        if any(hidden[k][a] != hidden[k][b] for k in ("first", "sample")):
            raise ValueError("Answer depends on a hidden question")


def diagnostics(rows, weights, expected, sample):
    if not len(weights) == len(rows) == len(expected) == len(sample):
        raise ValueError("Incomplete routing trial")
    masses, correct = [], {}
    groups = defaultdict(list)
    for i, (r, w) in enumerate(zip(rows, weights, strict=True)):
        if len(w) != 2 or not all(math.isfinite(a) and a >= 0 for a in w) or sum(w) > 1+1e-12:
            raise ValueError("Invalid attention weights")
        if len(r.order) == 2:
            target = r.order.index(r.query)
            masses.append(sum(w))
            correct[i] = w[target] - w[1-target] > MARGIN
            groups[tuple(sorted(zip(r.order, r.values)))].append(i)
    pairs = contrasts(rows)["key"]
    successes = sum(correct[i] and correct[j] for i, j in pairs)
    families, combinations = Counter(), Counter()
    for group in groups.values():
        if len(group) != 4:
            raise ValueError("Expected two questions in two orders")
        row = rows[group[0]]
        ok = all(sample[i] == expected[i] for i in group)
        families[row.family] += ok
        combinations["".join(sorted(row.values))] += ok
    return dict(pairs=len(pairs), routes=successes, mass=fmean(masses),
                four=sum(families.values()), families=dict(families), combinations=dict(combinations))


def audit_trial(model, allowed, rows, group, draw):
    # run_trial checks the complete first-slot logits when the query key is hidden.
    trace, result = run_trial(model, allowed, rows, group, draw)
    batch = group.batch
    prefix, valid = batch.tokens[:, :-2], batch.valid[:, :-2]
    weights = letter_weights(model, allowed, prefix, valid, trace)
    blocked = valid.clone()
    blocked[:, QUESTION] = False
    hidden = decode(model, prefix, blocked, seed=draw)
    check_hidden(rows, trace["noise"], hidden)
    detail = diagnostics(rows, weights, batch.tokens[:, -2:].tolist(), trace["sample"])
    if detail["four"] != result["counts"]["four"]:
        raise ValueError("Inconsistent four-answer totals")
    trace.update(attention=weights, hidden_first=hidden["first"], hidden_sample=hidden["sample"])
    return trace, dict(counts=result["counts"], attention=detail)


def summarize(parts):
    if len(parts) != len(DECODE_SEEDS):
        raise ValueError("Expected all decoding streams")
    counts, families, combinations = Counter(), Counter(), Counter()
    for part in parts:
        counts.update(part["counts"])
        families.update(part["attention"]["families"])
        combinations.update(part["attention"]["combinations"])
    if any(2*t["attention"]["pairs"] != t["counts"]["double_n"]
           or t["counts"]["four_n"]*len(parts) != counts["four_n"] for t in parts):
        raise ValueError("Unbalanced draws")
    return dict(counts=dict(counts), routes=sum(t["attention"]["routes"] for t in parts),
                mass=fmean(t["attention"]["mass"] for t in parts),
                by_family=dict(families), by_combination=dict(combinations),
                by_draw={str(d): t["counts"]["four"] for d, t in zip(DECODE_SEEDS, parts, strict=True)})


def pair_verdict(control, supervised):
    primary = magnitude = True
    for split, size in SIZES.items():
        old, new = control[split]["counts"], supervised[split]["counts"]
        if any(c["four_n"] != size or c["single_n"] != 180 for c in (old, new)):
            raise ValueError("Different evaluation budget")
        primary &= new["four"] > old["four"] and new["single"] >= old["single"]
        magnitude &= new["four"] * 10 >= size
    return dict(primary=primary, magnitude=primary and magnitude)


def verdict(runs):
    mapped = {(r["method"], r["seed"]): r["summary"] for r in runs}
    if len(mapped) != len(runs) or set(mapped) != {(m, s) for m in METHODS for s in SEEDS}:
        raise ValueError("Missing or repeated model")
    checks = [pair_verdict(*(mapped[m, s] for m in METHODS)) for s in SEEDS]
    return {k: all(c[k] for c in checks) for k in ("primary", "magnitude")}


def measure(model, allowed, evaluation, method, seed):
    """Run the same visible and hidden trials for the original and crossed designs."""
    summary, records = {}, []
    for name, (rows, group) in evaluation.items():
        parts = []
        for draw in DECODE_SEEDS:
            trace, part = audit_trial(model, allowed, rows, group, draw)
            records.append(dict(method=method, seed=seed, split=name, **trace))
            parts.append(part)
        summary[name] = summarize(parts)
    return summary, records


def compare(seed, train_missing=False):
    torch.set_num_threads(1)
    archived, previous = reference()
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    allowed = support(tok)
    results, trials = [], []
    for weight, method in enumerate(METHODS):
        model, info = fit(tok, train["varied"], "varied", seed=seed, loss="ce", directory=DIRECTORY,
                          route_weight=weight, train_missing=train_missing)
        check_model(archived[seed], info, weight)
        print(seed, method, info["weights_sha256"], flush=True)
        if train_missing:
            continue
        summary, records = measure(model, allowed, evaluation, method, seed)
        for trace in records:
            check_trace(previous[seed, trace["split"], trace["decode_seed"]], trace, weight)
        trials.extend(records)
        for name in summary:
            if weight == 0 and summary[name]["counts"] != archived[seed]["summary"][name]["counts"]:
                raise ValueError("Baseline grading differs from ADR-0014")
        if weight_digest(model) != info["weights_sha256"]:
            raise ValueError("Evaluation changed weights")
        results.append(dict(method=method, seed=seed, weight=weight, summary=summary, **info))
    return results, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit-seed", type=int, choices=SEEDS)
    mode.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.fit_seed is not None:
        compare(args.fit_seed, train_missing=True)
        return
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a fresh output directory with an existing parent")
    runs, trials = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for models, records in pool.map(compare, SEEDS):
            runs.extend(models)
            trials.extend(records)
    report = dict(experiment="S06 supervised attention", arm="varied", steps=STEPS,
                  block=BLOCK, head=HEAD, margin=MARGIN, seeds=list(SEEDS),
                  decode_steps=REFERENCE_STEPS, decode_seeds=list(DECODE_SEEDS),
                  reference_sha256=REPORT_SHA256, data_sha256=manifest(),
                  tokenizer_sha256=sha256(TOKENIZER.read_bytes()).hexdigest(),
                  runs=runs, verdict=verdict(runs))
    save(args.output, report, trials)
    print(report["verdict"])


if __name__ == "__main__":
    main()
