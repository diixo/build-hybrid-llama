"""Single-factor AdamW step-size diagnostic for three routing runs (ADR-0024)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import save
from diffusion.binding_schedule import fit
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.compare_routing import measure, pair_verdict
from tools.cross_routing import CROSSED, SOURCE_SHA256, check_replay, check_training, design, reference


PAIRS = ((17, 23), (23, 42), (42, 17))
RATES = (.001, .0003)
DIRECTORY = CROSSED.parent / "binding-step-v1"


def analyze(runs):
    keyed = {(r["seed"], r["noise_seed"], r["learning_rate"]): r["summary"] for r in runs}
    if len(keyed) != len(runs) or set(keyed) != {(i, j, lr) for i, j in PAIRS for lr in RATES}:
        raise ValueError("Missing or repeated learning-rate condition")
    delta, lower, original = [], [], []
    for i, j in PAIRS:
        old, new = [keyed[i, j, lr] for lr in RATES]
        delta.append(new["held"]["counts"]["four"] - old["held"]["counts"]["four"])
        lower.append(pair_verdict(old, new)["primary"])
        original.append(pair_verdict(new, old)["primary"])
    return dict(held_delta=delta, lower=all(lower), original=all(original))


def compare(cell, train_missing=False):
    torch.set_num_threads(1)
    seed, noise = cell
    models, traces = reference()
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    allowed = support(tok)
    method = "ce_route"
    row = models[method, seed]
    runs, trials = [], []
    for rate in RATES:
        model, info = fit(tok, train["varied"], "varied", seed=seed, noise_seed=noise, loss="ce",
                          directory=CROSSED if rate == RATES[0] else DIRECTORY, route_weight=1,
                          train_missing=train_missing, learning_rate=rate)
        check_training(info, row, models[method, noise], False)
        print(seed, noise, rate, info["weights_sha256"], flush=True)
        if train_missing:
            continue
        summary, records = measure(model, allowed, evaluation, method, seed)
        if weight_digest(model) != info["weights_sha256"]:
            raise ValueError("Evaluation changed weights")
        run = dict(seed=seed, noise_seed=noise, learning_rate=rate, method=method, weight=1,
                   summary=summary, **info)
        check_replay(run, records, row, traces[method, seed], False)
        runs.append(run)
        trials.extend(dict(noise_seed=noise, learning_rate=rate, **record) for record in records)
    return runs, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit-missing", action="store_true")
    mode.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("Use a fresh output directory with an existing parent")
    runs, trials = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for models, records in pool.map(compare, PAIRS, [args.fit_missing]*len(PAIRS)):
            runs.extend(models)
            trials.extend(records)
    if args.output:
        report = dict(experiment="S06 AdamW step size", **design(), source_sha256=SOURCE_SHA256,
                      rates=list(RATES), pairs=list(PAIRS), runs=runs, analysis=analyze(runs))
        save(args.output, report, trials)
        print(report["analysis"])


if __name__ == "__main__":
    main()
