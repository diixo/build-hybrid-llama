"""CPU-only paired CE ablation on the varied schedule in ADR-0015."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from diffusion.binding import INPUTS
from diffusion.binding_control import comparison_data, manifest
from diffusion.binding_experiment import save
from diffusion.binding_schedule import CHECKPOINTS, STEPS, fit
from diffusion.diagnose import DECODE_SEEDS, SEEDS
from diffusion.sft import TOKENIZER, noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.compare_binding import run_trial, summarize


REFERENCE = INPUTS.parent / "binding-gptr-v1"
REPORT_SHA256 = "c8a6154401ddab374b8ca047d25c1f34d10b2f641371d7e78476cc0e6236364c"
DIRECTORY = CHECKPOINTS.parent / "binding-choice-v1"
METHODS = ("ce", "ce_choice")


def reference():
    raw = (REFERENCE / "report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != REPORT_SHA256:
        raise ValueError("Unexpected reference report")
    ref = json.loads(raw)
    records = (REFERENCE / "trials.jsonl").read_bytes()
    if (sha256(records).hexdigest() != ref["trials_sha256"] or ref["steps"] != STEPS
            or ref["data_sha256"] != manifest() or ref["tokenizer_sha256"] != sha256(TOKENIZER.read_bytes()).hexdigest()):
        raise ValueError("Wrong reference predictions, budget, data or tokenizer")
    runs = {r["seed"]: r for r in ref["runs"] if (r["method"], r["arm"]) == ("ce", "varied")}
    traces = {(r["seed"], r["split"], r["decode_seed"]): r for r in map(json.loads, records.splitlines())
              if (r["method"], r["arm"]) == ("ce", "varied")}
    if set(runs) != set(SEEDS) or set(traces) != {
            (s, name, d) for s in SEEDS for name in ("common", "held") for d in DECODE_SEEDS}:
        raise ValueError("Incomplete reference comparison")
    return runs, traces


def check_model(old, current, weight):
    for key in ("initial_sha256", "schedule_sha256", "inputs_sha256", "rng_sha256"):
        if current[key] != old[key]:
            raise ValueError(f"Unmatched training conditions: {key}")
    for key in ("weights_sha256", "checkpoint"):
        if (old[key] == current[key]) != (weight == 0):
            raise ValueError(f"Unexpected match or change: {key}")


def check_trace(old, current, weight):
    fields = ("noise", "decode_seed") if weight else ("noise", "decode_seed", "first", "sample", "margins")
    for key in fields:
        if current[key] != old[key]:
            raise ValueError(f"Unmatched prediction trace: {key}")


def decompose(margins):
    """First-call binary log loss with and without the query-independent offset."""
    def nll(m):
        return max(0., -m) + math.log1p(math.exp(-abs(m)))

    actual, zero, worst = [], [], []
    for _, _, m, n in margins:
        if not math.isfinite(m) or not math.isfinite(n):
            raise ValueError("Non-finite letter margin")
        actual.append((nll(m)+nll(n))/2)
        zero.append(nll((m+n)/2))
        worst.append(min(m, n))
    r, floor = fmean(actual), fmean(zero)
    if r < floor - 1e-12:
        raise ArithmeticError("Removing the offset increased the binary loss")
    return dict(R=r, at_zero_B=floor, excess=r-floor, worst=fmean(worst))


def summary(parts):
    return dict(**summarize(parts), choice=decompose(m for part in parts for m in part["margins"]))


def compare(seed, train_missing=False):
    torch.set_num_threads(1)
    runs, previous = reference()
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    allowed = support(tok)
    models, traces, parts = [], [], defaultdict(list)
    for weight, method in enumerate(METHODS):
        model, info = fit(tok, train["varied"], "varied", seed=seed, loss="ce", directory=DIRECTORY,
                          choice_weight=weight, train_missing=train_missing)
        check_model(runs[seed], info, weight)
        print(seed, method, info["weights_sha256"], flush=True)
        if train_missing:
            continue
        metrics = {}
        for name, (rows, group) in evaluation.items():
            key = f"{method}/{name}"
            for draw in DECODE_SEEDS:
                trace, measurement = run_trial(model, allowed, rows, group, draw)
                check_trace(previous[seed, name, draw], trace, weight)
                traces.append(dict(method=method, arm="varied", seed=seed, split=name, **trace))
                parts[key].append(dict(**measurement, margins=trace["margins"]))
            metrics[name] = summary(parts[key])
            if not weight and metrics[name]["counts"] != runs[seed]["summary"][name]["counts"]:
                raise ValueError("Baseline grading changed")
        if weight_digest(model) != info["weights_sha256"]:
            raise ValueError("Evaluation changed weights")
        models.append(dict(method=method, seed=seed, choice_weight=weight, summary=metrics, **info))
    return models, traces, dict(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit-seed", type=int, choices=SEEDS)
    mode.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if args.fit_seed is not None:
        compare(args.fit_seed, train_missing=True)
        return
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new output directory within an existing directory")
    runs, trials, pooled = [], [], defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for models, traces, parts in pool.map(compare, SEEDS):
            runs.extend(models)
            trials.extend(traces)
            for key, values in parts.items():
                pooled[key].extend(values)
    report = dict(experiment="S06 Uniform CE choice", arm="varied", reference_sha256=REPORT_SHA256,
                  steps=STEPS, seeds=list(SEEDS), decode_seeds=list(DECODE_SEEDS),
                  data_sha256=manifest(), tokenizer_sha256=sha256(TOKENIZER.read_bytes()).hexdigest(),
                  runs=runs, summary={k: summary(v) for k, v in pooled.items()})
    save(args.output, report, trials)


if __name__ == "__main__":
    main()
