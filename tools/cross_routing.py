"""Cross initial weights with corruption draws, keeping decoding fixed (ADR-0023)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path

import torch

from diffusion.binding import INPUTS
from diffusion.binding_control import comparison_data, manifest
from diffusion.binding_experiment import save
from diffusion.binding_schedule import fit, STEPS
from diffusion.diagnose import DECODE_SEEDS, REFERENCE_STEPS, SEEDS
from diffusion.sft import TOKENIZER, noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.compare_routing import (BLOCK, DIRECTORY, HEAD, MARGIN, METHODS, SIZES,
                                   measure, pair_verdict)


SOURCE = INPUTS.parent / "binding-routing-v1"
SOURCE_SHA256 = "31595aab8dcdeeea875d91130f586f9f8a309709b3a02c5da81c159965a77084"
CROSSED = DIRECTORY.parent / "binding-cross-v1"
CELLS = tuple(product(SEEDS, repeat=2))


def decompose(delta, size):
    """Equal cell weights, exact CE-to-supervised differences until serialization."""
    if (len(delta) != 3 or size <= 0 or any(len(row) != 3 for row in delta)
            or any(type(v) is not int or abs(v) > size for row in delta for v in row)):
        raise ValueError("Expected a full three by three table of count differences")
    values = [[Fraction(v, size) for v in row] for row in delta]
    mean = sum(map(sum, values)) / 9
    rows = [sum(row)/3 - mean for row in values]
    columns = [sum(col)/3 - mean for col in zip(*values)]
    residual = [[v - mean - rows[i] - columns[j] for j, v in enumerate(row)]
                for i, row in enumerate(values)]
    ss = [3*sum(x*x for x in rows), 3*sum(x*x for x in columns),
          sum(x*x for row in residual for x in row)]
    total = sum((v-mean)**2 for row in values for v in row)
    if sum(ss) != total or any(map(sum, residual)) or any(map(sum, zip(*residual))):
        raise ArithmeticError("Non-orthogonal decomposition")
    return dict(delta=delta, size=size, mean=float(mean), rows=list(map(float, rows)),
                columns=list(map(float, columns)), residual=[list(map(float, row)) for row in residual],
                rms=sqrt(ss[2]/9), ss=list(map(float, ss)),
                shares=[float(x/total) for x in ss] if total else None)


def analyze(runs):
    keyed = {(r["seed"], r["noise_seed"], r["method"]): r["summary"] for r in runs}
    if len(keyed) != len(runs) or set(keyed) != set(product(SEEDS, SEEDS, METHODS)):
        raise ValueError("Missing or repeated crossed model")
    checks = [[pair_verdict(*(keyed[i, j, m] for m in METHODS)) for j in SEEDS] for i in SEEDS]
    new = [c for i, row in enumerate(checks) for j, c in enumerate(row) if i != j]
    result = dict(cells=checks, new={k: sum(c[k] for c in new) for k in ("primary", "magnitude")})
    for split, size in SIZES.items():
        delta = [[keyed[i, j, "ce_route"][split]["counts"]["four"]
                  - keyed[i, j, "ce"][split]["counts"]["four"] for j in SEEDS] for i in SEEDS]
        result[split] = decompose(delta, size)
    return result


def design():
    return dict(arm="varied", steps=STEPS, seeds=list(SEEDS), block=BLOCK, head=HEAD,
                margin=MARGIN, decode_steps=REFERENCE_STEPS, decode_seeds=list(DECODE_SEEDS),
                data_sha256=manifest(), tokenizer_sha256=sha256(TOKENIZER.read_bytes()).hexdigest())


def reference():
    raw = (SOURCE/"report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected report for ADR-0022")
    meta = json.loads(raw)
    raw = (SOURCE/"trials.jsonl").read_bytes()
    if (sha256(raw).hexdigest() != meta["trials_sha256"]
            or any(meta[k] != v for k, v in design().items())):
        raise ValueError("Different trials or experiment design")
    models = {(r["method"], r["seed"]): r for r in meta["runs"]}
    traces = {key: [] for key in models}
    for trace in map(json.loads, raw.splitlines()):
        traces[trace["method"], trace["seed"]].append(trace)
    return models, traces


def check_training(info, row, column, diagonal):
    for key in ("initial_sha256", "schedule_sha256", "inputs_sha256", "rng_sha256"):
        expected = column if key in ("inputs_sha256", "rng_sha256") else row
        if info[key] != expected[key]:
            raise ValueError(f"Training condition mismatch: {key}")
    if diagonal and any(row[k] != v for k, v in info.items()):
        raise ValueError("Diagonal checkpoint differs")


def check_replay(run, records, original, traces, diagonal):
    if diagonal and (run != original or records != traces):
        raise ValueError("Diagonal replay differs")
    for record, ref in zip(records, traces, strict=True):
        if any(record.get(k) != ref.get(k) for k in ("method", "seed", "split", "decode_seed", "noise")):
            raise ValueError("Different sampling conditions")


def compare(cell, train_missing=False):
    torch.set_num_threads(1)
    seed, noise = cell
    diagonal = seed == noise
    models, traces = reference()
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    allowed = support(tok)
    runs, trials = [], []
    for weight, method in enumerate(METHODS):
        row = models[method, seed]
        model, info = fit(tok, train["varied"], "varied", seed=seed, noise_seed=noise, loss="ce",
                          directory=DIRECTORY if diagonal else CROSSED, route_weight=weight,
                          train_missing=train_missing)
        check_training(info, row, models[method, noise], diagonal)
        print(seed, noise, method, info["weights_sha256"], flush=True)
        if train_missing:
            continue
        summary, records = measure(model, allowed, evaluation, method, seed)
        if weight_digest(model) != info["weights_sha256"]:
            raise ValueError("Evaluation changed weights")
        run = dict(method=method, seed=seed, weight=weight, summary=summary, **info)
        check_replay(run, records, row, traces[method, seed], diagonal)
        runs.append(dict(noise_seed=noise, **run))
        trials.extend(dict(noise_seed=noise, **record) for record in records)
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
        for models, records in pool.map(compare, CELLS, [args.fit_missing]*len(CELLS)):
            runs.extend(models)
            trials.extend(records)
    if args.output:
        report = dict(experiment="S06 crossed training seeds", **design(), source_sha256=SOURCE_SHA256,
                      runs=runs, analysis=analyze(runs))
        save(args.output, report, trials)
        print(report["analysis"]["new"])


if __name__ == "__main__":
    main()
