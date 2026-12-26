"""S06 matched training for a causal reference and two Uniform objectives (ADR-0014)."""
import argparse
from hashlib import sha256
import json

import torch

from .binding import INPUTS, encode_rows
from .binding_schedule import design, fit, group
from .diagnose import SEEDS
from .sft import TOKENIZER, noomo_tokenizer


ARCHIVE = INPUTS.parent / "binding-schedule-v1"
METHODS = ("gptr", "ce", "gidd")


def schedules():
    _, varied, _ = design()
    matched = [block[:12] + varied[i % 3][12:] for i, block in enumerate(varied)]
    shared = [r._replace(block=i) for i, block in enumerate(varied[:3]) for r in block]
    return {"matched": matched, "varied": varied}, shared


def comparison_data(tok):
    blocks, shared = schedules()
    _, _, held = design()
    train = {arm: [group(rows, f"block-{i}", tok) for i, rows in enumerate(cycle)]
             for arm, cycle in blocks.items()}
    evaluation = {"common": (shared, group(shared, "common", tok)),
                  "held": (held, group(held, "held", tok))}
    return train, evaluation


def manifest():
    blocks, shared = schedules()
    _, _, held = design()
    items = {arm: {str(i): rows for i, rows in enumerate(cycle)} for arm, cycle in blocks.items()}
    items.update(common={"common": shared}, held={"0": held})
    return {k: sha256(encode_rows(v)).hexdigest() for k, v in items.items()}


def models(tok, train, seed, *, train_missing=False):
    """Validate every model against the reference before yielding any pairwise claims."""
    ref = json.loads((ARCHIVE / "report.json").read_bytes())
    hashes = manifest()
    if (ref["tokenizer_sha256"] != sha256(TOKENIZER.read_bytes()).hexdigest()
            or any(ref["data_sha256"][k] != hashes[k] for k in ("varied", "held"))):
        raise ValueError("Wrong tokenizer or baseline schedule")
    shared = {}
    for arm, blocks in train.items():
        for method in METHODS:
            model, info = fit(tok, blocks, arm, seed=seed, loss=method, train_missing=train_missing)
            if arm == "varied" and method != "gptr":
                baseline, = [r for r in ref["runs"] if (r["seed"], r["arm"], r["loss"]) == (seed, arm, method)]
                if any(baseline[k] != v for k, v in info.items()):
                    raise ValueError("Previous Uniform run differs from archive")
            for key, scope in [("initial_sha256", "all"), ("schedule_sha256", arm),
                               ("rng_sha256", method == "gptr"), ("inputs_sha256", (arm, method == "gptr"))]:
                if shared.setdefault((key, scope), info[key]) != info[key]:
                    raise ValueError(f"Mismatch in {key}")
            yield arm, method, model, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(manifest())
    if args.fit_seed is not None:
        tok = noomo_tokenizer()
        train, _ = comparison_data(tok)
        for arm, method, _, info in models(tok, train, args.fit_seed, train_missing=True):
            print(args.fit_seed, arm, method, info["weights_sha256"], flush=True)
