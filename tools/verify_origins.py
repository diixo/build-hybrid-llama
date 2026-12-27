"""Recount the nine binding protocols on their own splits. Optionally replay earlier memory tasks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from diffusion.binding import load_data
from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import score
from diffusion.binding_readout import grade
from diffusion.binding_schedule import datasets
from diffusion.sft import noomo_tokenizer
from tools.revisit_binding import catalog


BASE = Path(__file__).resolve().parents[1] / "docs" / "experiments"
TAGS = ("2026-12-26", "schedule", "gptr", "choice", "routing", "cross", "step", "muon", "duration")
KEYS = ("seed", "noise_seed", "learning_rate", "arm", "method", "loss")


def check(runs, records, splits, *, legacy):
    """The first two protocols log two-token first windows. Later ones log only first letters."""
    fields = [k for k in KEYS if k in runs[0]]

    def cell(row):
        return tuple(row[k] for k in fields)

    groups = {cell(run): defaultdict(list) for run in runs}
    if len(groups) != len(runs):
        raise ValueError("Duplicate training cell")
    for r in records:
        if cell(r) not in groups or r["split"] not in splits:
            raise ValueError("Unexpected cell or split")
        groups[cell(r)][r["split"]].append(r)
    for run in runs:
        draws = [None] if run.get("method") == "gptr" else list(range(101, 106))
        if set(run["summary"]) != set(splits):
            raise ValueError("Unexpected original splits")
        for name, (rows, group) in splits.items():
            trials = groups[cell(run)][name]
            if [r["decode_seed"] for r in trials] != draws:
                raise ValueError("Missing or repeated original draw")
            targets = group.batch.tokens[:, -2:].tolist()
            reference = run["summary"][name]
            counts = Counter()
            for r in trials:
                counts.update((score if legacy else grade)(rows, targets, r["first"], r["sample"]))
            if legacy and "arm" in fields:
                # binding_schedule kept only these four families of counts.
                counts = {k: v for k, v in counts.items()
                          if k.startswith(("single_", "double_", "key_", "order_"))}
            if dict(counts) != (reference if legacy else reference["counts"]):
                raise ValueError(f"Different original counts for {cell(run)}, {name}")


def decisions(tag, report, records):
    from tools import compare_duration, compare_muon, compare_routing, compare_step, cross_routing

    methods = {"routing": compare_routing.verdict, "cross": cross_routing.analyze,
               "step": compare_step.analyze, "muon": compare_muon.analyze,
               "duration": compare_duration.verdict}
    if tag not in methods:
        return
    runs = report["runs"]
    if tag == "duration":
        for run, raw in zip(runs, records, strict=True):
            hits = run["summary"]["held"]["counts"]["four"]
            if (any(run[k] != raw[k] for k in ("seed", "noise_seed"))
                    or compare_duration.analyze(raw["points"], raw["windows"], hits) != run["analysis"]):
                raise ValueError("Different duration analysis")
    if methods[tag](runs) != report["verdict" if tag == "routing" else "analysis"]:
        raise ValueError(f"Different original decision for {tag}")


def recount():
    # catalog verifies journal hashes and keeps all aliases of the same weights.
    entries = {r["weights_sha256"]: r["sources"] for r in catalog()}
    tok = noomo_tokenizer()
    common = comparison_data(tok)[1]
    earlier = {"2026-12-26": load_data(tok), "schedule": datasets(tok)[1]}
    result = defaultdict(dict)
    for tag in TAGS:
        path = BASE / ("binding-" + tag + ("" if tag == TAGS[0] else "-v1"))
        report = json.loads((path / "report.json").read_bytes())
        runs = report["runs"]
        records = list(map(json.loads, (path / "trials.jsonl").read_bytes().splitlines()))
        decisions(tag, report, records)
        if tag == "duration":
            records = [dict(r, noise_seed=job["noise_seed"]) for job in records for r in job["records"]]
        if tag == "choice" and any(r["arm"] != "varied" for r in records):
            raise ValueError("Unexpected data order")
        check(runs, records, earlier.get(tag, common), legacy=tag in earlier)
        for run in runs:
            digest = run.get("final", run)["weights_sha256"]
            if path.name not in entries[digest] or path.name in result[digest]:
                raise ValueError("Incorrect source for training weights")
            result[digest][path.name] = run["summary"]
    if result.keys() != entries.keys() or sum(map(len, result.values())) != 93:
        raise ValueError("Incomplete coverage of original models")
    return result


def compare_memory(name, evaluate, root=BASE):
    saved = json.loads((root / (name + "-2026-12-26.json")).read_bytes())
    if saved != json.loads(json.dumps(evaluate(), allow_nan=False)):
        raise ValueError(f"Original memory report differs for {name}")


def replay_memory():
    from diffusion import grid_experiment, memory_loss, memory_noise, memory_order, memory_transfer
    from tools import audit_ce_bridge

    for name, fn in (
        ("toy8-memory-order", memory_order.compare_orders),
        ("toy8-memory-noise", memory_noise.compare_noise),
        ("toy8-memory-loss", memory_loss.compare_losses),
        ("toy8-transfer", memory_transfer.evaluate),
        ("toy8-known-digits", lambda: memory_transfer.evaluate(known_digits=True)),
        ("toy8-ce-bridge", audit_ce_bridge.evaluate),
        ("memory-grid", grid_experiment.compare_grid),
    ):
        compare_memory(name, fn)
        print("Reproduced", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", action="store_true", help="Also read the 18 local pre-binding checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print("Recounted original splits for", len(recount()), "binding endpoints")
    if args.memory:
        replay_memory()
