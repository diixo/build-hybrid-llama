"""Replay matched prefix groups at the answer position on CPU (ADR-0019)."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import save
from diffusion.binding_factors import coefficients, POINTS, TERMS
from diffusion.binding_schedule import fit
from diffusion.binding_signal import analyze, contrasts, PIECES, QB, STAGES, summarize
from diffusion.diagnose import SEEDS
from diffusion.observation import windows
from diffusion.sft import noomo_tokenizer
from diffusion.training import weight_digest
from tools import audit_factors as previous
from tools.audit_observation import DIRECTORY, METHODS, reference as observations, SLOTS


SOURCE = previous.SOURCE.parent / "binding-factors-v1"
SOURCE_SHA256 = "b947b5dc06e1195db107e976795a10ebab8ff5d12840889172ec4b18945ddb07"


def first(row):
    return any(ref[1] == 1 for ref in row["refs"])


def reference():
    raw = (SOURCE / "report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected factors report")
    report = json.loads(raw)
    raw = (SOURCE / "trials.jsonl").read_bytes()
    if sha256(raw).hexdigest() != report["trials_sha256"]:
        raise ValueError("Unexpected factors trials")
    models = {(r["method"], r["seed"]): r for r in report["runs"]}
    original, trials = observations()  # Verify the tokenizer, data and starting windows.
    if (report["source_sha256"] != previous.SOURCE_SHA256
            or report["points"] != list(map(list, POINTS)) or models.keys() != original.keys()
            or any(m["weights_sha256"] != original[k]["weights_sha256"] for k, m in models.items())):
        raise ValueError("Incompatible comparison")
    rows = list(map(json.loads, raw.splitlines()))
    keys = {(r["method"], r["seed"], r["split"], *r["key"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Repeated observation")
    return models, rows, trials[0]["noise"]


@torch.no_grad()
def capture(model, prefix, valid, row):
    """Eight visible and eight blocked forwards in ADR-0018 order."""
    slot = row["rows"][0] % SLOTS
    traces = defaultdict(list)

    def record(name):
        def hook(module, args, out):
            # ln_f already receives the two-token tail. -2 is the answer in both layouts.
            if name == "block1":
                traces["input"].append(args[0][slot, -2].clone())
            traces[name].append(out[slot, -2].clone())
        return hook

    with ExitStack() as stack:
        for n, block in enumerate(model.transformer.h, 1):
            for site, module in (("attention", block.attn), ("mlp", block.mlp), ("block", block)):
                stack.enter_context(module.register_forward_hook(record(f"{site}{n}")))
        stack.enter_context(model.transformer.ln_f.register_forward_hook(record("normalized")))
        _, low, high, *window = row["key"]
        g, top = previous.measure(model, prefix, valid, row["rows"], window, low, high)
    visible = {}
    for name, trace in traces.items():
        if len(trace) != 16 or not torch.equal(torch.stack(trace[8:12]), torch.stack(trace[12:])):
            raise ValueError(f"Different states with hidden question at {name}")
        visible[name] = torch.stack(trace[:8])
    return visible, g, top


def sensitivity(x, g, y, alternate):
    changes = {k: (contrasts(x[k])[QB]-contrasts(y[k])[QB]).norm().item() for k in STAGES}
    return dict(qb=abs(coefficients(g)["qb"]-coefficients(alternate)["qb"]), **changes)


@torch.no_grad()
def replay(model, prefix, valid, row, precise=None):
    x, g, top = capture(model, prefix, valid, row)
    if g != row["g"] or top != row["top"]:
        raise ValueError("Different prediction from ADR-0018")
    low, high = row["key"][1:3]
    w = model.lm_head.weight
    norm = model.transformer.ln_f
    result = analyze(x, w[low].double()-w[high].double(), norm.weight, norm.eps, g)
    if precise is not None:
        y, alternate, _ = capture(precise, prefix, valid, row)
        result["precision"] = sensitivity(x, g, y, alternate)
    return result


def audit_seed(seed):
    torch.set_num_threads(1)
    models, rows, noise = reference()
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    runs, output = [], []
    for weight, method in enumerate(METHODS):
        model, info = fit(tok, train["varied"], "varied", seed=seed, loss="ce",
                          directory=DIRECTORY, choice_weight=weight, train_missing=False)
        ref = models[method, seed]
        if any(ref[k] != v for k, v in info.items()):
            raise ValueError("Different frozen model")
        precise = deepcopy(model).double()
        summary = {}
        for name, (cases, group) in evaluation.items():
            prefix, valid = group.batch.tokens[:, :-2], group.batch.valid[:, :-2]
            pairs, _ = windows(tok, cases, prefix, noise)
            tables = previous.design(cases, pairs)
            parts = {"first": [], "later": []}
            for row in rows:
                if (row["seed"], row["method"], row["split"]) != (seed, method, name):
                    continue
                if tables[tuple(row["key"][:3])] != row["rows"]:
                    raise ValueError("Different prefix order")
                part = "first" if first(row) else "later"
                extra = precise if (name, part) == ("held", "first") else None
                result = replay(model, prefix, valid, row, extra)
                parts[part].append(result)
                output.append(dict(method=method, seed=seed, split=name, key=row["key"],
                                   part=part, **result))
            if any(len(v) != ref["summary"][name][k]["n"] for k, v in parts.items()):
                raise ValueError("Different window counts")
            summary[name] = {k: summarize(v) for k, v in parts.items()}
            print(seed, method, name, *(len(v) for v in parts.values()), flush=True)
        if weight_digest(model) != info["weights_sha256"]:
            raise ValueError("Weights changed during audit")
        runs.append(dict(method=method, seed=seed, **info, summary=summary))
    return runs, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new directory within an existing parent")
    runs, records = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for models, rows in pool.map(audit_seed, SEEDS):
            runs.extend(models)
            records.extend(rows)
    report = dict(experiment="S06 hidden binding and projection", source_sha256=SOURCE_SHA256,
                  terms=TERMS, pieces=PIECES, bins=["negative", "unresolved", "positive"], runs=runs)
    save(args.output, report, records)


if __name__ == "__main__":
    main()
