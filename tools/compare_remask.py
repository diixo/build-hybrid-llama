"""Frozen Masked endpoints. Paired eight-call remasking with no reference tokens in inference."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import save
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.compare_families import OUTPUT as BASE
from tools.family_readout import DRAWS, generate_records, passed, score
from tools.train_families import FAMILIES, ROOT, filename, restore


OUTPUT = BASE.parent / "binding-remask-v1"
CACHE = ROOT.parent / OUTPUT.name
CELLS = FAMILIES["masked"]


def rates(k, scale=.5):
    hide = 0 if k == 8 else scale * min(1, (k-1)/(8-k))
    return (1 + hide*(8-k))/k, hide


def update(window, proposal, draws, k, mask, *, scale=.5):
    reveal, hide = rates(k, scale)
    return torch.where(window == mask, torch.where(draws < reveal, proposal, mask),
                       torch.where(draws < hide, mask, window))


def events(coins, n):
    # Each triplet reuses the same random stream. Count only the visible-question arm.
    u = torch.tensor(coins, dtype=torch.float32)
    if n % 3 or u.shape != (5, 8, 3, 2) or not ((u >= 0) & (u < 1)).all():
        raise ValueError("Invalid remasking draws")
    visible = torch.zeros_like(u[:, 0], dtype=torch.bool)
    count = 0
    for j, k in enumerate(range(8, 0, -1)):
        reveal, hide = rates(k)
        count += int((visible & (u[:, j] < hide)).sum())
        visible = torch.where(visible, u[:, j] >= hide, u[:, j] < reveal)
    if not visible.all():
        raise ValueError("Incomplete final reveal")
    return count * (n // 3)


def assignments(rows):
    blocks = defaultdict(list)
    for i, row in enumerate(rows):
        if len(row.order) == 2:
            blocks[tuple(sorted(zip(row.order, row.values)))].append(i)
    if any(len(b) != 4 for b in blocks.values()):
        raise ValueError("Incomplete four-question group")
    return list(blocks.values())


def upper(p, blocks):
    u = [max(a*e, a*e_after_a, e*a_after_e) for a, e, a_after_e, e_after_a in p]
    return sum(min(u[i] for i in block) for block in blocks)/len(blocks)


def changes(old, new, targets, blocks):
    totals = Counter()
    for a, b in zip(old, new, strict=True):
        left, right = [[p == t for p, t in zip(r["final"], targets, strict=True)] for r in (a, b)]
        for group in blocks:
            for label, x, y in (("gained", left, right), ("lost", right, left)):
                totals[label+"_four"] += all(y[i] for i in group) and not all(x[i] for i in group)
                totals[label+"_double"] += sum(y[i] and not x[i] for i in group)
    return dict(totals)


def worker(job):
    torch.set_num_threads(1)
    root, cache, cell = job
    model, info = restore("masked", cell, filename(root, "masked", cell))
    tok = noomo_tokenizer()
    rows, group = comparison_data(tok)[1]["held"]
    allowed = support(tok)
    coins, observed = [], []

    def transition(window, proposal, u, k, mask):
        coins.append(u)
        result = update(window, proposal, u, k, mask)
        observed.append(int(((window != mask) & (result == mask)).sum()))
        return result

    records = generate_records(model, "masked", group.batch, allowed, transition=transition)
    score("masked", records, rows, group, allowed)
    draws = torch.stack(coins).reshape(5, 2, len(rows)//3, 8, 3, 2)
    if not (draws == draws[:, :1, :1]).all():
        raise ValueError("Expected shared triplet draws")
    digest = info["weights_sha256"]
    if weight_digest(model) != digest:
        raise ValueError("Remasking altered weights")
    panel = draws[:, 0, 0].tolist()
    actual = torch.tensor(observed).reshape(5, 2, -1).sum(dim=(0, 2))
    if not (actual == events(panel, len(rows))).all():
        raise ValueError("Observed reopening count differs from draws")
    data = dict(weights_sha256=digest, records=records, coins=panel, actual=int(actual[0]))
    with (cache / f"{cell[0]}-{cell[1]}.json").open("x", encoding="utf8") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    print(cell, "checked", flush=True)


def summary(trials):
    raw = (BASE / "trials.jsonl").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != json.loads((BASE / "report.json").read_bytes())["trials_sha256"]:
        raise ValueError("Changed baseline journal")
    prior = [t for t in map(json.loads, raw.splitlines()) if t["info"]["family"] == "masked"]
    tok = noomo_tokenizer()
    rows, group = comparison_data(tok)[1]["held"]
    targets = group.batch.tokens[:, -2:].tolist()
    allowed = support(tok)
    blocks = assignments(rows)
    runs = []
    for cell, old, new in zip(CELLS, prior, trials, strict=True):
        info = old["info"]
        if (cell != (info["seed"], info["noise_seed"]) or new["weights_sha256"] != info["weights_sha256"]
                or new["coins"] != trials[0]["coins"]):
            raise ValueError("Unmatched weights or draws")
        if new["actual"] != events(new["coins"], len(rows)):
            raise ValueError("Inconsistent reopening count")
        a, b = old["trials"]["held"], new["records"]
        before, after = [score("masked", records, rows, group, allowed)["final"] for records in (a, b)]
        if any(x[f] != y[f] for x, y in zip(a, b) for f in ("first", "hidden_first")):
            raise ValueError("Different first prediction")
        runs.append(dict(seed=cell[0], noise_seed=cell[1], weights_sha256=new["weights_sha256"],
                         before=before, after=after, passed=passed(after["four"], after["four_n"]),
                         order_ceiling=upper(old["diagnostic"]["held"], blocks),
                         **changes(a, b, targets, blocks)))
    return dict(source_sha256=digest, draws=list(DRAWS), steps=8, scale=.5,
                reopened=events(trials[0]["coins"], len(rows)), runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.generate:
        args.cache.mkdir(parents=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(worker, [(args.root, args.cache, cell) for cell in CELLS]))
    elif args.collect:
        trials = [json.loads((args.cache / f"{a}-{b}.json").read_bytes()) for a, b in CELLS]
        save(args.output, summary(trials), trials)
    else:
        report = json.loads((args.output / "report.json").read_bytes())
        raw = (args.output / "trials.jsonl").read_bytes()
        if (sha256(raw).hexdigest() != report.pop("trials_sha256")
                or report != summary(list(map(json.loads, raw.splitlines())))):
            raise ValueError("Remasking report differs")
        print("Verified", len(report["runs"]), "paired remasking runs")


if __name__ == "__main__":
    main()
