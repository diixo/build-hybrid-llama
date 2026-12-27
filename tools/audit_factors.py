"""Measure all eight matched prefixes on frozen pre-entry windows (ADR-0018)."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import torch

from diffusion.binding import FAMILIES
from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import save
from diffusion.binding_factors import coefficients, legacy, POINTS, summarize
from diffusion.binding_schedule import fit
from diffusion.diagnose import REFERENCE_STEPS, SEEDS
from diffusion.observation import windows
from diffusion.sft import noomo_tokenizer
from diffusion.training import weight_digest
from tools import audit_onset as previous
from tools.audit_observation import DIRECTORY, forward, METHODS, SLOTS
from tools.compare_choice import reference as baseline


SOURCE = previous.SOURCE.parent / "binding-onset-v1"
SOURCE_SHA256 = "a5520ae40e6297a3ea0c6c714563143b4e38e70a13ebe43bdc3cd8235843c276"


def reference():
    raw = (SOURCE / "report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected onset report")
    report = json.loads(raw)
    raw = (SOURCE / "trials.jsonl").read_bytes()
    if sha256(raw).hexdigest() != report["trials_sha256"]:
        raise ValueError("Unexpected onset trials")
    models, sources = previous.reference()
    original, traces = baseline()
    for seed in SEEDS:
        if models["ce", seed]["weights_sha256"] != original[seed]["weights_sha256"]:
            raise ValueError("CE weights differ from ADR-0014")
    paths = {previous.key(t): t["path"] for t, _ in sources}
    records = list(map(json.loads, raw.splitlines()))
    if (report["source_sha256"] != previous.SOURCE_SHA256 or report["steps"] != REFERENCE_STEPS
            or Counter(map(previous.key, records)) != Counter(paths.keys())):
        raise ValueError("Incomplete or incompatible onset archive")
    return models, [(t, paths[previous.key(t)]) for t in records], traces


def design(rows, pairs):
    """Map (family, lexical low ID, high ID) to rows in POINTS order."""
    groups, blocks = defaultdict(dict), {}
    for pair in pairs:
        i, j, x, y, low = pair
        a, z = rows[i], rows[j]
        group = a.family, low, (y if low == x else x)
        b = 1 if low == x else -1
        p = 1 if a.values[0] < a.values[1] else -1
        if (low not in (x, y) or x == y or z != a._replace(query=a.family[1])
                or a.query != a.family[0] or i % SLOTS != j % SLOTS or a.family != FAMILIES[i % SLOTS]
                or (a.order == a.family) != (b*p == 1)
                or blocks.setdefault(group, a.block) != a.block):
            raise ValueError("Inconsistent orientation or group")
        table = groups[group]
        if (1, b, p) in table:
            raise ValueError("Duplicate assignment and position")
        table[1, b, p], table[-1, b, p] = i, j
    if not groups or any(len(t) != 8 for t in groups.values()):
        raise ValueError("Missing prefix variants")
    return {key: [table[point] for point in POINTS] for key, table in groups.items()}


def origins(rows, pairs, trials):
    """Collect sources for a single model and split. Both archived margins point to x."""
    jobs, skipped = defaultdict(list), 0
    for trial, path in trials:
        draw = trial["decode_seed"]
        for pair, case in zip(pairs, trial["cases"], strict=True):
            i, j, x, y, low = pair
            b = 1 if low == x else -1
            high = y if low == x else x
            if list(pair[:4]) != case["pair"] or len(case["steps"]) != (case["step"] or REFERENCE_STEPS):
                raise ValueError("Inconsistent onset rows or steps")
            for step, (shared, _, _, left, right) in enumerate(case["steps"], 1):
                a, z = path[step-1][i], path[step-1][j]
                if (a == z) != shared or a[0] in (x, y) or z[0] in (x, y):
                    raise ValueError("Expected matched status before first entry")
                if not shared:
                    skipped += 1
                    continue
                key = (rows[i].family, low, high, *a)
                jobs[key].append((draw, step, i, j, b*left[0], b*right[0], left[1], right[1]))
    return jobs, skipped


def verify_sources(indices, g, top, refs):
    for _, _, i, j, a, b, x, y in refs:
        left, right = indices.index(i), indices.index(j)
        if ((top[left], top[right]) != (x, y)
                or max(abs(g[left]-a), abs(g[right]-b)) > 2e-6):
            raise ValueError("Different prediction from ADR-0017")


def check_first(indices, g, top, refs, archive):
    """Reconstruct J and Q directly from the differently signed ADR-0014 margins."""
    first = [(d, i, j) for d, k, i, j, *_ in refs if k == 1]
    if not first:
        return
    draws = {d for d, _, _ in first}
    pairs = list(zip(indices[:4], indices[4:]))
    if len(draws) != 1 or sorted((i, j) for _, i, j in first) != sorted(pairs):
        raise ValueError("Incomplete first call")
    margins, predicted = archive[first[0][0]]
    contrasts = {}
    for n, (i, j) in enumerate(pairs):
        _, b, p = POINTS[n]
        m, v = margins[i, j]
        if ((top[n], top[n+4]) != (predicted[i], predicted[j])
                or max(abs(g[n]-b*m), abs(g[n+4]+b*v)) > 2e-6):
            raise ValueError("Different prediction from ADR-0014")
        contrasts[b*p, b] = (m+v)/2
    c = coefficients(g)
    for order in (1, -1):
        u, v = contrasts[order, 1], contrasts[order, -1]
        j, q = legacy(c, order)
        if max(abs(j-(u+v)/2), abs(q-(u-v)/2)) > 2e-6:
            raise ValueError("Different J or Q from ADR-0014")


@torch.no_grad()
def measure(model, prefix, valid, indices, window, low, high):
    """Keep the original family slot. Only the two-token window is supplied."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected a frozen model")
    slot = indices[0] % SLOTS
    triple = [i-slot+j for i in indices for j in range(SLOTS)]
    inputs, mask = prefix[triple], valid[triple]
    obs = torch.tensor(window).expand(len(triple), 2)
    logits = forward(model, inputs, mask, obs)[slot::SLOTS]
    mask[:, 15] = False
    blocked = forward(model, inputs, mask, obs)[slot::SLOTS]
    if not torch.equal(blocked[:4], blocked[4:]):
        raise ValueError("Different logits with the question key hidden")
    g = logits[:, low].double()-logits[:, high].double()
    return g.tolist(), logits.argmax(-1).tolist()


def audit_split(tok, model, rows, batch, trials, archive):
    prefix, valid = batch.tokens[:, :-2], batch.valid[:, :-2]
    pairs, _ = windows(tok, rows, prefix, trials[0][1][0][:SLOTS])
    tables = design(rows, pairs)
    jobs, skipped = origins(rows, pairs, trials)
    records, initial, later = [], [], []
    for key, refs in sorted(jobs.items()):
        cube = tables[key[:3]]
        g, top = measure(model, prefix, valid, cube, key[3:], *key[1:3])
        verify_sources(cube, g, top, refs)
        if archive is not None:
            check_first(cube, g, top, refs, archive)
        row = dict(key=key, rows=cube, refs=[v[:4] for v in refs], g=g, top=top)
        records.append(row)
        (initial if any(v[1] == 1 for v in refs) else later).append(row)
    if len(initial) != len(tables)*len(trials):
        raise ValueError("Missing or repeated first windows")
    return dict(skipped=skipped, all=summarize(records), first=summarize(initial),
                later=summarize(later)), records


def audit_seed(seed):
    torch.set_num_threads(1)
    models, trials, originals = reference()
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    runs, output = [], []
    for weight, method in enumerate(METHODS):
        model, info = fit(tok, train["varied"], "varied", seed=seed, loss="ce",
                          directory=DIRECTORY, choice_weight=weight)
        ref = models[method, seed]
        if ref["choice_weight"] != weight or any(ref[k] != v for k, v in info.items()):
            raise ValueError("Different frozen model")
        summary = {}
        for name, (rows, group) in evaluation.items():
            part = [(t, path) for t, path in trials if previous.key(t)[:3] == (method, seed, name)]
            old = None
            if method == "ce":
                old = {}
                for t, path in part:
                    d = t["decode_seed"]
                    prev = originals[seed, name, d]
                    if path[0][:SLOTS] != prev["noise"]:
                        raise ValueError("Different initial ID from ADR-0014")
                    old[d] = ({(i, j): (u, v) for i, j, u, v in prev["margins"]}, prev["first"])
            summary[name], records = audit_split(tok, model, rows, group.batch, part, old)
            output.extend(dict(method=method, seed=seed, split=name, **rec) for rec in records)
            print(seed, method, name, len(records), flush=True)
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
    report = dict(experiment="S06 matched prefix factors", source_sha256=SOURCE_SHA256,
                  points=POINTS, runs=runs)
    save(args.output, report, records)


if __name__ == "__main__":
    main()
