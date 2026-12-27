"""Evaluate the frozen six-model observation controls in ADR-0016, CPU only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import torch

from diffusion.binding import INPUTS, FAMILIES
from diffusion.binding_control import comparison_data, manifest
from diffusion.binding_experiment import decode, save
from diffusion.binding_schedule import fit, STEPS
from diffusion.diagnose import DECODE_SEEDS, REFERENCE_STEPS, SEEDS
from diffusion.observation import effects, first_hit, Pair, transition, windows
from diffusion.sft import noomo_tokenizer, TOKENIZER
from diffusion.training import weight_digest
from tools.compare_choice import DIRECTORY, METHODS


SOURCE = INPUTS.parent / "binding-choice-v1"
SOURCE_SHA256 = "205d4e3705acbd28b179b993e75bbfef86abe03d77c7a677667028781d1b454f"
SLOTS = len(FAMILIES)


def reference():
    raw = (SOURCE / "report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected choice report")
    ref = json.loads(raw)
    records = (SOURCE / "trials.jsonl").read_bytes()
    if (sha256(records).hexdigest() != ref["trials_sha256"] or ref["steps"] != STEPS
            or ref["data_sha256"] != manifest() or ref["tokenizer_sha256"] != sha256(TOKENIZER.read_bytes()).hexdigest()):
        raise ValueError("Wrong reference data or tokenizer")
    runs = {(r["method"], r["seed"]): r for r in ref["runs"]}
    trials = list(map(json.loads, records.splitlines()))
    keys = Counter((r["method"], r["seed"], r["split"], r["decode_seed"]) for r in trials)
    if keys != Counter((m, s, name, d) for m in METHODS for s in SEEDS
                       for name in ("common", "held") for d in DECODE_SEEDS):
        raise ValueError("Incomplete or duplicated archive")
    noise = {}
    for trial in trials:
        d = trial["decode_seed"]
        if noise.setdefault(d, trial["noise"]) != trial["noise"]:
            raise ValueError("Unmatched initial noise")
    if len({v for group in noise.values() for slot in group for v in slot}) != 2*SLOTS*len(DECODE_SEEDS):
        raise ValueError("Repeated random observations")
    return runs, trials


def forward(model, prefix, valid, obs):
    inputs = torch.cat([prefix, obs], 1)
    mask = torch.cat([valid, torch.ones_like(obs, dtype=torch.bool)], 1)
    return torch.cat([
        model(inputs[i:i+SLOTS], attention_mask=mask[i:i+SLOTS], logits_to_keep=2).logits[:, 0]
        for i in range(0, len(prefix), SLOTS)
    ]).masked_fill(~model.allowed_tokens, -torch.inf)


def hit(model, prefix, valid, pair, path):
    """Take at most one shared in-prompt letter per pair. Never resample after intervention."""
    i, j, x, y, _ = pair
    call = first_hit(path, i, j, x, y)
    if call is None:
        return None
    seen = path[call-1][i][0]
    row, target = (j, y) if seen == x else (i, x)
    slot = row % SLOTS
    group = slice(row-slot, row-slot+SLOTS)
    obs = torch.tensor(path[call-1][group])
    original = forward(model, prefix[group], valid[group], obs)[slot]
    obs[slot, 0] = path[0][row][0]
    neutral = forward(model, prefix[group], valid[group], obs)[slot]
    kernel = transition(original[None], model.allowed_tokens, seen, target, call)
    return dict(row=row, call=call, seen=seen, target=target, top=int(original.argmax()),
                neutral=int(neutral.argmax()), gap=float(original[seen])-float(original[target]),
                neutral_gap=float(neutral[seen])-float(neutral[target]), draw=path[call][row][0],
                final=path[-1][row], exact=path[-1][row] == [target, model.config.eos_token_id], **kernel)


def replay(model, prefix, valid, archive):
    path = [[] for _ in range(REFERENCE_STEPS)]
    calls = 0

    def capture(module, args, output):
        nonlocal calls
        path[calls % REFERENCE_STEPS].extend(args[0][:, -2:].tolist())
        calls += 1

    with model.register_forward_hook(capture):
        trace = decode(model, prefix, valid, seed=archive["decode_seed"])
    if (calls*SLOTS != len(prefix)*REFERENCE_STEPS or trace["noise"] != archive["noise"]
            or trace["sample"] != archive["sample"] or [x[0] for x in trace["first"]] != archive["first"]):
        raise ValueError("Generation differs from archive")
    return path + [trace["sample"]]


@torch.no_grad()
def measure(tok, model, rows, batch, archive):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected frozen weights")
    prefix, valid = batch.tokens[:, :-2], batch.valid[:, :-2]
    pairs, obs = windows(tok, rows, prefix, archive["noise"])
    path = replay(model, prefix, valid, archive)
    if path[0] != obs["nn"].tolist():
        raise ValueError("Initial windows differ from archive")
    blocked = valid.clone()
    blocked[:, 15] = False
    cases = [dict(pair=p, scores={}, hit=hit(model, prefix, valid, p, path)) for p in pairs]
    for name, window in obs.items():
        if name in ("le", "he") and archive["decode_seed"] != DECODE_SEEDS[0]:
            continue  # Both tokens are fixed. No dependence on this noise stream.
        logits = forward(model, prefix, valid, window)
        control = forward(model, prefix, blocked, window)
        if any(not torch.equal(control[p.i], control[p.j]) for p in pairs):
            raise ValueError("Different responses with the question key hidden")
        prob = logits.double().softmax(-1)
        if not torch.isfinite(prob).all():
            raise ValueError("Non-finite probability")
        top = logits.argmax(-1).tolist()
        if name == "nn" and top != archive["first"]:
            raise ValueError("Mismatch with archived first calls")
        for case in cases:
            i, j, x, y, _ = case["pair"]
            m = float(logits[i, x])-float(logits[i, y])
            n = float(logits[j, y])-float(logits[j, x])
            mass = float(prob[[i, j]][:, [x, y]].sum()) / 2
            case["scores"][name] = [m, n, top[i], top[j], mass]
    for case, (a, b, left, right) in zip(cases, archive["margins"], strict=True):
        m, n = case["scores"]["nn"][:2]
        if (a, b) != case["pair"][:2] or max(abs(left-m), abs(right-n)) > 2e-6:
            raise ValueError("Different paired margins")
    return dict(seed=archive["seed"], method=archive["method"], split=archive["split"],
                decode_seed=archive["decode_seed"], cases=cases, path=path)

def summarize(trials):
    cells, tables, eos, fixed, hits = defaultdict(list), defaultdict(list), defaultdict(list), {}, []
    for t in trials:
        for case in t["cases"]:
            p = Pair(*case["pair"])
            scores = case["scores"]
            if "le" in scores:
                fixed[t["seed"], p] = scores
    for t in trials:
        for case in t["cases"]:
            p = Pair(*case["pair"])
            scores = case["scores"]
            if case["hit"] is not None:
                hits.append(case["hit"])
            for name, values in scores.items():
                m, n, a, b, mass = values
                key = (t["seed"], t["decode_seed"], p.i % SLOTS)
                cells[name].append((key, p.x, p.y, (a, b) == (p.x, p.y), m, n, mass))
            for end, group in (("n", "noise"), ("e", "eos")):
                if "l"+end in scores:
                    tables[group].append(effects(p, scores["l"+end], scores["h"+end]))
            for letter, label in (("n", "noise"), ("l", "low"), ("h", "high")):
                m, n = scores[letter+"n"][:2]
                source = scores if letter == "n" else fixed[t["seed"], p]
                a, b = source[letter+"e"][:2]
                eos[label].append(((a+b-m-n)/2, (a-b-m+n)/2))

    outcomes = {}
    for name, data in cells.items():
        four, eight = defaultdict(list), defaultdict(list)
        for key, x, y, good, *_ in data:
            four[key, x, y].append(good)
            eight[key, tuple(sorted((x, y)))].append(good)
        if any(len(v) != 2 for v in four.values()) or any(len(v) != 4 for v in eight.values()):
            raise ValueError("Incomplete orders or assignments")
        outcomes[name] = dict(n=len(data), two=sum(row[3] for row in data),
                              four_n=len(four), four=sum(map(all, four.values())),
                              eight_n=len(eight), eight=sum(map(all, eight.values())),
                              strict=sum(min(m, n) > 0 for *_, m, n, _mass in data),
                              D=fmean((m+n)/2 for *_, m, n, _mass in data),
                              abs_D=fmean(abs(m+n)/2 for *_, m, n, _mass in data),
                              abs_B=fmean(abs(m-n)/2 for *_, m, n, _mass in data),
                              mass=fmean(row[-1] for row in data))
    contrasts = {}
    for name, records in tables.items():
        stats = {k: (fmean if k in ("K", "H", "C", "I", "A_key", "A_obs") else sum)(
            r[k] for r in records) for k in records[0]}
        contrasts[name] = dict(n=len(records), **stats)
    changes = {k: dict(n=len(v), delta_D=fmean(d for d, b in v), delta_B=fmean(b for d, b in v),
                       abs_delta_D=fmean(abs(d) for d, b in v), abs_delta_B=fmean(abs(b) for d, b in v))
               for k, v in eos.items()}
    natural = dict(pairs=len(cells["nn"]), hits=len(hits),
                   by_call=[sum(h["call"] == n for h in hits) for n in range(2, REFERENCE_STEPS+1)])
    if hits:
        for field in ("top", "neutral", "mode", "draw", "final"):
            values = [h[field][0] if field == "final" else h[field] for h in hits]
            natural[field] = {k: sum(v == h[k] for v, h in zip(values, hits, strict=True))
                              for k in ("seen", "target")}
        natural.update(exact=sum(h["exact"] for h in hits),
                       corrected=sum(h["top"] != h["target"] == h["neutral"] for h in hits),
                       lost=sum(h["top"] == h["target"] != h["neutral"] for h in hits),
                       to_seen=sum(h["top"] != h["seen"] == h["mode"] for h in hits),
                       gap=fmean(h["gap"] for h in hits),
                       gap_change=fmean(h["gap"]-h["neutral_gap"] for h in hits),
                       observed_probability=fmean(h["prob"] for h in hits),
                       max_error=max(h["error"] for h in hits))
    return dict(cells=outcomes, effects=contrasts, eos_change=changes, natural=natural)


def audit_seed(seed):
    torch.set_num_threads(1)
    runs, traces = reference()
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    models, results = [], []
    for weight, method in enumerate(METHODS):
        model, info = fit(tok, train["varied"], "varied", seed=seed, loss="ce", directory=DIRECTORY,
                          choice_weight=weight)
        ref = runs[method, seed]
        if ref["choice_weight"] != weight or any(ref[k] != v for k, v in info.items()):
            raise ValueError("Mismatch with frozen checkpoint")
        summary = {}
        for split, (rows, group) in evaluation.items():
            part = [measure(tok, model, rows, group.batch, t) for t in traces
                    if (t["method"], t["seed"], t["split"]) == (method, seed, split)]
            summary[split] = summarize(part)
            results.extend(part)
            print(seed, method, split, "replayed", flush=True)
        if weight_digest(model) != info["weights_sha256"]:
            raise ValueError("Audit changed weights")
        models.append(dict(method=method, seed=seed, **info, summary=summary))
    return models, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new directory within an existing parent")
    models, trials = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for runs, records in pool.map(audit_seed, SEEDS):
            models.extend(runs)
            trials.extend(records)
    groups = defaultdict(list)
    for row in trials:
        groups[row["method"]+"/"+row["split"]].append(row)
    report = dict(experiment="S06 frozen observations", source_sha256=SOURCE_SHA256,
                  steps=REFERENCE_STEPS, runs=models, summary={k: summarize(v) for k, v in groups.items()})
    save(args.output, report, trials)


if __name__ == "__main__":
    main()
