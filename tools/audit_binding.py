"""Retrospective CPU audit of the frozen binding-v1 trials (ADR-0013)."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from diffusion.binding import ANSWERS, FAMILIES, INPUTS, SPLITS, contrasts, load_data
from diffusion.binding_experiment import decode
from diffusion.binding_training import load_model
from diffusion.diagnose import DECODE_SEEDS, REFERENCE_STEPS, SEEDS
from diffusion.sft import TOKENIZER, noomo_tokenizer
from diffusion.training import weight_digest
from diffusion.uniform import reverse_probs


ARCHIVE = INPUTS.parent / "binding-2026-12-26"


def log_panel(scores, allowed, ids):
    """Normalize on the entire allowed vocabulary before looking up any letters."""
    if not allowed[ids].all() or not torch.isfinite(scores[:, allowed]).all():
        raise ValueError("Forbidden probe ID or non-finite clean scores")
    logp = scores.double().masked_fill(~allowed, -torch.inf).log_softmax(-1)
    return [dict(zip(ids, row, strict=True)) for row in logp[:, ids].tolist()]


def pair_metrics(left, right, x, y):
    """Left targets x and right targets y, with identical facts and noise."""
    if x == y:
        raise ValueError("Two distinct candidates required")
    a, b = left[x] - left[y], right[y] - right[x]
    d, bias = (a + b)/2, (a - b)/2
    # Compute log pair mass separately, without taking logs of rounded probabilities.
    def log_mass(p):
        return max(p[x], p[y]) + math.log1p(math.exp(-abs(p[x]-p[y])))

    def choice(m):
        return max(0., -m) + math.log1p(math.exp(-abs(m)))

    logs = log_mass(left), log_mass(right)
    outside = -fmean(logs)
    inside = fmean([choice(a), choice(b)])
    nll = -(left[x] + right[y])/2
    if not math.isclose(nll, outside + inside, rel_tol=1e-12, abs_tol=1e-12):
        raise ArithmeticError("Candidate loss decomposition failed")
    return dict(D=d, abs_D=abs(d), abs_B=abs(bias), positive=int(d > 0),
                both=int(a > 0 and b > 0), tie=int(a == 0 or b == 0),
                nll=nll, outside_nll=outside, choice_nll=inside,
                pair_mass=fmean(map(math.exp, logs)),
                target_p=(math.exp(left[x])+math.exp(right[y]))/2)


def observe(model, prefix, valid, seed, ids, archive):
    """Read-only hook on the existing sampler. Check every archived token."""
    steps = REFERENCE_STEPS
    clean, draw = [[] for _ in range(steps)], [[] for _ in range(steps)]
    logp, mode = [], []
    calls = 0

    def record(module, args, output):
        nonlocal calls
        i = calls % steps
        calls += 1
        window = args[0][:, -2:]
        logits = output.logits[:, -2:]
        allowed = module.allowed_tokens
        clean[i].extend(logits.masked_fill(~allowed, -torch.inf).argmax(-1).tolist())
        if i == 0:
            logp.extend(log_panel(logits[:, 0], allowed, ids))
        else:
            draw[i-1].extend(window.tolist())
        if i == steps-1:
            kernel = reverse_probs(logits, window, allowed, t=1/steps, s=0.)
            mode.extend(kernel.argmax(-1).tolist())

    with model.register_forward_hook(record):
        result = decode(model, prefix, valid, seed=seed)
    if calls*len(FAMILIES) != steps*len(prefix) or clean[0] != result["first"]:
        raise RuntimeError("Sampler calls or ordering changed")
    if any(result[k] != archive[k] for k in ("first", "sample", "noise")):
        raise ValueError("Predictions differ from the binding archive")
    draw[-1] = result["sample"]
    return dict(logp=logp, clean=clean, draw=draw, mode=mode)


def measure(rows, expected, trial, families):
    panel = trial["logp"]
    single = {(r.query, expected[i][0]): i for i, r in enumerate(rows) if len(r.order) == 1}
    pairs = []
    for i, j in contrasts(rows)["key"]:
        x, y = expected[i][0], expected[j][0]
        a, b = single[rows[i].query, x], single[rows[j].query, y]
        p = pair_metrics(panel[i], panel[j], x, y)
        p["single_p"] = (math.exp(panel[a][x]) + math.exp(panel[b][y]))/2
        p["family_mass"] = sum(math.exp(panel[k][v]) for k in (i, j)
                               for v in families[rows[i].family])/2
        pairs.append(p)
    out = {"pairs": pairs}
    for name, arity in (("single", 1), ("double", 2)):
        indices = [i for i, row in enumerate(rows) if len(row.order) == arity]

        def exact(windows):
            return {i for i in indices if windows[i] == expected[i]}

        first = exact(trial["clean"][0])
        last = exact(trial["draw"][-1])
        out[name] = dict(n=len(indices), clean=[len(exact(w)) for w in trial["clean"]],
                         draw=[len(exact(w)) for w in trial["draw"]], mode=len(exact(trial["mode"])),
                         lost=len(first-last), gained=len(last-first))
    return out


def summarize(parts):
    pairs = [row for part in parts for row in part["pairs"]]
    out = {"pairs": len(pairs)}
    for key in pairs[0]:
        aggregate = sum if key in ("both", "positive", "tie") else fmean
        out[key] = aggregate(p[key] for p in pairs)
    for group in ("single", "double"):
        out[group] = {}
        for key in parts[0][group]:
            items = [part[group][key] for part in parts]
            out[group][key] = ([sum(s) for s in zip(*items, strict=True)]
                               if key in ("clean", "draw") else sum(items))
    return out


def archived_inputs():
    ref = json.loads((ARCHIVE/"report.json").read_bytes())
    raw = (ARCHIVE/"trials.jsonl").read_bytes()
    for field, data in [("trials", raw), ("inputs", INPUTS.read_bytes()), ("tokenizer", TOKENIZER.read_bytes())]:
        if sha256(data).hexdigest() != ref[field + "_sha256"]:
            raise ValueError("Archive checksum mismatch for " + field)
    trials = {}
    for t in map(json.loads, raw.splitlines()):
        key = t["loss"], t["seed"], t["split"], t["decode_seed"]
        if key in trials:
            raise ValueError("Duplicate trial in archive")
        trials[key] = t
    return ref, trials


def audit():
    tok = noomo_tokenizer()
    data = load_data(tok)
    letters = {}
    for c in "ABCDEFGHIJKLMNOP":
        value, = tok.encode(" " + c, add_special_tokens=False).ids
        letters[c] = value
    families = {f: [letters[c] for c in v] for f, v in zip(FAMILIES, ANSWERS, strict=True)}
    ref, trials = archived_inputs()
    runs, example = [], []
    totals = defaultdict(list)
    for loss in ("ce", "gidd"):
        for seed in SEEDS:
            saved, = [r for r in ref["runs"] if (r["loss"], r["seed"]) == (loss, seed)]
            model, info = load_model(tok, data, loss, seed=seed)
            if any(saved[k] != v for k, v in info.items()):
                raise ValueError("Saved weights or training evidence changed")
            summary = {}
            for name, (rows, group) in data.items():
                batch = group.batch
                parts = []
                for draw in DECODE_SEEDS:
                    reference = trials.pop((loss, seed, name, draw))
                    probe = observe(model, batch.tokens[:, :-2], batch.valid[:, :-2], draw,
                                    list(letters.values()), reference)
                    parts.append(measure(rows, batch.tokens[:, -2:].tolist(), probe, families))
                    if (loss, seed, name, draw) == ("ce", 17, "combinations", 101):
                        for k in (0, 6, 12, 15):
                            example.append(dict(index=k, **rows[k].chat(),
                                                p={c: math.exp(probe["logp"][k][letters[c]]) for c in "GHIK"},
                                                clean=reference["first"][k], sample=reference["sample"][k]))
                totals[loss, name].extend(parts)
                summary[name] = summarize(parts)
                for kind in ("single", "double"):
                    s, base = summary[name][kind], saved["summary"][name]
                    for key, count in (("first", s["clean"][0]), ("final", s["draw"][-1]),
                                       ("lost", s["lost"]), ("gained", s["gained"])):
                        if count != base[kind + "_" + key]:
                            raise ValueError("Inconsistent trajectory counts")
            if weight_digest(model) != info["weights_sha256"]:
                raise RuntimeError("Evaluation changed weights")
            runs.append(dict(loss=loss, seed=seed, weights_sha256=info["weights_sha256"], summary=summary))
    if trials:
        raise ValueError("Unused trials in archive")
    return dict(trials_sha256=ref["trials_sha256"], example=example, runs=runs,
                summary={loss: {s: summarize(totals[loss, s]) for s in SPLITS} for loss in ("ce", "gidd")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON file, defaults to stdout")
    options = parser.parse_args()
    torch.set_num_threads(1)
    payload = json.dumps(audit(), ensure_ascii=False, allow_nan=False, indent=2)
    if options.output:
        with options.output.open("x", encoding="utf-8", newline="\n") as stream:
            print(payload, file=stream)
    else:
        print(payload)
