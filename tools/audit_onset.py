"""Replay all eight Uniform steps and inspect first entries, ADR-0017. CPU only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import save
from diffusion.binding_schedule import fit
from diffusion.diagnose import REFERENCE_STEPS, SEEDS
from diffusion.observation import windows
from diffusion.onset import bounds, entry, readout, Readout
from diffusion.sft import noomo_tokenizer
from diffusion.training import weight_digest
from diffusion.uniform import _uniform_ids, reverse_probs
from tools import audit_observation as previous
from tools.audit_observation import DIRECTORY, METHODS, replay, SLOTS


SOURCE = previous.SOURCE.parent / "binding-observation-v1"
SOURCE_SHA256 = "4de37b5d00a016c8e994eb665737a8b8c67e12ed52739f54719ed1d1f18eac39"


def key(t):
    return t["method"], t["seed"], t["split"], t["decode_seed"]


def reference():
    raw = (SOURCE / "report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected observation report")
    report = json.loads(raw)
    traces = (SOURCE / "trials.jsonl").read_bytes()
    if sha256(traces).hexdigest() != report["trials_sha256"]:
        raise ValueError("Unexpected observation trials")
    models, originals = previous.reference()
    current = list(map(json.loads, traces.splitlines()))
    if (report["steps"] != REFERENCE_STEPS or report["source_sha256"] != previous.SOURCE_SHA256
            or Counter(map(key, current)) != Counter(map(key, originals))):
        raise ValueError("Mismatched runs or steps")
    archive = {key(t): t for t in originals}
    return models, [(t, archive[key(t)]) for t in current]


@torch.no_grad()
def observe(model, prefix, valid, pairs, original, path):
    """Inspect the native calls. A second generator independently verifies all draws."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected a frozen model")
    cases, rows = [], {}
    for pair in pairs:
        case = entry(path, pair, model.config.eos_token_id)
        cases.append(case)
        for side, row in enumerate(pair[:2]):
            if row in rows or pair.i % SLOTS != pair.j % SLOTS:
                raise ValueError("Expected disjoint pairs within family slots")
            rows[row] = case, side

    allowed = model.allowed_tokens
    gen = torch.Generator()
    states = {}
    calls = 0

    def capture(module, args, output):
        nonlocal calls
        group, step = divmod(calls, REFERENCE_STEPS)
        start, k = group*SLOTS, step+1
        calls += 1
        current = args[0][:, -2:]
        if step == 0:
            gen.manual_seed(original["decode_seed"])
            if not torch.equal(_uniform_ids((SLOTS, 2), allowed, gen), current):
                raise ValueError("Different initial noise")
        state = gen.get_state()
        if not torch.equal(states.setdefault(k, state), state):
            raise ValueError("Different generator state across triples")
        logits = output.logits[:, -2:]
        probs = reverse_probs(logits, current, allowed, t=1-step/REFERENCE_STEPS, s=1-k/REFERENCE_STEPS)
        sample = torch.multinomial(probs.flatten(0, 1), 1, generator=gen).view_as(current)
        if sample.tolist() != path[k][start:start+SLOTS]:
            raise ValueError("Replay disagrees with a recorded draw")
        for slot in range(SLOTS):
            if start+slot not in rows:
                continue
            case, side = rows[start+slot]
            if step < len(case["steps"]):
                x, y = case["pair"][2:]
                case["steps"][step][3+side] = readout(
                    logits[slot, 0], probs[slot, 0], allowed, int(current[slot, 0]), x, y, k)

    with model.register_forward_hook(capture):
        actual = replay(model, prefix, valid, original)
    if actual != path or calls*SLOTS != len(prefix)*REFERENCE_STEPS:
        raise ValueError("Full path differs from observation archive")
    return cases


def describe(records):
    """Each record is one pair at one input. Use x,y orientation on both sides."""
    if not records:
        return dict(n=0)
    rank = dict(same=0, correct=0, reversed=0, tie=0)
    common = dict(favored=0, other=0, neither=0)
    counts, means = Counter(), defaultdict(list)
    errors = Counter()
    for (x, y), (_, first, second, left, right) in records:
        a, b = Readout(*left), Readout(*right)
        if not a.g or not b.g:
            label = "tie"
        elif a.g*b.g > 0:
            label = "same"
        else:
            label = "correct" if a.g > 0 else "reversed"
        rank[label] += 1
        if first == second and first in (x, y):
            favored = x if a.g > 0 else y
            result = "neither" if label != "same" else ("favored" if first == favored else "other")
            common[result] += 1
        for name in ("top", "mode"):
            u, v = getattr(a, name), getattr(b, name)
            counts[name+"_same"] += u == v and u in (x, y)
            counts[name+"_correct"] += (u, v) == (x, y)
            counts[name+"_draw"] += int(u == first)+int(v == second)
        counts["changed"] += int(a.top != a.mode)+int(b.top != b.mode)
        counts["q_ties"] += a.qx == a.qy or b.qx == b.qy
        counts["flips"] += sum((w.qx-w.qy)*w.g < 0 for w in (a, b))
        means["abs_B"].append(abs(a.g+b.g)/2)
        means["abs_D"].append(abs(a.g-b.g)/2)
        means["mass_p"].append((a.px+a.py+b.px+b.py)/2)
        means["mass_q"].append((a.qx+a.qy+b.qx+b.qy)/2)
        lo, ind, hi = bounds(a.qx, b.qy)
        means["lower"].append(lo)
        means["independent"].append(ind)
        means["upper"].append(hi)
        for name in ("error", "log_error", "ideal_error", "ideal_log_error"):
            errors[name] = max(errors[name], getattr(a, name), getattr(b, name))
        errors["sum_error"] = max(errors["sum_error"], abs(a.sum32-1), abs(b.sum32-1))
    return dict(n=len(records), rank=rank, common_draw=common, **errors,
                **counts, **{k: fmean(v) for k, v in means.items()})


def summarize(trials):
    cells = {s+"_"+w: [] for s in ("risk", "entry") for w in ("shared", "apart")}
    outcomes = {s: dict(n=0, shared=0, exact=0, follow=0, retained=0)
                for s in ("same", "correct", "reversed", "one", "none")}
    by_step = [0]*REFERENCE_STEPS
    for trial in trials:
        for case in trial["cases"]:
            outcome = outcomes[case["outcome"]]
            outcome["n"] += 1
            outcome["exact"] += case["exact"]
            outcome["follow"] += case["retained"] is not None
            outcome["retained"] += case["retained"] is True
            for k, state in enumerate(case["steps"], 1):
                group = "shared" if state[0] else "apart"
                record = (case["pair"][2:], state)
                cells["risk_"+group].append(record)
                if k == case["step"]:
                    cells["entry_"+group].append(record)
                    by_step[k-1] += 1
                    outcome["shared"] += state[0]
    return dict(pairs=sum(d["n"] for d in outcomes.values()), exact=sum(d["exact"] for d in outcomes.values()),
                by_step=by_step, outcomes=outcomes, **{k: describe(v) for k, v in cells.items()})


def audit_seed(seed):
    torch.set_num_threads(1)
    refs, trials = reference()
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    models, results = [], []
    for weight, method in enumerate(METHODS):
        model, info = fit(tok, train["varied"], "varied", seed=seed, loss="ce",
                          directory=DIRECTORY, choice_weight=weight)
        ref = refs[method, seed]
        if ref["choice_weight"] != weight or any(ref[k] != v for k, v in info.items()):
            raise ValueError("Frozen checkpoint differs from the reference")
        summary = {}
        for split, (rows, group) in evaluation.items():
            batch = group.batch
            prefix, valid = batch.tokens[:, :-2], batch.valid[:, :-2]
            part = []
            for trial, original in trials:
                if key(trial)[:3] != (method, seed, split):
                    continue
                pairs, _ = windows(tok, rows, prefix, original["noise"])
                if [list(p) for p in pairs] != [c["pair"] for c in trial["cases"]]:
                    raise ValueError("Different paired questions")
                cases = observe(model, prefix, valid, pairs, original, trial["path"])
                part.append(dict(method=method, seed=seed, split=split, decode_seed=trial["decode_seed"],
                                 cases=cases))
            summary[split] = summarize(part)
            results.extend(part)
            print(seed, method, split, "verified", flush=True)
        if weight_digest(model) != info["weights_sha256"]:
            raise ValueError("Replay changed the weights")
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
    report = dict(experiment="S06 first candidate entry", source_sha256=SOURCE_SHA256,
                  steps=REFERENCE_STEPS, runs=models, summary={k: summarize(v) for k, v in groups.items()})
    save(args.output, report, trials)


if __name__ == "__main__":
    main()
