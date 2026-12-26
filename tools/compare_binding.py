"""Compare causal GPT-R and Uniform using the same binding schedules (CPU only)."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from diffusion.binding import contrasts
from diffusion.binding_control import ARCHIVE, comparison_data, manifest, models
from diffusion.binding_experiment import decode, save
from diffusion.binding_readout import COMPONENTS, geometry, grade, inspect_call, interactions
from diffusion.binding_schedule import STEPS
from diffusion.diagnose import DECODE_SEEDS, SEEDS
from diffusion.real import _greedy
from diffusion.sft import TOKENIZER, noomo_tokenizer, support
from diffusion.training import weight_digest
from modeling_gptr import GPTRForCausalLM
from tools.audit_binding import log_panel, pair_metrics


@torch.no_grad()
def run_trial(model, allowed, rows, group, draw):
    ar = isinstance(model, GPTRForCausalLM)
    if ar != (draw is None):
        raise ValueError("Only Uniform takes a decoding seed")
    batch = group.batch
    prefix, valid = batch.tokens[:, :-2], batch.valid[:, :-2]
    if ar:
        sample = _greedy(model, prefix, valid, allowed, 2).tolist()
        noise, first = None, [w[0] for w in sample]
    else:
        trace = decode(model, prefix, valid, seed=draw)
        noise, sample = trace["noise"], trace["sample"]
        first = [w[0] for w in trace["first"]]
    logits, states = inspect_call(model, prefix, valid, rows, noise)
    if logits.masked_fill(~allowed, -torch.inf).argmax(-1).tolist() != first:
        raise ValueError("Clean first token differs from native decoding")
    expected = batch.tokens[:, -2:].tolist()
    counts = grade(rows, expected, first, sample)
    panel = log_panel(logits, allowed, sorted({r[0] for r in expected}))
    layer = model.transformer.ln_f
    states = {k: v.double() for k, v in states.items()}
    pairs, margins, metrics = [], [], {}
    for i, j in contrasts(rows)["key"]:
        x, y = expected[i][0], expected[j][0]
        raw = states["raw"][[i, j]]
        final = states["normalized"][[i, j]]
        w = model.lm_head.weight[[x, y]].double()
        parts = torch.stack([states[k][i]-states[k][j] for k in COMPONENTS])
        g = geometry(raw, final, w[0]-w[1], parts, layer.weight.double(), layer.eps)
        p = pair_metrics(panel[i], panel[j], x, y)
        total = math.fsum(g[k] for k in (*COMPONENTS, "norm"))
        for value in (g["D"], total):
            if not math.isclose(value, p["D"], abs_tol=2e-5, rel_tol=1e-5):
                raise ArithmeticError("Output projection or residual sum differs from logits")
        discrepancy = max(abs(g["D"]-p["D"]), abs(total-p["D"]))
        metrics[i, j] = p
        margins.append([i, j, panel[i][x]-panel[i][y], panel[j][y]-panel[j][x]])
        pairs.append(dict(**{k: v for k, v in g.items() if k != "D"}, D=p["D"], abs_B=p["abs_B"],
                          mass=p["pair_mass"], strict=p["both"], error=discrepancy))
    joint = interactions(rows, metrics)
    return (dict(decode_seed=draw, noise=noise, first=first, sample=sample, margins=margins),
            dict(counts=counts, pairs=pairs, joint=joint))


def summarize(trials):
    counts = Counter()
    for trial in trials:
        counts.update(trial["counts"])
    pairs = [p for t in trials for p in t["pairs"]]
    joint = [p for t in trials for p in t["joint"]]
    means = {}
    for records, keys in ((pairs, ("D", "abs_B", "mass", "length", "width", *COMPONENTS, "norm")),
                          (joint, ("J", "Q"))):
        for key in keys:
            means[key] = fmean(r[key] for r in records)
            if key not in ("abs_B", "mass", "length", "width"):
                means["abs_"+key] = fmean(abs(r[key]) for r in records)
    angles = [p["cosine"] for p in pairs if p["cosine"] is not None]
    means["cosine"] = fmean(angles) if angles else None
    means["abs_cosine"] = fmean(map(abs, angles)) if angles else None
    return dict(counts=dict(counts), means=means, defined_angles=len(angles),
                positive=sum(p["D"] > 0 for p in pairs), strict=sum(p["strict"] for p in pairs),
                joint_n=len(joint), joint_direction=sum(p["direction"] for p in joint),
                joint_strict=sum(p["strict"] for p in joint),
                max_error=max(max(p["error"], p["residual_error"]) for p in pairs))


def compare_seed(seed):
    torch.set_num_threads(1)
    tok = noomo_tokenizer()
    allowed = support(tok)
    train, evaluation = comparison_data(tok)
    raw = (ARCHIVE/"trials.jsonl").read_bytes()
    ref = json.loads((ARCHIVE/"report.json").read_bytes())
    if sha256(raw).hexdigest() != ref["trials_sha256"]:
        raise ValueError("Invalid archived predictions")
    previous = {(r["loss"], r["split"], r["decode_seed"]): r for r in map(json.loads, raw.splitlines())
                if r["seed"] == seed and r["arm"] == "varied"}
    info_rows, traces, parts = [], [], defaultdict(list)
    for arm, method, model, info in models(tok, train, seed):
        scores = {}
        for name, (rows, group) in evaluation.items():
            key = "/".join((method, arm, name))
            for draw in ([None] if method == "gptr" else DECODE_SEEDS):
                trace, result = run_trial(model, allowed, rows, group, draw)
                if draw is not None:
                    old = previous[method, name, draw]
                    if trace["noise"] != old["noise"]:
                        raise ValueError("Unmatched sampling noise")
                    # The previous common evaluation covered only the first block.
                    n = 36 if name == "common" else len(rows)
                    if arm == "varied" and (trace["sample"][:n] != old["sample"] or
                                           trace["first"][:n] != [r[0] for r in old["first"]]):
                        raise ValueError("Previous Uniform predictions changed")
                traces.append(dict(method=method, arm=arm, split=name, seed=seed, **trace))
                parts[key].append(result)
            scores[name] = summarize(parts[key])
        if info["weights_sha256"] != weight_digest(model):
            raise ValueError("Evaluation changed the weights")
        info_rows.append(dict(seed=seed, arm=arm, method=method, summary=scores, **info))
        print(seed, arm, method, "verified", flush=True)
    return info_rows, traces, dict(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new output directory within an existing directory")
    runs, traces, pooled = [], [], defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for info, rows, parts in pool.map(compare_seed, SEEDS):
            runs.extend(info)
            traces.extend(rows)
            for key, values in parts.items():
                pooled[key].extend(values)
    report = dict(experiment="S06 CPU binding comparison", steps=STEPS, data_sha256=manifest(),
                  tokenizer_sha256=sha256(TOKENIZER.read_bytes()).hexdigest(), runs=runs,
                  summary={k: summarize(v) for k, v in pooled.items()})
    save(args.output, report, traces)


if __name__ == "__main__":
    main()
