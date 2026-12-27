"""Collect the preregistered comparison, or verify all aggregates without checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import exp
import json
from pathlib import Path

import torch

from diffusion.binding_control import comparison_data, manifest
from diffusion.binding_experiment import save
from diffusion.diagnose import REFERENCE_STEPS
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.family_readout import DRAWS, generate_records, passed, reference_records, score
from tools.trace_decoding import ALL, SOURCE, SOURCE_SHA, archive
from tools.train_families import AR, END, FAMILIES, JOBS, ROOT, filename, restore


OUTPUT = SOURCE.parent / "binding-families-v1"
PANELS = {"uniform": ALL, **FAMILIES}


def exact_window(p, n):
    """Single-window hit probability under independent uniform reveal times."""
    if (p.ndim != 2 or p.size(1) != 4 or type(n) is not int or n < 1
            or not ((p >= 0) & (p <= 1)).all()):
        raise ValueError("Invalid conditional probabilities or step count")
    a, e, a_after_e, e_after_a = p.T
    return a*e/n + (n-1)/(2*n)*(a*e_after_a + e*a_after_e)


@torch.inference_mode()
def probabilities(model, tokens, valid):
    """Teacher-forced diagnostic only. Called after actual generation is complete."""
    mask = model.config.mask_token_id
    base = tokens.clone()
    base[:, -2:] = mask
    targets = tokens[:, -2:, None]

    def prob(x):
        z = model(x, valid, logits_to_keep=2).logits.double()
        return z.masked_fill(~model.allowed_tokens, -torch.inf).softmax(-1).gather(-1, targets).squeeze(-1)

    empty = prob(base)
    with_eos, with_letter = base.clone(), base.clone()
    with_eos[:, -1] = tokens[:, -1]
    with_letter[:, -2] = tokens[:, -2]
    return torch.column_stack((empty, prob(with_eos)[:, 0], prob(with_letter)[:, 1]))


def verdict(runs):
    if [(r["family"], r["seed"], r["noise_seed"]) for r in runs] != [
            (n, *c) for n, cells in PANELS.items() for c in cells]:
        raise ValueError("Unregistered or missing results")
    out = {}
    for name in PANELS:
        block = [r["held"]["final"] for r in runs if r["family"] == name]
        width = 3 if name == "gptr" else 9
        out[name] = {}
        for label, rows in (("grid", block[:width]), ("extra", block[width:])):
            if any(r["four_n"] != (54 if name == "gptr" else 270) for r in rows):
                raise ValueError("Wrong held denominator")
            hits = sorted(r["four"] for r in rows)
            n = sum(passed(r["four"], r["four_n"]) for r in rows)
            out[name][label] = dict(total=sum(hits), passed=n, minimum=hits[0], median=hits[len(hits)//2],
                                    goal=(n >= 7) if len(hits) == 9 else None)
    return out


def evaluate(job):
    torch.set_num_threads(1)
    name, cell, path = job
    model, info = restore(name, cell, path)
    tok = noomo_tokenizer()
    allowed = support(tok)
    evaluation = comparison_data(tok)[1]
    result = dict(info=info, trials={})
    for split, (rows, group) in evaluation.items():
        records = generate_records(model, name, group.batch, allowed)
        score(name, records, rows, group, allowed)
        result["trials"][split] = records
    if name == "masked":
        result["diagnostic"] = {}
        for split, (_, group) in evaluation.items():
            x, v, _ = group.batch
            parts = [probabilities(model, x[i:i+3], v[i:i+3]) for i in range(0, len(x), 3)]
            result["diagnostic"][split] = torch.cat(parts).tolist()
    if weight_digest(model) != info["weights_sha256"]:
        raise ValueError("Readout changed parameters")
    with path.with_suffix(".json").open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
    print(name, cell, "checked", flush=True)


def check_info(info, name, cell, source):
    seed, noise = cell
    ref = next(r["final"] for c, r in source.items() if c == cell or (noise is None and c[0] == seed))
    if ((info["family"], info["seed"], info["noise_seed"]) != (name, seed, noise)
            or info["microbatch"] != 4 or info["updates"] != END or info["rows"] != 36*END or info["route_weight"] != 1
            or info["common_sha256"] != ref["initial_sha256"]
            or info["schedule_sha256"] != ref["schedule_sha256"]
            or info["optimizer"] != "AdamW" or info["learning_rate"] != .001
            or info["objective"] != ("masked_ce" if name == "masked" else "ce")):
        raise ValueError("Unmatched training control")
    if noise is not None and (info["uniform_inputs_sha256"] != ref["inputs_sha256"]
                              or info["rng_sha256"] != ref["rng_sha256"]):
        raise ValueError("Unmatched Uniform draws")
    if name == "masked":
        active = info["rows"] - info["empty_rows"]
        letters, eos = info["masked_letters"], info["masked_eos"]
        if (info["mask_id"] != 32266 or not END <= active <= info["rows"]
                or not 0 <= letters <= active or not 0 <= eos <= active or letters+eos < active
                or not 1 <= info["max_active_weight"] <= 1+exp(9)):
            raise ValueError("Invalid masking profile")
    if name == "continuous" and info["normal_seed"] != 200_000+noise:
        raise ValueError("Different Gaussian stream")


def summarize(trials):
    source, _ = archive()
    previous = reference_records()
    tok = noomo_tokenizer()
    allowed = support(tok)
    evaluation = comparison_data(tok)[1]
    runs = []
    for cell in ALL:
        weights = source[cell]["final"]["weights_sha256"]
        run = dict(family="uniform", seed=cell[0], noise_seed=cell[1], weights_sha256=weights)
        for split, (rows, group) in evaluation.items():
            run[split] = score("uniform", previous[weights][split], rows, group, allowed)
        runs.append(run)
    levels, profiles = {}, {}
    for (name, cell), trial in zip(JOBS, trials, strict=True):
        info = trial["info"]
        check_info(info, name, cell, source)
        if name != "gptr" and levels.setdefault(cell[1], info["times_sha256"]) != info["times_sha256"]:
            raise ValueError("Unmatched noise levels")
        if name == "masked":
            profile = tuple(info[k] for k in ("empty_rows", "masked_letters", "masked_eos", "max_active_weight"))
            if profiles.setdefault(cell[1], profile) != profile:
                raise ValueError("Different mask counts for the same stream")
        run = info.copy()
        for split, (rows, group) in evaluation.items():
            result = score(name, trial["trials"][split], rows, group, allowed)
            if name == "masked":
                p = torch.tensor(trial["diagnostic"][split], dtype=torch.float64)
                if len(p) != len(rows):
                    raise ValueError("Incomplete masked diagnostic")
                one = torch.tensor([len(r.order) == 1 for r in rows])
                q = exact_window(p, REFERENCE_STEPS)
                result["expected_single"] = q[one].sum().item()
                result["expected_double"] = q[~one].sum().item()
            run[split] = result
        runs.append(run)
    if len({r["weights_sha256"] for r in runs}) != len(runs):
        raise ValueError("Duplicated model")
    return dict(experiment="S06 matched family comparison", source_sha256=SOURCE_SHA, data_sha256=manifest(),
                draws=list(DRAWS), calls={n: 2 if n == "gptr" else REFERENCE_STEPS for n in PANELS},
                analysis=verdict(runs), runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--family", choices=FAMILIES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    jobs = [(n, c, filename(args.root, n, c)) for n, c in JOBS]
    if args.generate:
        selected = [j for j in jobs if not args.family or j[0] == args.family]
        if any(not p.is_file() or p.with_suffix(".json").exists() for _, _, p in selected):
            parser.error("Expected all selected checkpoints and fresh evaluation paths")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(evaluate, selected))
    elif args.collect:
        trials = [json.loads(p.with_suffix(".json").read_bytes()) for _, _, p in jobs]
        report = summarize(trials)
        save(args.output, report, trials)
        print(report["analysis"])
    else:
        raw = (args.output/"trials.jsonl").read_bytes()
        meta = json.loads((args.output/"report.json").read_bytes())
        if sha256(raw).hexdigest() != meta.pop("trials_sha256") or meta != summarize(list(map(json.loads, raw.splitlines()))):
            raise ValueError("Family report differs")
        print("Verified", len(meta["runs"]), "models", meta["analysis"])


if __name__ == "__main__":
    main()
