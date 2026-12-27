"""Revisit every final binding checkpoint once, keyed by weight digest (ADR-0031)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import torch

from diffusion.binding_control import comparison_data, manifest
from diffusion.binding_experiment import save
from diffusion.real import _build
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.family_readout import DRAWS, generate_records, passed, reference_records, score
from tools.trace_decoding import ROOT as DURATION, SOURCE


TAGS = ("2026-12-26 schedule gptr choice observation onset factors signal attention bridge "
        "routing cross step trajectory muon duration decoding paths").split()
OUTPUT = SOURCE.parent / "binding-revisit-v1"
CACHE = DURATION.parent / OUTPUT.name
FOLDERS = {"2026-12-26": "binding-v1", "schedule": "binding-schedule", "gptr": "binding-schedule"}


def describe(tag, row, key):
    """Use the earliest training record for a weight, keeping all later references."""
    family = "gptr" if row.get("method") == "gptr" else "uniform"
    method = row.get("method", row.get("loss", "ce_route"))
    seed = row["seed"]
    noise = None if family == "gptr" else row.get("noise_seed", seed)
    folder = Path(FOLDERS.get(tag, "binding-"+tag+"-v1"))
    if tag == "duration":
        folder /= f"{seed}-{noise}"
    initial = row.get("final", row)["initial_sha256"]
    return dict(family=family, method=method, arm=row.get("arm", "legacy" if tag == TAGS[0] else "varied"),
                seed=seed, noise_seed=noise, weights_sha256=key, initial_sha256=initial,
                checkpoint=(folder/row["checkpoint"]).as_posix(),
                updates=500 if tag == TAGS[0] else 996 if tag == "duration" else 498,
                optimizer="Muon+AdamW" if tag == "muon" else "AdamW",
                learning_rate=row.get("learning_rate", .001), sources=[])


def catalog():
    result = {}
    for tag in TAGS:
        d = SOURCE.parent / ("binding-"+tag+("" if tag == TAGS[0] else "-v1"))
        report = json.loads((d/"report.json").read_bytes())
        raw = (d/("trials.jsonl.gz" if tag == "decoding" else "trials.jsonl")).read_bytes()
        if sha256(raw).hexdigest() != report["trials_sha256"]:
            raise ValueError(f"Wrong journal for {tag}")
        if tag == "paths":
            by_pair = {}
            for line in map(json.loads, raw.splitlines()):
                cell = line["seed"], line["noise_seed"]
                if by_pair.setdefault(cell, line["weights_sha256"]) != line["weights_sha256"]:
                    raise ValueError("Different weights for a diagnostic cell")
        for row in report["runs"]:
            key = (by_pair[row["seed"], row["noise_seed"]] if tag == "paths"
                   else row.get("final", row)["weights_sha256"])
            if key not in result:
                result[key] = describe(tag, row, key)
            result[key]["sources"].append(d.name)
    if len(result) != 72 or sum(len(r["sources"]) for r in result.values()) != 162:
        raise ValueError("Unexpected historical inventory")
    return list(result.values())


def check_training(inputs, arm, train, held_prefix):
    blocks = train[arm] if arm in train else train["varied"][:1]
    expected = torch.stack([b.batch.tokens[:, :18] for b in blocks])
    if arm not in ("legacy", "fixed", "varied", "matched") or not torch.equal(
            inputs[:, :, :18], expected[torch.arange(len(inputs)) % len(blocks)]):
        raise ValueError("Training prefix or order differs")
    known = set(map(tuple, expected.flatten(0, 1).tolist()))
    if known.intersection(map(tuple, held_prefix.tolist())):
        raise ValueError("Evaluation prefix appeared in training")


def load_model(row, tok, allowed, train, held_prefix):
    path = DURATION.parent / row["checkpoint"]
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = _build("gptr" if row["family"] == "gptr" else "uniform_diffusion", tok, allowed, row["seed"])
    if (weight_digest(model) != row["initial_sha256"] or len(state["train_inputs"]) != row["updates"]
            or state["setup"]["seed"] != row["seed"]):
        raise ValueError("Historical initialization or training length differs")
    check_training(state["train_inputs"], row["arm"], train, held_prefix)
    model.load_state_dict(state["model"])
    if weight_digest(model) != row["weights_sha256"]:
        raise ValueError("Wrong historical weights")
    return model.eval().requires_grad_(False)


def worker(job):
    torch.set_num_threads(1)
    row, path, prior = job
    tok = noomo_tokenizer()
    allowed = support(tok)
    train, evaluation = comparison_data(tok)
    rows, group = evaluation["held"]
    double = [i for i, r in enumerate(rows) if len(r.order) == 2]
    model = load_model(row, tok, allowed, train, group.batch.tokens[double, :18])
    if (prior is not None) != (row["updates"] == 996):
        raise ValueError("Expected archived predictions only for duration models")
    records = prior if prior is not None else generate_records(model, row["family"], group.batch, allowed)
    score(row["family"], records, rows, group, allowed)
    if weight_digest(model) != row["weights_sha256"]:
        raise ValueError("Evaluation altered weights")
    with path.open("x", encoding="utf8") as f:
        json.dump(dict(weights_sha256=row["weights_sha256"], records=records), f, separators=(",", ":"))
    print(row["checkpoint"], "checked", flush=True)


def summary(entries, trials, original):
    if set(original) != {r["weights_sha256"] for r in entries if r["updates"] == 996}:
        raise ValueError("Incomplete or unexpected duration reference")
    tok = noomo_tokenizer()
    allowed = support(tok)
    rows, group = comparison_data(tok)[1]["held"]
    runs = []
    for row, trial in zip(entries, trials, strict=True):
        key = row["weights_sha256"]
        records = trial["records"]
        if key != trial["weights_sha256"] or (key in original and records != original[key]["held"]):
            raise ValueError("Wrong model or archived predictions")
        results = score(row["family"], records, rows, group, allowed)
        final = results["final"]
        if final["four_n"] != (54 if row["family"] == "gptr" else 270):
            raise ValueError("Wrong held denominator")
        runs.append(dict(**row, **results, passed=passed(final["four"], final["four_n"])))
    return dict(experiment="S06 all historical binding endpoints", draws=list(DRAWS),
                data_sha256=manifest(), runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    entries = catalog()
    original = reference_records()
    jobs = [(row, args.cache/(row["weights_sha256"]+".json"), original.get(row["weights_sha256"], {}).get("held"))
            for row in entries]
    if args.generate:
        if not all((DURATION.parent/r["checkpoint"]).is_file() for r in entries):
            parser.error("Missing historical weights")
        args.cache.mkdir(parents=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(worker, jobs))
    elif args.collect:
        trials = [json.loads(path.read_bytes()) for _, path, _ in jobs]
        save(args.output, summary(entries, trials, original), trials)
    else:
        raw = (args.output/"trials.jsonl").read_bytes()
        report = json.loads((args.output/"report.json").read_bytes())
        trials = list(map(json.loads, raw.splitlines()))
        if (sha256(raw).hexdigest() != report.pop("trials_sha256")
                or summary(entries, trials, original) != report):
            raise ValueError("Revisit report differs")
        print("Verified", len(trials), "historical models")


if __name__ == "__main__":
    main()
