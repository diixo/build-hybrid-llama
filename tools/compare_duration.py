"""Score signed-off duration runs on the predeclared probes and final endpoint (ADR-0027)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import save
from diffusion.diagnose import DECODE_SEEDS
from diffusion.real import _build
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.compare_routing import measure
from tools.cross_routing import design
from tools.trace_routing import SOURCE, SOURCE_SHA256, probe
from tools.train_duration import (ALL, CELLS, EARLY, END, LATE, NEW, PRIOR, PRIOR_SHA,
                                  ROOT, STEPS, WINDOWS, check_prefix, controls, folder,
                                  state_info, window)


POINTS = (*EARLY, *LATE, END)
OUTPUT = PRIOR.parent / "binding-duration-v1"
THRESHOLD = .012


def analyze(points, windows, held):
    if (tuple(p["step"] for p in points) != POINTS
            or tuple(w["end"] for w in windows) != WINDOWS
            or any(not 0 <= w["delta_k"] < math.inf for w in windows)
            or type(held) is not int or not 0 <= held <= 270):
        raise ValueError("Incomplete or invalid duration metrics")

    def crossing(key, threshold):
        steps = [p["step"] for p in points if p[key] >= threshold]
        first = steps[0] if steps else None
        return dict(first=first, retained=END in steps,
                    continuous=bool(steps) and steps == list(POINTS[POINTS.index(first):]))

    common = crossing("four", 9)
    first = common["first"]
    signals = {w["end"]: w["delta_k"] > THRESHOLD for w in windows}
    forecasts = []
    for end, signal in signals.items():
        if first is None or first > end:
            following = POINTS[POINTS.index(end)+1]
            forecasts.append(dict(end=end, next=following, signal=signal, hit=first == following))
    return dict(common=common, routes=crossing("routes", 162), early_signal=signals[360],
                passed=held >= 244, forecasts=forecasts)


def tally(pairs):
    counts = dict(tp=0, fp=0, tn=0, fn=0)
    for prediction, actual in pairs:
        counts[("t" if prediction == actual else "f")+("p" if prediction else "n")] += 1
    return counts


def verdict(runs):
    if tuple((r["seed"], r["noise_seed"]) for r in runs) != ALL:
        raise ValueError("Expected ordered grid and three fresh pairs")
    grid = [r["analysis"] for r in runs[:len(CELLS)]]
    fresh = [r["analysis"] for r in runs[len(CELLS):]]
    late = [a for a in grid if (a["common"]["first"] or END) > STEPS]
    if len(late) != 7:
        raise ValueError("Unexpected number of early crossings")
    passed = sum(a["passed"] for a in grid)

    def forecasts(group, start):
        return tally((p["signal"], p["hit"]) for a in group for p in a["forecasts"] if p["end"] > start)

    return dict(passed=passed, goal_met=passed >= 7, fresh_passed=sum(a["passed"] for a in fresh),
                late=dict(reached=sum(a["common"]["first"] is not None for a in late),
                          retained=sum(a["common"]["retained"] for a in late),
                          continuous=sum(a["common"]["continuous"] for a in late)),
                late_forecast=forecasts(late, STEPS), fresh_forecast=forecasts(fresh, 0),
                fresh_endpoint=tally((a["early_signal"], a["passed"]) for a in fresh))


def reference_draws():
    expected = {}
    raw = (SOURCE/"trials.jsonl").read_bytes()
    meta = (SOURCE/"report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(meta).hexdigest() != SOURCE_SHA256 or sha256(raw).hexdigest() != json.loads(meta)["trials_sha256"]:
        raise ValueError("Missing reference trials")
    for row in map(json.loads, raw.splitlines()):
        key = (row["split"], row["decode_seed"])
        if expected.setdefault(key, row["noise"]) != row["noise"]:
            raise ValueError("Inconsistent reference noise")
    if set(expected) != {(s, d) for s in ("common", "held") for d in DECODE_SEEDS}:
        raise ValueError("Unexpected reference draws")
    return expected


def check_draws(records, seed):
    pending = reference_draws()
    for r in records:
        key = (r["split"], r["decode_seed"])
        if (r["method"] != "ce_route" or r["seed"] != seed or key not in pending
                or pending.pop(key) != r["noise"]):
            raise ValueError("Different decoding stream")
    if pending:
        raise ValueError("Missing draws")


def load_trial(root, cell, model):
    """Bind archived controls and both optimizer states to this run before scoring."""
    directory = folder(root, cell)
    row = json.loads((directory/"trace.json").read_bytes())
    if (row["seed"], row["noise_seed"]) != cell or Path(row["checkpoint"]).name != row["checkpoint"]:
        raise ValueError("Wrong run")
    ref = controls()
    cycles = row["cycles"]
    if cell in ref:
        check_prefix(row["half"], cycles[:STEPS//6], ref[cell])
    if ([c["step"] for c in cycles] != list(range(6, END+1, 6))
            or [w["end"] for w in row["windows"]] != list(WINDOWS)
            or any(w != window(cycles, w["end"], w["distance"]) for w in row["windows"])):
        raise ValueError("Invalid update history")
    keep = LATE if cell in ref else EARLY[:-1]+LATE
    if set(row["snapshots"]) != {str(t) for t in keep}:
        raise ValueError("Unexpected probes")
    initial = weight_digest(model)
    states = {}
    for t, kind, file in ((STEPS, "half", "498.pt"), (END, "final", row["checkpoint"])):
        state = torch.load(directory/file, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        setup = state["setup"]
        if (state_info(state, t) != row[kind] or weight_digest(model) != state["weights"]
                or state["initial"] != initial or setup["seed"] != cell[0]
                or setup.get("noise_seed", cell[0]) != cell[1]
                or setup["data"] != ref[CELLS[0]][0]["schedule_sha256"]
                or setup["route"]["weight"] != 1 or setup["uniform_loss"] != "ce"):
            raise ValueError("Checkpoint evidence mismatch")
        states[t] = state
    half, final = states[STEPS], states[END]
    if (dict(half["setup"], steps=END) != final["setup"]
            or not torch.equal(half["train_inputs"], final["train_inputs"][:STEPS])):
        raise ValueError("Unmatched halves")
    return row, half["model"], final["model"]


def compare(cell, root):
    torch.set_num_threads(1)
    seed, noise = cell
    tok = noomo_tokenizer()
    allowed = support(tok)
    _, evaluation = comparison_data(tok)
    model = _build("uniform_diffusion", tok, allowed, seed).eval().requires_grad_(False)
    row, mid, last = load_trial(root, cell, model)
    points = []
    if cell in CELLS:
        prior = (PRIOR/"trials.jsonl").read_bytes().splitlines()[CELLS.index(cell)]
        points = [p for p in json.loads(prior)["points"] if p["step"] in EARLY]
    draws = reference_draws()
    windows = [draws["common", d] for d in DECODE_SEEDS]
    for t in POINTS[len(points):]:
        if t in (STEPS, END):
            weights = mid if t == STEPS else last
        else:
            path = folder(root, cell)/f"{t}.pt"
            if row["snapshots"][str(t)] != sha256(path.read_bytes()).hexdigest():
                raise ValueError("Mismatched intermediate weights")
            weights = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        metrics, common, samples = probe(model, evaluation["common"], allowed, windows)
        points.append(dict(step=t, **metrics))
    summary, records = measure(model, allowed, evaluation, "ce_route", seed)
    check_draws(records, seed)
    visible = [{k: r[k] for k in samples[0]} for r in records if r["split"] == "common"]
    if common != summary["common"] or samples != visible or weight_digest(model) != row["final"]["weights_sha256"]:
        raise ValueError("Final probe does not reproduce native decoding")
    for name, size in (("common", 90), ("held", 270)):
        c = summary[name]["counts"]
        if (c["single_n"], c["four_n"], c["eight_n"]) != (180, size, size//2):
            raise ValueError("Incorrect evaluation budget")
    analysis = analyze(points, row["windows"], summary["held"]["counts"]["four"])
    print(cell, "held", summary["held"]["counts"]["four"], flush=True)
    trial = dict(seed=seed, noise_seed=noise, points=points, records=records,
                 cycles=row.pop("cycles"), windows=row.pop("windows"))
    return dict(**row, analysis=analysis, summary=summary), trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Expected a new output directory with existing parent")
    if not all((folder(args.root, cell)/"trace.json").is_file() for cell in ALL):
        parser.error("Train the full grid and three fresh pairs first")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs, trials = zip(*pool.map(compare, ALL, [args.root]*len(ALL)), strict=True)
    result = verdict(runs)
    report = dict(design(), experiment="S06 Uniform AdamW duration v1", steps=END, midpoint=STEPS,
                  method="ce_route", fresh_pairs=NEW, common_probes=POINTS, window_ends=WINDOWS,
                  dk_threshold=THRESHOLD, source_sha256=SOURCE_SHA256, trajectory_sha256=PRIOR_SHA,
                  runs=runs, analysis=result)
    save(args.output, report, trials)
    print(result)


if __name__ == "__main__":
    main()
