"""Compare the ADR-0026 hybrid to the nine fixed AdamW controls on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import save
from diffusion.binding_schedule import fit
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.compare_routing import measure, pair_verdict
from tools.cross_routing import (CELLS, CROSSED, check_replay, check_training,
                                 design, reference)
from tools.trace_routing import SOURCE_SHA256, archive


DIRECTORY = CROSSED.parent / "binding-muon-v1"


def analyze(runs):
    keyed = {(r["seed"], r["noise_seed"]): r["summary"] for r in runs}
    if len(keyed) != len(runs) or set(keyed) != set(CELLS):
        raise ValueError("Missing or repeated hybrid cell")
    adam, control = archive(), archive("ce")
    counts = {name: dict(primary=0, magnitude=0) for name in ("adamw", "hybrid")}
    deltas = []
    for cell in CELLS:
        old = adam[cell][0]["summary"]
        new = keyed[cell]
        ce = control[cell][0]["summary"]
        for name, summary in (("adamw", old), ("hybrid", new)):
            for k, ok in pair_verdict(ce, summary).items():
                counts[name][k] += ok
        delta = dict(seed=cell[0], noise_seed=cell[1], improved=pair_verdict(old, new)["primary"])
        for split in ("common", "held"):
            a, b = old[split]["counts"], new[split]["counts"]
            delta[split] = {k: b[k]-a[k] for k in ("single", "four", "eight")}
        deltas.append(delta)
    return dict(vs_ce=counts, strict=all(d["improved"] for d in deltas), deltas=deltas)


def compare(cell):
    torch.set_num_threads(1)
    seed, noise = cell
    old = archive()[cell][0]
    models, traces = reference()
    method = "ce_route"
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    model, info = fit(tok, train["varied"], "varied", seed=seed, noise_seed=noise, loss="ce",
                      directory=DIRECTORY, route_weight=1, muon=True, train_missing=True)
    if info["checkpoint"] != old["checkpoint"].removesuffix(".pt")+"-muon-v1.pt":
        raise ValueError("Expected named hybrid checkpoint")
    check_training(info, old, old, False)
    summary, records = measure(model, support(tok), evaluation, method, seed)
    check_replay(None, records, models[method, seed], traces[method, seed], False)
    if weight_digest(model) != info["weights_sha256"]:
        raise ValueError("Evaluation changed weights")
    print(seed, noise, summary["held"]["counts"]["four"], flush=True)
    return (dict(method=method, seed=seed, noise_seed=noise, summary=summary, **info),
            [dict(noise_seed=noise, **r) for r in records])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Expected new directory with existing parent")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs, trials = zip(*pool.map(compare, CELLS), strict=True)
    result = analyze(runs)
    save(args.output, dict(experiment="S06 split Muon + AdamW v1", **design(),
                           source_sha256=SOURCE_SHA256, runs=runs, analysis=result),
         [record for group in trials for record in group])
    print(result["vs_ce"], result["strict"])


if __name__ == "__main__":
    main()
