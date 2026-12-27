"""Train the three returning families in the predeclared ADR-0030 CPU comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_families import build, paired_draw, update_loss
from diffusion.diagnose import SEEDS
from diffusion.memory_order import MICROBATCH_SIZE
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import _setup, weight_digest
from tools.trace_decoding import ALL, ROOT as PRIOR, archive
from tools.train_duration import END, NEW, digest


ROOT = PRIOR.parent / "binding-families-v1"
AR = tuple((seed, None) for seed in (*SEEDS, *(s for s, _ in NEW)))
FAMILIES = {"masked": ALL, "gptr": AR, "continuous": ALL}
JOBS = tuple((name, cell) for name, cells in FAMILIES.items() for cell in cells)


def filename(root, name, cell):
    return root / f"{name}-{cell[0]}-{cell[1]}.pt"


def run(name, cell, steps, *, fit):
    if (name, cell) not in JOBS or not 1 <= steps <= END:
        raise ValueError("Unregistered run")
    seed, noise = cell
    runs, _ = archive()
    reference = next(r for c, r in runs.items() if c == cell or (noise is None and c[0] == seed))
    expected = reference["final"]
    tok = noomo_tokenizer()
    allowed = support(tok)
    blocks = comparison_data(tok)[0]["varied"]
    model, common = build(name, tok, seed)
    setup = _setup(model, blocks, allowed, seed, MICROBATCH_SIZE)
    if common != expected["initial_sha256"] or setup["data"] != expected["schedule_sha256"]:
        raise ValueError("Unmatched initialization or schedule")
    info = dict(family=name, seed=seed, noise_seed=noise, updates=steps, common_sha256=common,
                initial_sha256=weight_digest(model), schedule_sha256=setup["data"],
                params=sum(p.numel() for p in model.parameters()), microbatch=MICROBATCH_SIZE,
                rows=steps*len(blocks[0].ids), objective="masked_ce" if name == "masked" else "ce",
                route_weight=1, learning_rate=.001, optimizer="AdamW")
    if noise is not None:
        generator = torch.Generator().manual_seed(noise)
        inputs = torch.empty((steps, *blocks[0].batch.tokens.shape), dtype=torch.long)
        times = torch.empty((steps, len(blocks[0].ids), 1))
    normal = None
    if name == "continuous":
        info["normal_seed"] = 200_000+noise
        normal = torch.Generator().manual_seed(info["normal_seed"])
    if name == "masked":
        info.update(mask_id=len(allowed), empty_rows=0, masked_letters=0, masked_eos=0, max_active_weight=0.)
    if fit:
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)

    for i in range(steps):
        batch = blocks[i % len(blocks)].batch
        draw = None
        if noise is not None:
            draw, recovered = paired_draw(batch, allowed, generator)
            inputs[i].copy_(recovered)
            times[i].copy_(draw.times)
        if name == "masked":
            active = draw.hidden.any(1)
            if not active.any():
                raise ValueError("Empty masked update")
            info["empty_rows"] += int((~active).sum())
            info["masked_letters"] += int(draw.hidden[:, -2].sum())
            info["masked_eos"] += int(draw.hidden[:, -1].sum())
            info["max_active_weight"] = max(info["max_active_weight"], 1/float(draw.times[active].min()))
        if fit:
            optimizer.zero_grad(set_to_none=True)
            update_loss(model, batch, allowed, draw, normal)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            optimizer.step()
            if (i+1) % 249 == 0:
                print(name, cell, i+1, flush=True)
    if noise is not None:
        info.update(uniform_inputs_sha256=digest(inputs), times_sha256=digest(times),
                    rng_sha256=sha256(bytes(generator.get_state().tolist())).hexdigest())
        if steps == END and (info["uniform_inputs_sha256"] != expected["inputs_sha256"]
                             or info["rng_sha256"] != expected["rng_sha256"]):
            raise ValueError("Unmatched Uniform draws")
    if fit and any(optimizer.state[p]["step"].item() != steps or not torch.isfinite(p).all()
                   for p in model.parameters()):
        raise ValueError("Incomplete AdamW updates")
    return model, info


def train(name, cell, path, *, steps=END):
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    model, info = run(name, cell, steps, fit=True)
    info["weights_sha256"] = weight_digest(model)
    with path.open("xb") as stream:
        torch.save(dict(info=info, model=model.state_dict()), stream)
    print(name, cell, round(perf_counter()-start, 2), "s", info["weights_sha256"], flush=True)


def restore(name, cell, path, *, steps=END):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model, info = run(name, cell, steps, fit=False)
    model.load_state_dict(state["model"])
    info["weights_sha256"] = weight_digest(model)
    if state["info"] != info:
        raise ValueError("Checkpoint or training controls differ")
    return model.eval().requires_grad_(False), info


def worker(job):
    torch.set_num_threads(1)
    name, cell, path = job
    train(name, cell, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--family", choices=FAMILIES)
    args = parser.parse_args()
    jobs = [(n, c, filename(args.root, n, c)) for n, c in JOBS if not args.family or n == args.family]
    if any(p.exists() for _, _, p in jobs):
        parser.error("Output already exists")
    args.root.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(worker, jobs))


if __name__ == "__main__":
    main()
