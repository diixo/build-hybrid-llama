"""Uninterrupted 996-step AdamW runs. Store evidence before any new scoring (ADR-0027)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import fmean

import torch

from diffusion.binding import INPUTS
from diffusion.binding_control import comparison_data
from diffusion.binding_schedule import STEPS, fit
from diffusion.sft import noomo_tokenizer
from tools.cross_routing import CELLS
from tools.trace_routing import Monitor, archive


NEW = ((59, 73), (83, 97), (109, 127))
ALL = CELLS + NEW
END = 2*STEPS
EARLY = (120, 240, 300, 360, 480, STEPS)
LATE = (618, 738, 858, 978)
WINDOWS = (120, 240, 360, 480, *LATE)
ROOT = INPUTS.parents[2] / "train_products" / "binding-duration-v1"
PRIOR = INPUTS.parent / "binding-trajectory-v1"
PRIOR_SHA = "2b35c96303ead7d752d1e26e34ed6dbd72956941ba2b31c2e82e839b7030074f"
HASHES = ("initial_sha256", "schedule_sha256", "weights_sha256", "rng_sha256", "inputs_sha256")


def controls():
    raw = (PRIOR/"report.json").read_bytes().replace(b"\r\n", b"\n")
    traces = (PRIOR/"trials.jsonl").read_bytes()
    if sha256(raw).hexdigest() != PRIOR_SHA or sha256(traces).hexdigest() != json.loads(raw)["trials_sha256"]:
        raise ValueError("Expected ADR-0025")
    old = archive()
    result = {}
    for cell, row in zip(CELLS, map(json.loads, traces.splitlines()), strict=True):
        if (row["seed"], row["noise_seed"]) != cell:
            raise ValueError("Unexpected trajectory order")
        result[cell] = (old[cell][0], row["cycles"])
    return result


def check_prefix(actual, cycles, reference):
    expected, history = reference
    if any(actual[k] != expected[k] for k in HASHES) or cycles != history:
        raise ValueError("Replay of first 498 steps differs")


def window(cycles, end, displacement):
    part = [c for c in cycles if end-120 < c["step"] <= end]
    if [c["step"] for c in part] != list(range(end-114, end+1, 6)):
        raise ValueError("Expected twenty consecutive cycles")
    means = {name: fmean(c[name] for c in part) for name in ("delta_q", "delta_k", "grad_q", "grad_k")}
    length = 120*means["delta_k"]
    if not 0 <= displacement <= length*(1+1e-12):
        raise ValueError("Displacement outside path bounds")
    return dict(end=end, **means, peak=max(c["peak"] for c in part),
                distance=displacement, ratio=displacement/length if length else None)


def digest(value):
    with BytesIO() as buf:
        torch.save(value, buf)
        return sha256(buf.getbuffer()).hexdigest()


def state_info(state, step):
    """Require a full AdamW step for every parameter, with finite moment tensors."""
    opt = state["optimizer"]
    group, = opt["param_groups"]
    if (group["lr"] != .001 or group["weight_decay"] != 0 or group["betas"] != (.9, .999)
            or group["eps"] != 1e-8 or not opt["state"] or set(group["params"]) != set(opt["state"])
            or state["setup"]["steps"] != step or len(state["train_inputs"]) != step):
        raise ValueError("Unexpected optimizer or data position")
    for item in opt["state"].values():
        if item["step"].item() != step or not all(
                torch.isfinite(item[k]).all() for k in ("exp_avg", "exp_avg_sq")):
            raise ValueError("Invalid AdamW state")
    return dict(initial_sha256=state["initial"], schedule_sha256=state["setup"]["data"],
                weights_sha256=state["weights"], rng_sha256=sha256(bytes(state["rng"].tolist())).hexdigest(),
                inputs_sha256=digest(state["train_inputs"]), optimizer_sha256=digest(opt))


def folder(root, cell):
    return root / f"{cell[0]}-{cell[1]}"


class Recorder(Monitor):
    """Capture matrices between steps, with no decoding inside training."""
    def __init__(self, directory, cell, ref):
        super().__init__(None, None, [], probe_steps=())
        self.directory, self.cell, self.ref = directory, cell, ref
        self.hashes, self.windows = {}, []
        self.keep = LATE if ref else EARLY[:-1]+LATE

    @torch.no_grad()
    def __call__(self, step, model, norm):
        super().__call__(step, model, norm)
        # Monitor.previous is an independent FP64 copy of Q,K after this update.
        if step in WINDOWS:
            dist = (self.previous[1]-self.start).norm().item()
            self.windows.append(window(self.cycles, step, dist))
        if step in (0, STEPS, *WINDOWS):
            self.start = self.previous[1]
        if step in self.keep:
            path = self.directory / f"{step}.pt"
            with path.open("xb") as f:
                torch.save(model.state_dict(), f)
            self.hashes[str(step)] = sha256(path.read_bytes()).hexdigest()

    def midpoint(self, state):
        self.half = state_info(state, STEPS)
        if self.ref:
            check_prefix(self.half, self.cycles, self.ref)
        with (self.directory / "498.pt").open("xb") as f:
            torch.save(state, f)
        print(self.cell, "498 verified" if self.ref else "498 fresh", flush=True)


def train(cell, root):
    torch.set_num_threads(1)
    directory = folder(root, cell)
    directory.mkdir()
    ref = controls().get(cell)
    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]
    recorder = Recorder(directory, cell, ref)
    _, info = fit(tok, blocks, "varied", seed=cell[0], noise_seed=cell[1], steps=END,
                  loss="ce", route_weight=1, train_missing=True, directory=directory,
                  observer=recorder, midpoint=recorder.midpoint)
    state = torch.load(directory/info["checkpoint"], map_location="cpu", weights_only=True)
    final = state_info(state, END)
    if (any(final[k] != info[k] for k in HASHES)
            or [z["end"] for z in recorder.windows] != list(WINDOWS)
            or len(recorder.cycles) != END//6 or recorder.buffer):
        raise ValueError("Incomplete duration trial")
    result = dict(seed=cell[0], noise_seed=cell[1], checkpoint=info["checkpoint"],
                  half=recorder.half, final=final, cycles=recorder.cycles,
                  windows=recorder.windows, snapshots=recorder.hashes)
    with (directory/"trace.json").open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False)
    print(cell, END, final["weights_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    controls()
    args.root.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(train, ALL, [args.root]*len(ALL)))


if __name__ == "__main__":
    main()
