"""Trace nine CPU replays without selecting a checkpoint on held (ADR-0025)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from diffusion.binding import INPUTS, contrasts
from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import decode, save
from diffusion.binding_readout import grade
from diffusion.binding_routing import BLOCK, HEAD, VALUES, labels
from diffusion.binding_schedule import STEPS, fit
from diffusion.diagnose import DECODE_SEEDS
from diffusion.sft import noomo_tokenizer, support
from tools.compare_routing import diagnostics, letter_weights, summarize
from tools.cross_routing import CELLS, design


POINTS = (6, 60, 120, 180, 240, 300, 360, 390, 420, 450, 468, 480, 492, 498)
SOURCE = INPUTS.parent / "binding-cross-v1"
SOURCE_SHA256 = "cc1024464aff8ee1aa38d7b3d1fc351d7c349665daafa356bd70f8e8c1955b5a"
FIELDS = ("decode_seed", "noise", "first", "sample", "attention")


def archive(method="ce_route"):
    raw = (SOURCE/"report.json").read_bytes().replace(b"\r\n", b"\n")
    trials = (SOURCE/"trials.jsonl").read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected ADR-0023")
    data = json.loads(raw)
    if (sha256(trials).hexdigest() != data["trials_sha256"]
            or any(data[k] != v for k, v in design().items())):
        raise ValueError("Unexpected trials or design")
    runs = {(r["seed"], r["noise_seed"]): (r, []) for r in data["runs"] if r["method"] == method}
    for r in map(json.loads, trials.splitlines()):
        if r["method"] == method and r["split"] == "common":
            runs[r["seed"], r["noise_seed"]][1].append({k: r[k] for k in FIELDS})
    return runs


def validate(old, records, info, final, actual):
    for key in ("initial_sha256", "inputs_sha256", "weights_sha256",
                "rng_sha256", "schedule_sha256", "checkpoint"):
        if info[key] != old[key]:
            raise ValueError(f"Training replay mismatch: {key}")
    if final != old["summary"]["common"] or actual != records:
        raise ValueError("Final common replay differs")


def losses(logits, scores, allowed, which, targets):
    use = which >= 0
    full = logits[use].double().masked_fill(~allowed, -torch.inf)
    ce = F.cross_entropy(full.transpose(1, 2), targets[use], reduction="none")
    route = F.cross_entropy(scores[use].double(), which[use])
    return [*ce.mean(0).tolist(), route.item()]


def copies(rows, tokens, sample):
    pairs = contrasts(rows)["key"]
    return tuple(sum(all(sample[k] == [int(tokens[k, slot]), int(tokens[k, -1])] for k in (i, j))
                     for i, j in pairs) for slot in VALUES)


def constant(rows, expected, sample):
    """Exploratory. Same valid answer through both orders, questions and assignments."""
    groups = {}
    for i, row in enumerate(rows):
        if len(row.order) == 2:
            groups.setdefault((row.family, tuple(sorted(row.values))), []).append(i)
    total = 0
    for indices in groups.values():
        if len(indices) != 8:
            raise ValueError("Expected complete groups of eight")
        value = sample[indices[0]]
        total += all(sample[i] == value for i in indices) and any(expected[i] == value for i in indices)
    return total


def analyze(data):
    if tuple(row["step"] for row in data) != POINTS:
        raise ValueError("Missing or out of order checkpoints")
    result = {}
    for key, threshold in (("four", 9), ("routes", 162)):
        first = next((r["step"] for r in data if r[key] >= threshold), None)
        last = data[-1][key]
        result[key] = dict(first=first, final=last, lost=first is not None and last < threshold)
    return result


@torch.no_grad()
def probe(model, common, allowed, noise):
    rows, group = common
    tokens, valid = group.batch.tokens, group.batch.valid
    prefix, mask = tokens[:, :-2], valid[:, :-2]
    which = labels(prefix, mask)
    targets = tokens[:, -2:]
    expected = targets.tolist()
    parts, samples, errors = [], [], []
    left = right = same = 0

    def observe(part, logits, scores):
        # Complete aligned triples in common contain either one or two facts throughout.
        if (which[part] >= 0).all():
            errors.append(losses(logits, scores, allowed, which[part], targets[part]))

    for draw, reference in zip(DECODE_SEEDS, noise, strict=True):
        trial = decode(model, prefix, mask, seed=draw)
        if trial["noise"] != reference:
            raise ValueError("Changed initial decoding window")
        first = [pair[0] for pair in trial["first"]]
        weights = letter_weights(model, allowed, prefix, mask, dict(trial, first=first), observe=observe)
        counts = grade(rows, expected, first, trial["sample"])
        attention = diagnostics(rows, weights, expected, trial["sample"])
        parts.append(dict(counts=counts, attention=attention))
        samples.append(dict(decode_seed=draw, first=first, sample=trial["sample"],
                            noise=trial["noise"], attention=weights))
        l, r = copies(rows, tokens, trial["sample"])
        same += constant(rows, expected, trial["sample"])
        left += l
        right += r
    final = summarize(parts)
    n = final["counts"]
    if len(errors)*3 != n["double_n"] or n["double_n"] != 360:
        raise ValueError("Expected 360 two-fact rows")
    letter, eos, route = map(fmean, zip(*errors, strict=True))
    metrics = dict(letter_ce=letter, eos_ce=eos, field_ce=route, copy_left=left, copy_right=right,
                   constant_eight=same, routes=final["routes"], mass=final["mass"], single=n["single"], four=n["four"],
                   letter_four=n["letter_four"], double=n["double"])
    return metrics, final, samples


class Monitor:
    def __init__(self, common, allowed, records, *, probe_steps=POINTS):
        self.probe_steps = probe_steps
        self.common, self.allowed = common, allowed
        self.noise = [r["noise"] for r in records]
        self.cycles, self.points, self.buffer = [], [], []

    @torch.no_grad()
    def __call__(self, step, model, norm):
        w = model.transformer.h[BLOCK].attn.c_attn.weight

        def qk(t):
            return t.reshape(3, 2, 32, 64)[:2, HEAD].double()

        current = qk(w)
        if not step:
            self.previous = current
            return
        dq, dk = (current - self.previous).norm(dim=(1, 2)).tolist()
        gq, gk = qk(w.grad).norm(dim=(1, 2)).tolist()
        self.previous = current
        self.buffer.append(dict(grad=float(norm), grad_q=gq, grad_k=gk, delta_q=dq, delta_k=dk))
        if step % 6 == 0:
            means = {k: fmean(p[k] for p in self.buffer) for k in self.buffer[0]}
            self.cycles.append(dict(step=step, peak=max(p["grad"] for p in self.buffer), **means))
            self.buffer.clear()
        if step in self.probe_steps:
            model.eval()
            try:
                metrics, self.final, self.samples = probe(model, self.common, self.allowed, self.noise)
                self.points.append(dict(step=step, **metrics))
            finally:
                model.train()


def replay(cell):
    torch.set_num_threads(1)
    seed, noise = cell
    old, records = archive()[cell]
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    monitor = Monitor(evaluation["common"], support(tok), records)
    with TemporaryDirectory() as folder:
        _, info = fit(tok, train["varied"], "varied", seed=seed, noise_seed=noise, loss="ce",
                      train_missing=True, directory=folder, route_weight=1, observer=monitor)
    validate(old, records, info, monitor.final, monitor.samples)
    if len(monitor.cycles) != STEPS // 6 or monitor.buffer:
        raise ValueError("Incomplete training cycles")
    result = analyze(monitor.points)
    print(seed, noise, result, flush=True)
    return dict(seed=seed, noise_seed=noise, **info, analysis=result), dict(
        seed=seed, noise_seed=noise, cycles=monitor.cycles, points=monitor.points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Expected a new directory with existing parent")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs, trials = zip(*pool.map(replay, CELLS), strict=True)
    save(args.output, dict(experiment="S06 supervised routing trajectories", **design(),
                           source_sha256=SOURCE_SHA256, points=POINTS, runs=runs), trials)


if __name__ == "__main__":
    main()
