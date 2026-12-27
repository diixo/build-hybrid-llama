"""Log paired one- and eight-transition decoding on the frozen ADR-0027 weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import torch

from diffusion.binding import FAMILIES, contrasts
from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import _Window
from diffusion.binding_routing import QUESTION
from diffusion.diagnose import DECODE_SEEDS
from diffusion.real import _build
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import weight_digest
from diffusion.uniform import sample_uniform
from tools.compare_duration import OUTPUT as SOURCE
from tools.cross_routing import design
from tools.train_duration import ALL, END, NEW, ROOT, folder


SOURCE_SHA = "d0d785352a77423be4e897bad1ebecf8efde9dae1094fc4895d060104b729877"
FRESH = (701, 702, 703, 704, 705)
DRAWS = (*DECODE_SEEDS, *FRESH)
LOGS = ROOT.parent / "binding-decoding-v1"
SPLITS = ("common", "held")


def archive():
    raw = (SOURCE/"report.json").read_bytes().replace(b"\r\n", b"\n")
    trials = (SOURCE/"trials.jsonl").read_bytes()
    report = json.loads(raw)
    expected = dict(design(), steps=END, method="ce_route", fresh_pairs=list(map(list, NEW)))
    if (sha256(raw).hexdigest() != SOURCE_SHA or sha256(trials).hexdigest() != report["trials_sha256"]
            or any(report[k] != v for k, v in expected.items())):
        raise ValueError("Expected original ADR-0027 report, data and trials")
    runs, records = {}, {}
    for cell, run, row in zip(ALL, report["runs"], map(json.loads, trials.splitlines()), strict=True):
        if any((obj["seed"], obj["noise_seed"]) != cell for obj in (run, row)):
            raise ValueError("Wrong model in archive")
        runs[cell] = run
        for r in row["records"]:
            key = (*cell, r["split"], r["decode_seed"])
            if key in records or r["seed"] != cell[0]:
                raise ValueError("Invalid archived draw")
            records[key] = r
    if set(records) != {(*c, s, d) for c in ALL for s in SPLITS for d in DECODE_SEEDS}:
        raise ValueError("Missing draws")
    return runs, records


def check_terminal(clean, actual, z, n, size):
    """Check the whole categorical distribution, including forbidden IDs."""
    expected = clean.clone()
    index = z.unsqueeze(-1)
    added = clean.gather(-1, index) * (size*(n-1))
    expected.scatter_add_(-1, index, added)
    # FP32 softmax can have mass 1.00012 for the actual 32k support.
    # Use the measured sum in the analytic identity, as the kernel renormalizes.
    expected.div_(clean.sum(-1, keepdim=True)+added)
    if not torch.allclose(expected, actual, atol=2e-7, rtol=1e-5):
        raise ValueError("Wrong terminal probabilities")


@torch.inference_mode()
def trace(model, prefix, valid, target, draw):
    """Use the original triplet sizes and RNG resets. Targets are observer-only."""
    slots = len(FAMILIES)
    if (model.training or len(prefix) == 0 or len(prefix) % slots or prefix.shape != valid.shape
            or target.shape != (len(prefix), 2)):
        raise ValueError("Expected frozen model, aligned triples and two answer tokens")
    allowed = model.allowed_tokens
    size = int(allowed.sum())
    result = {"noise": None}
    for n in (1, 8):
        steps = [dict(clean=[], mode=[], sample=[], raw_p=[], post_p=[]) for _ in range(n)]
        for start in range(0, len(prefix), slots):
            part = slice(start, start+slots)
            index = target[part].unsqueeze(-1)

            def record(k, z, logits, probs, chosen):
                if k == n:
                    if result["noise"] is None:
                        result["noise"] = z.tolist()
                    if z.tolist() != result["noise"]:
                        raise ValueError("Unmatched initial draws")
                clean = logits.float().masked_fill(~allowed, -torch.inf).softmax(-1)
                point = steps[n-k]
                point["clean"].extend(logits.masked_fill(~allowed, -torch.inf).argmax(-1).tolist())
                point["mode"].extend(probs.argmax(-1).tolist())
                point["sample"].extend(chosen.tolist())
                raw_p = clean.gather(-1, index).squeeze(-1)/clean.sum(-1)
                point["raw_p"].extend(raw_p.tolist())
                point["post_p"].extend(probs.gather(-1, index).squeeze(-1).tolist())
                if k == 1:
                    check_terminal(clean, probs, z, n, size)

            sample_uniform(_Window(model), prefix[part], valid[part], capacity=2, steps=n,
                           generator=torch.Generator().manual_seed(draw), observe=record)
        result[str(n)] = steps
    one, first = result["1"][0], result["8"][0]
    if (one["clean"] != one["mode"] or one["clean"] != first["clean"]
            or one["raw_p"] != first["raw_p"]):
        raise ValueError("Different initial estimates")
    return result


def check_pair(visible, hidden, pairs, old):
    if visible["noise"] != hidden["noise"]:
        raise ValueError("Hidden draw differs")
    for point in hidden["1"]+hidden["8"]:
        if any(point[k][i] != point[k][j] for i, j in pairs for k in ("clean", "mode", "sample")):
            raise ValueError("Prediction depends on a hidden question")
    if old is not None:
        for prefix, record in (("", visible), ("hidden_", hidden)):
            # ADR-0027 kept only the first visible letter but both hidden tokens.
            first = record["8"][0]["clean"]
            if not prefix:
                first = [x[0] for x in first]
            if (record["noise"] != old["noise"] or first != old[prefix+"first"]
                    or record["8"][-1]["sample"] != old[prefix+"sample"]):
                raise ValueError("Native decoding differs from ADR-0027")


def part_path(root, cell):
    return root / ("%d-%d.jsonl.gz" % cell)


def generate(cell, root, logs):
    torch.set_num_threads(1)
    runs, refs = archive()
    run = runs[cell]
    tok = noomo_tokenizer()
    model = _build("uniform_diffusion", tok, support(tok), cell[0]).eval().requires_grad_(False)
    path = folder(root, cell) / run["checkpoint"]
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    digest = run["final"]["weights_sha256"]
    if weight_digest(model) != digest:
        raise ValueError("Wrong frozen weights")
    evaluation = comparison_data(tok)[1]
    with part_path(logs, cell).open("xb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=4) as out:
            for split in SPLITS:
                rows, group = evaluation[split]
                pairs = contrasts(rows)["key"]
                batch = group.batch
                prefix, target = batch.tokens[:, :-2], batch.tokens[:, -2:]
                valid = batch.valid[:, :-2]
                blocked = valid.clone()
                blocked[:, QUESTION] = False
                for draw in DRAWS:
                    vis = trace(model, prefix, valid, target, draw)
                    hid = trace(model, prefix, blocked, target, draw)
                    old = refs[(*cell, split, draw)] if draw in DECODE_SEEDS else None
                    check_pair(vis, hid, pairs, old)
                    row = dict(seed=cell[0], noise_seed=cell[1], split=split, decode_seed=draw,
                               weights_sha256=digest, visible=vis, hidden=hid)
                    out.write((json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n").encode())
                    if draw in (DECODE_SEEDS[-1], FRESH[-1]):
                        print(cell, split, draw, "verified", flush=True)
    if weight_digest(model) != digest:
        raise ValueError("Evaluation modified weights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--logs", type=Path, default=LOGS)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    runs, _ = archive()
    if not all((folder(args.root, cell)/run["checkpoint"]).is_file() for cell, run in runs.items()):
        parser.error("Expected all twelve ADR-0027 checkpoints")
    args.logs.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(generate, ALL, [args.root]*len(ALL), [args.logs]*len(ALL)))


if __name__ == "__main__":
    main()
