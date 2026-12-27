"""Train paired D2F adapters on archived S06 teachers, CPU only. ADR-0035."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from diffusion.binding_control import comparison_data, manifest
from diffusion.binding_forcing import LR, MODES, Student, update
from diffusion.sft import noomo_tokenizer
from diffusion.training import weight_digest
from tools.train_families import END, FAMILIES, ROOT, filename, restore
from tools.verify_exact import BASE, SOURCE_SHA


CACHE = ROOT.parent / "binding-forcing-v1"
CELLS = FAMILIES["masked"]


def archive():
    raw = (BASE/"report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Changed Masked report")
    report = json.loads(raw)
    if report["data_sha256"] != manifest():
        raise ValueError("Changed clean examples")
    rows = {(r["seed"], r["noise_seed"]):r for r in report["runs"] if r["family"]=="masked"}
    if tuple(rows) != CELLS:
        raise ValueError("Unexpected Masked cells")
    return rows


def load_teacher(root, cell):
    teacher, meta = restore("masked", cell, filename(root, "masked", cell))
    if meta["weights_sha256"] != archive()[cell]["weights_sha256"]:
        raise ValueError("Unexpected teacher")
    return teacher


def fit(teacher, blocks, cell, mode, *, steps=END):
    if cell not in CELLS or mode not in MODES or not 1 <= steps <= END or len(blocks) != 6:
        raise ValueError("Unregistered experiment")
    seed, noise = cell
    initial = weight_digest(teacher)
    student = Student(teacher, 400_000+seed).train()
    start = weight_digest(student)
    opt = torch.optim.AdamW(student.tunable(), lr=LR, weight_decay=0.)
    generator = torch.Generator().manual_seed(500_000+noise)
    masks = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(600_000+noise)
        for i in range(steps):
            batch = blocks[i % 6].batch
            loss, _, hidden = update(student, teacher, batch, opt, mode, generator)
            masks.append(hidden)
            if (i+1) % 249 == 0:
                print(cell, mode, i+1, flush=True)
        dropout = sha256(bytes(torch.get_rng_state().tolist())).hexdigest()
    if initial != weight_digest(teacher) or any(
            opt.state[p]["step"].item() != steps or not torch.isfinite(p).all()
            for p in student.tunable()):
        raise ValueError("Teacher changed or updates incomplete")
    h = torch.cat(masks)
    info = dict(seed=seed, noise_seed=noise, mode=mode, teacher=initial,
                start=start, end=weight_digest(student), steps=steps, lr=LR,
                masks=torch.bincount(2*h[:, 0].long()+h[:, 1], minlength=4).tolist(),
                letter_masks=sha256(bytes(h[:, 0].tolist())).hexdigest(), dropout_rng=dropout,
                draw_rng=sha256(bytes(generator.get_state().tolist())).hexdigest())
    tensors = {n:p.detach().clone() for n,p in student.named_parameters() if p.requires_grad}
    return dict(info=info, adapters=tensors)


def recover(teacher, cell, mode, state, *, steps=END):
    m = state["info"]
    if (m["seed"], m["noise_seed"], m["mode"], m["steps"], m["teacher"], m["lr"]) != (
            *cell, mode, steps, weight_digest(teacher), LR):
        raise ValueError("Wrong adapter controls")
    student = Student(teacher, 400_000+cell[0])
    expected = {n for n,p in student.named_parameters() if p.requires_grad}
    if expected != set(state["adapters"]) or weight_digest(student) != m["start"]:
        raise ValueError("Incorrect adapter keys or initial state")
    student.load_state_dict(state["adapters"], strict=False)
    if weight_digest(student) != m["end"]:
        raise ValueError("Changed adapted model")
    return student.eval().requires_grad_(False)


def path(cache, cell, mode):
    return cache / f"{cell[0]}-{cell[1]}-{mode}.pt"


@contextmanager
def publish(dest):
    """Only expose a complete file to other workers. Never replace an existing run."""
    temp = NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False)
    try:
        with temp as stream:
            yield stream
        os.link(temp.name, dest)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def worker(job):
    torch.set_num_threads(1)
    root, cache, cell, mode = job
    teacher = load_teacher(root, cell)
    dest = path(cache, cell, mode)
    if dest.exists():
        state = torch.load(dest, map_location="cpu", weights_only=True)
        recover(teacher, cell, mode, state)
        return
    blocks = comparison_data(noomo_tokenizer())[0]["varied"]
    state = fit(teacher, blocks, cell, mode)
    recover(teacher, cell, mode, state)
    with publish(dest) as f:
        torch.save(state, f)
    print("verified", dest.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1,7), default=1)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(worker, [(args.root,args.cache,c,m) for c in CELLS for m in MODES]))
