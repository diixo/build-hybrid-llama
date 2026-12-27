"""Record paired two-call predictions and reuse the eight-call Masked panel. ADR-0035."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from diffusion.binding import FAMILIES, contrasts
from diffusion.binding_control import comparison_data, manifest
from diffusion.binding_forcing import LR, MODES, Student
from diffusion.binding_readout import grade
from diffusion.binding_routing import QUESTION
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import weight_digest
from tools.compare_remask import assignments, changes
from tools.family_readout import DRAWS, generate_records, passed, score
from tools.train_forcing import (BASE, CACHE, CELLS, END, ROOT, SOURCE_SHA, archive,
                                 load_teacher, path, publish, recover)


OUTPUT = BASE.parent / "binding-forcing-v1"
ARMS = ("teacher", "frozen", *MODES)


class Readout(torch.nn.Module):
    """Expose the same two-position interface to both evaluation paths."""

    def __init__(self, student):
        super().__init__()
        self.student = student
        self.config = student.config

    @property
    def allowed_tokens(self):
        return self.student.allowed_tokens

    def forward(self, tokens, attention_mask, logits_to_keep):
        if logits_to_keep != 2:
            raise ValueError("Only the answer window is available")
        return SimpleNamespace(logits=self.student(tokens, attention_mask))


@torch.inference_mode()
def greedy(model, prefix, valid):
    n = len(FAMILIES)
    if (model.training or prefix.ndim != 2 or prefix.size(1) != 18 or not len(prefix)
            or len(prefix) % n or valid.shape != prefix.shape or valid.dtype != torch.bool):
        raise ValueError("Expected complete S06 prefix triplets")
    first, final = [], []
    for j in range(0, len(prefix), n):
        p, v = prefix[j:j+n], valid[j:j+n]
        window = p.new_full((n, 2), model.config.mask_token_id)
        attention = torch.cat((v, v.new_ones(window.shape)), 1)
        for pos in range(2):
            out = model(torch.cat((p, window), 1), attention_mask=attention, logits_to_keep=2)
            best = out.logits.masked_fill(~model.allowed_tokens, -torch.inf).argmax(-1)
            if pos == 0:
                first.extend(best.tolist())
            window[:, pos] = best[:, pos]
        final.extend(window.tolist())
    return first, final


@torch.inference_mode()
def alternate(model, prefix, valid, first):
    """Complete the teacher transitions needed to check closure under either re-mask."""
    n = len(FAMILIES)
    second_first, refill = [], []
    for j in range(0, len(prefix), n):
        p, v = prefix[j:j+n], valid[j:j+n]
        window = p.new_tensor(first[j:j+n])
        attention = torch.cat((v, v.new_ones(window.shape)), 1)
        for pos, dest in enumerate((second_first, refill)):
            window[:, pos] = model.config.mask_token_id
            out = model(torch.cat((p, window), 1), attention_mask=attention, logits_to_keep=2)
            best = out.logits.masked_fill(~model.allowed_tokens, -torch.inf).argmax(-1)
            window[:, pos] = best[:, pos]
            dest.extend(window.tolist())
    return dict(second_first=second_first, refill=refill)


def reachable(teacher, other, targets, blocks):
    """When the second ID is invariant an induction leaves only two reachable answers."""
    possible = []
    for a, final, b, refill, target in zip(teacher["first"], teacher["final"],
                                           other["second_first"], other["refill"], targets, strict=True):
        if a != final or b != refill or b[1] != a[1] or len(b) != 2:
            raise ValueError("Teacher closure under re-masking failed")
        possible.append(target in (a, b))
    return sum(all(possible[i] for i in group) for group in blocks)


def measure(model, batch):
    p, v = batch.tokens[:, :-2], batch.valid[:, :-2]
    hidden = v.clone()
    hidden[:, QUESTION] = False
    a, b = greedy(model, p, v)
    c, d = greedy(model, p, hidden)
    return dict(first=a, final=b, hidden_first=c, hidden_final=d)


def check_pair(cell, digest, pair, *, steps=END):
    if set(pair) != set(MODES):
        raise ValueError("Missing paired controls")
    shared = ("start", "letter_masks", "dropout_rng", "draw_rng")
    # Replay the entire schedule at once, independently of the training loop.
    rng = torch.Generator().manual_seed(500_000+cell[1])
    u, v, w, a, b = torch.rand(steps, 5, 36, generator=rng).unbind(1)
    first = .2 + .5*u
    letter = a < first
    letter_hash = sha256(bytes(letter.flatten().tolist())).hexdigest()
    draw_hash = sha256(bytes(rng.get_state().tolist())).hexdigest()
    for mode in MODES:
        m = pair[mode]
        if (m["seed"], m["noise_seed"], m["mode"], m["steps"], m["teacher"], m["lr"]) != (
                *cell, mode, steps, digest, LR):
            raise ValueError("Inconsistent experimental controls")
        if (len(m["masks"]) != 4 or any(type(n) != int or n < 0 for n in m["masks"])
                or sum(m["masks"]) != steps*36 or m["start"] == m["end"]
                or any(len(bytes.fromhex(m[k])) != 32 for k in (*shared, "end"))):
            raise ValueError("Invalid mask counts or weights")
        base = first if mode == "rising" else .2 + .5*w
        eos = b < (base + (.7-base)*v)
        counts = torch.bincount((2*letter.long()+eos).flatten(), minlength=4).tolist()
        if m["masks"] != counts or m["letter_masks"] != letter_hash or m["draw_rng"] != draw_hash:
            raise ValueError("Inconsistent noise schedule")
    a, b = (pair[m] for m in MODES)
    if (any(a[k] != b[k] for k in shared) or a["end"] == b["end"]
            or sum(a["masks"][2:]) != sum(b["masks"][2:])):
        raise ValueError("Unpaired training")


def result(cache, cell):
    return cache / f"{cell[0]}-{cell[1]}.json"


def worker(job):
    torch.set_num_threads(1)
    root, cache, cell = job
    teacher = load_teacher(root, cell)
    digest = weight_digest(teacher)
    states = {m:torch.load(path(cache, cell, m), map_location="cpu", weights_only=True) for m in MODES}
    pair = {m:s["info"] for m,s in states.items()}
    check_pair(cell, digest, pair)
    tok = noomo_tokenizer()
    rows, group = comparison_data(tok)[1]["held"]
    allowed = support(tok)
    frozen = Student(teacher, 400_000+cell[0]).eval()
    if weight_digest(frozen) != pair["rising"]["start"]:
        raise ValueError("Unexpected frozen control")
    calls = {"teacher":measure(teacher, group.batch),
             "frozen":measure(Readout(frozen).eval(), group.batch)}
    other = alternate(teacher, group.batch.tokens[:, :-2], group.batch.valid[:, :-2],
                      calls["teacher"]["first"])
    panel = {}
    for mode, state in states.items():
        model = Readout(recover(teacher, cell, mode, state)).eval()
        calls[mode] = measure(model, group.batch)
        panel[mode] = generate_records(model, "masked", group.batch, allowed)
        score("masked", panel[mode], rows, group, allowed)
        if weight_digest(model.student) != pair[mode]["end"]:
            raise ValueError("Evaluation changed adapter weights")
        print(cell, mode, "evaluated", flush=True)
    if weight_digest(teacher) != digest:
        raise ValueError("Evaluation changed teacher weights")
    trial = dict(info=pair, calls=calls, panel=panel, other=other)
    with publish(result(cache, cell)) as stream:
        stream.write(json.dumps(trial, separators=(",", ":"), allow_nan=False).encode())


def cached_trial(cache, cell, teacher, *, steps=END):
    """Match even previously evaluated cells to the local tensors before collecting."""
    trial = json.loads(result(cache, cell).read_bytes())
    for mode in MODES:
        state = torch.load(path(cache, cell, mode), map_location="cpu", weights_only=True)
        if trial["info"][mode] != state["info"]:
            raise ValueError("Stale evaluation cache")
        recover(teacher, cell, mode, state, steps=steps)
    return trial


def check_ids(seq, n, allowed):
    ids = torch.tensor(seq)
    if (ids.dtype != torch.long or ids.shape != (n, 2) or (ids < 0).any()
            or (ids >= len(allowed)).any() or not allowed[ids].all()):
        raise ValueError("Invalid token IDs")


def greedy_scores(record, rows, targets, allowed):
    if set(record) != {"first", "hidden_first", "final", "hidden_final"}:
        raise ValueError("Incomplete greedy records")
    pairs = contrasts(rows)["key"]
    out = {}
    for key in ("first", "final"):
        visible, hidden = record[key], record["hidden_"+key]
        for seq in (visible, hidden):
            check_ids(seq, len(rows), allowed)
        if any(hidden[i] != hidden[j] for i,j in pairs):
            raise ValueError("Hidden question affected the prediction")
        counts = grade(rows, targets, [p[0] for p in visible], visible)
        out[key] = {k:counts[k] for k in ("single", "double", "two", "four", "eight",
                                          "single_n", "double_n", "two_n", "four_n", "eight_n")}
    for k in ("", "hidden_"):
        if any(x[0] != y[0] for x,y in zip(record[k+"first"], record[k+"final"], strict=True)):
            raise ValueError("First answer changed during the second call")
    return out


def summary(trials):
    archived = archive()
    raw = (BASE/"trials.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != json.loads((BASE/"report.json").read_bytes())["trials_sha256"]:
        raise ValueError("Changed original output IDs")
    prior = {r["info"]["weights_sha256"]:r["trials"]["held"]
             for r in map(json.loads, raw.splitlines()) if r["info"]["family"] == "masked"}
    tok = noomo_tokenizer()
    rows, group = comparison_data(tok)[1]["held"]
    allowed = support(tok)
    targets = group.batch.tokens[:, -2:].tolist()
    blocks = assignments(rows)
    runs = []
    for cell, trial in zip(CELLS, trials, strict=True):
        baseline = archived[cell]
        digest = baseline["weights_sha256"]
        pair, calls, panel = trial["info"], trial["calls"], trial["panel"]
        check_pair(cell, digest, pair)
        if set(calls) != set(ARMS) or set(panel) != set(MODES):
            raise ValueError("Missing experimental arm")
        two = {k:greedy_scores(calls[k], rows, targets, allowed) for k in ARMS}
        for key in ("second_first", "refill"):
            check_ids(trial["other"][key], len(rows), allowed)
        ceiling = reachable(calls["teacher"], trial["other"], targets, blocks)
        records = dict(teacher=prior[digest], **panel)
        eight = {}
        for k, draws in records.items():
            scored = score("masked", draws, rows, group, allowed)
            if (scored["first"] != two[k]["first"]
                    or any(calls[k][f] != draws[0][f] for f in ("first", "hidden_first"))):
                raise ValueError("First call differs from eight-call decoder")
            if k == "teacher" and any(scored[f] != baseline["held"][f] for f in ("first", "final")):
                raise ValueError("Teacher score differs from original")
            eight[k] = scored["final"]
        delta = {k+"_vs_"+j:changes([calls[j]], [calls[k]], targets, blocks)
                 for k,j in (("frozen","teacher"), ("rising","teacher"), ("independent","teacher"),
                             ("rising","frozen"), ("independent","frozen"), ("rising","independent"))}
        runs.append(dict(seed=cell[0], noise_seed=cell[1], info=pair, teacher_ceiling=ceiling,
                         greedy=two, sampled=eight,
                         greedy_changes=delta, sampled_changes=changes(
                             records["independent"], records["rising"], targets, blocks)))

    def successes(subset):
        totals = {}
        for method, arms in (("greedy", ARMS), ("sampled", ("teacher", *MODES))):
            totals[method] = {}
            for k in arms:
                scores = [r[method][k] for r in subset]
                if method == "greedy":
                    scores = [s["final"] for s in scores]
                totals[method][k] = sum(passed(s["four"], s["four_n"]) for s in scores)
        return totals

    return dict(experiment="binding-forcing-v1", source_sha256=SOURCE_SHA, data_sha256=manifest(),
                draws=list(DRAWS), primary_passes=successes(runs[:9]), extra_passes=successes(runs[9:]),
                runs=runs)


def save(output, trials):
    report = summary(trials)
    raw = b"".join((json.dumps(t, separators=(",", ":"), allow_nan=False)+"\n").encode() for t in trials)
    journal = gzip.compress(raw, mtime=0)
    report["trials_sha256"] = sha256(journal).hexdigest()
    output.mkdir(parents=True)
    (output/"trials.jsonl.gz").write_bytes(journal)
    (output/"report.json").write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())


def verify(output):
    report = json.loads((output/"report.json").read_bytes())
    journal = (output/"trials.jsonl.gz").read_bytes()
    if report.pop("trials_sha256") != sha256(journal).hexdigest():
        raise ValueError("Changed forcing journal")
    trials = list(map(json.loads, gzip.decompress(journal).splitlines()))
    if report != summary(trials):
        raise ValueError("Changed forcing report")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--generate", action="store_true")
    action.add_argument("--collect", action="store_true")
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--available", action="store_true", help="Only generate completed pairs")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.generate:
        jobs = [(args.root, args.cache, c) for c in CELLS if not result(args.cache, c).exists()]
        if args.available:
            jobs = [job for job in jobs if all(path(args.cache, job[2], m).is_file() for m in MODES)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(worker, jobs))
    elif args.collect:
        save(args.output, [cached_trial(args.cache, c, load_teacher(args.root, c)) for c in CELLS])
    else:
        report = verify(args.output)
        print("Verified", len(report["runs"]), "paired runs", report["primary_passes"])


if __name__ == "__main__":
    main()
