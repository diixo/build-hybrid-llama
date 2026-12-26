"""Exploratory question-swap audit, replayed from the saved schedule trials on CPU."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import torch

from diffusion.binding import FAMILIES, INPUTS, contrasts
from diffusion.binding_schedule import datasets, fit, manifest
from diffusion.diagnose import DECODE_SEEDS, SEEDS
from diffusion.sft import TOKENIZER, noomo_tokenizer
from diffusion.training import weight_digest


RESULTS = INPUTS.parent / "binding-schedule-v1"


@torch.no_grad()
def probe(model, rows, batch, trial):
    first, second = model.transformer.h
    if model.training or not (first.attn.use_rope and second.attn.use_rope):
        raise ValueError("Expected a frozen evaluation with rotary embeddings")
    n = len(FAMILIES)
    window = torch.tensor(trial["noise"], dtype=torch.long)
    if window.shape != (n, 2) or len(rows) % n:
        raise ValueError("Expected one archived two-ID window per family")
    inputs = torch.cat([batch.tokens[:, :-2], window.repeat(len(rows)//n, 1)], 1)
    pairs = contrasts(rows)["key"]
    for i, j in pairs:
        # Format v1 ends with question key, question mark, assistant tag and two slots.
        if ((inputs[i] != inputs[j]).nonzero().flatten().tolist() != [inputs.size(1)-5]
                or not torch.equal(batch.valid[i], batch.valid[j])):
            raise ValueError("Only the question key may change")

    traces = defaultdict(list)

    def check_mask(module, args, kw):
        mask, _ = module._visibility(args[0], kw["attention_mask"], kw["segment_ids"], kw["causal"])
        if kw["causal"] or not (mask[:, :, -2, -5].all() and mask[:, :, -2, -1].all()
                               and mask[:, :, -5, -2:].all()):
            raise ValueError("Question and answer must be mutually visible")

    def record(module, args, out):
        if module is first:
            traces["input"].append(args[0][:, -2].clone())
        key = "block1" if module is first else "block2" if module is second else "normalized"
        traces[key].append(out[:, -2].clone())

    logits = []
    with ExitStack() as stack:
        for block in (first, second):
            stack.enter_context(block.attn.register_forward_pre_hook(check_mask, with_kwargs=True))
            stack.enter_context(block.register_forward_hook(record))
        stack.enter_context(model.transformer.ln_f.register_forward_hook(record))
        for i in range(0, len(rows), n):
            part = slice(i, i+n)
            logits.append(model(inputs[part], attention_mask=batch.valid[part], logits_to_keep=2).logits)
    scores = torch.cat(logits).masked_fill(~model.allowed_tokens, -torch.inf)
    if scores.argmax(-1).tolist() != trial["first"] or len(trial["sample"]) != len(rows):
        raise ValueError("First scores or samples do not match the archive")
    # Negative control: change visibility only. Preserve the two different key IDs.
    hidden = batch.valid.clone()
    hidden[:, -5] = False
    blocked = torch.cat([
        model(inputs[i:i+n], attention_mask=hidden[i:i+n], logits_to_keep=2).logits[:, 0, model.allowed_tokens]
        for i in range(0, len(rows), n)
    ])
    states = {k: torch.cat(v).double() for k, v in traces.items()}
    result = []
    for i, j in pairs:
        a, b = batch.tokens[[i, j], -2].tolist()
        # Independent check of the signed contrast using normalized residuals.
        head = model.lm_head.weight[[a, b]].double()
        z = scores[[i, j], 0][:, [a, b]].double()
        d = ((z[0, 0]-z[0, 1]) - (z[1, 0]-z[1, 1]))/2
        vector = states["normalized"][i] - states["normalized"][j]
        projected = (head[0]-head[1]).dot(vector)/2
        torch.testing.assert_close(projected, d, atol=2e-5, rtol=1e-5)
        gaps = {name: (s[i]-s[j]).square().mean().sqrt().item() for name, s in states.items()}
        x, y = batch.tokens[[i, j], -2:].tolist()
        u, v = trial["sample"][i], trial["sample"][j]
        blocked_max = (blocked[i] - blocked[j]).abs().max().item()
        if blocked_max != 0:
            raise ValueError("Different logits despite a hidden question key")
        result.append(dict(**gaps, blocked_max=blocked_max, D=d.item(), abs_D=abs(d.item()),
                           error=abs((projected-d).item()), different=int(u != v),
                           presented=int(u in (x, y))+int(v in (x, y)),
                           correct=int(u == x)+int(v == y), both=int(u == x and v == y)))
    return result


def summarize(records):
    layers = ["input", "block1", "block2", "normalized"]
    return dict(pairs=len(records), max_blocked=max(r["blocked_max"] for r in records),
                max_error=max(r["error"] for r in records),
                means={k: fmean(r[k] for r in records) for k in layers + ["D", "abs_D"]},
                nonzero={k: sum(r[k] > 0 for r in records) for k in layers},
                counts={k: sum(r[k] for r in records) for k in ("different", "presented", "correct", "both")})


def audit():
    report = json.loads((RESULTS/"report.json").read_bytes())
    raw = (RESULTS/"trials.jsonl").read_bytes()
    if (sha256(raw).hexdigest() != report["trials_sha256"] or report["data_sha256"] != manifest()
            or sha256(TOKENIZER.read_bytes()).hexdigest() != report["tokenizer_sha256"]):
        raise ValueError("Schedule data or trial hash mismatch")
    trials = {}
    for t in map(json.loads, raw.splitlines()):
        key = t["seed"], t["arm"], t["loss"], t["split"], t["decode_seed"]
        if key in trials:
            raise ValueError("Duplicate trial")
        trials[key] = t
    tokenizer = noomo_tokenizer()
    train, evaluation = datasets(tokenizer)
    runs, totals = [], defaultdict(list)
    for seed in SEEDS:
        for arm in train:
            for loss in ("gidd", "ce"):
                ref, = [r for r in report["runs"] if (r["seed"], r["arm"], r["loss"]) == (seed, arm, loss)]
                model, info = fit(tokenizer, train[arm], arm, seed=seed, loss=loss)
                if any(ref[k] != v for k, v in info.items()):
                    raise ValueError("Checkpoint differs from schedule archive")
                summaries = {}
                for name, (rows, group) in evaluation.items():
                    records = []
                    for draw in DECODE_SEEDS:
                        trial = trials.pop((seed, arm, loss, name, draw))
                        records.extend(probe(model, rows, group.batch, trial))
                    summaries[name] = summarize(records)
                    if summaries[name]["counts"]["both"] != ref["summary"][name]["key_final"]:
                        raise ValueError("Pair counts changed")
                    totals[loss, arm, name].extend(records)
                if weight_digest(model) != info["weights_sha256"]:
                    raise RuntimeError("Checkpoint changed during measurement")
                runs.append(dict(loss=loss, arm=arm, seed=seed, summary=summaries))
    if trials:
        raise ValueError("Unused archived trials")
    return dict(trials_sha256=report["trials_sha256"], runs=runs,
                summary={"/".join(k): summarize(r) for k, r in totals.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    payload = json.dumps(audit(), allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            print(payload, file=stream)
    else:
        print(payload)
