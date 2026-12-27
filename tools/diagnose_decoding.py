"""First-call score derivatives and matched position contrasts, no updates (ADR-0029)."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import exp, sqrt
from pathlib import Path
from statistics import fmean

import torch
from torch.nn import functional as F

from diffusion.binding import FAMILIES, contrasts
from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import save
from diffusion.binding_routing import ANSWER, BLOCK, HEAD, KEYS, QUESTION, VALUES, labels, penalty
from diffusion.real import _build
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import weight_digest
from diffusion.uniform import _uniform_ids
from tools.compare_decoding import OUTPUT as DECODED, SETS
from tools.trace_decoding import ALL, DRAWS, ROOT, SOURCE, SOURCE_SHA, archive, folder


OUTPUT = SOURCE.parent / "binding-paths-v1"
FIELDS = {"keys": KEYS, "values": VALUES, "question": (QUESTION,), "window": (ANSWER, ANSWER+1)}
FIELDS["other"] = tuple(sorted(set(range(20)).difference(*FIELDS.values())))


def gradients(z, v, g, which):
    """Per-row derivatives on the letter query of a two-fact triple, including 1/(2B)."""
    if not ((which == 0) | (which == 1)).all():
        raise ValueError("Expected two facts in every row")
    a = z.softmax(-1)
    centered = v - (a[..., None]*v).sum(1, keepdim=True)
    token = a*(centered*g[:, None]).sum(-1)
    bound = g.norm(dim=-1)*(a*centered.square().sum(-1)).sum(-1).sqrt()
    if (token.abs().sum(-1) > bound+1e-12).any():
        raise ArithmeticError("Token gradient exceeds variance bound")
    direct = torch.zeros_like(token)
    prob = z[:, VALUES].softmax(-1)
    direct[:, VALUES] = (prob-F.one_hot(which, 2))/(2*len(z))

    # Recreate only the derivative with respect to scores, independently of SDPA.
    ref = z.detach().requires_grad_()
    read = (ref.softmax(-1)[..., None]*v).sum(1)
    # The analytic formula uses exact two-way CE. Production softplus has a
    # linear tail above 20, with derivative error bounded by exp(-20)/(2B).
    native, = torch.autograd.grad(penalty(ref[:, VALUES], which), ref)
    torch.testing.assert_close(direct, native, atol=exp(-20)/(2*len(z))+1e-14, rtol=0)
    cost = (read*g).sum()+F.cross_entropy(ref[:, VALUES], which, reduction="sum")/(2*len(z))
    actual, = torch.autograd.grad(cost, ref)
    torch.testing.assert_close(token+direct, actual, atol=1e-12, rtol=1e-10)
    return token, direct


def inspect_batch(model, tokens, target):
    """Detach only the intermediate packed tensor. No parameter needs or gets a gradient."""
    if (model.training or any(p.requires_grad for p in model.parameters())
            or tokens.shape != (len(FAMILIES), 20) or target.shape != (len(tokens), 2)):
        raise ValueError("Expected a frozen triple with two complete facts")
    valid = torch.ones_like(tokens, dtype=torch.bool)
    which = labels(tokens[:, :ANSWER], valid[:, :ANSWER])
    attn = model.transformer.h[BLOCK].attn
    capture = {}

    def intercept(module, args, out):
        capture["packed"] = out.detach().requires_grad_()
        return capture["packed"]

    def projected(module, args, out):
        capture["before"], capture["after"] = args[0], out.detach()[:, ANSWER].double()

    with attn.c_attn.register_forward_hook(intercept), attn.c_proj.register_forward_hook(projected):
        logits = model(tokens, valid, logits_to_keep=2).logits
    masked = logits.masked_fill(~model.allowed_tokens, -torch.inf)
    ce = F.cross_entropy(masked.transpose(1, 2), target)
    incoming, = torch.autograd.grad(ce, capture["before"])
    g = incoming[:, ANSWER].reshape(len(tokens), 2, 32)[:, HEAD].double()

    q, k, v = [x.reshape(len(tokens), 20, 2, 32).transpose(1, 2)
               for x in capture["packed"].detach().chunk(3, dim=-1)]
    q = attn.rope.apply_rotary(q, 20).double()
    k = attn.rope.apply_rotary(k, 20).double()
    z = (q[:, :, ANSWER:ANSWER+1] @ k.transpose(-1, -2)).squeeze(2)/sqrt(32)
    a, v = z.softmax(-1), v.double()
    first = masked.detach().argmax(-1).tolist()
    before = capture["before"].detach()[:, ANSWER].double()
    raw = (a[..., None]*v).sum(2).flatten(1)
    torch.testing.assert_close(raw, before, atol=2e-5, rtol=1e-5)
    # Remove the position-independent value bias before assigning terms to fields.
    offset = attn.c_attn.bias[128:].double()
    parts = (a[..., None]*(v-offset.reshape(2, 1, 32))).transpose(1, 2).flatten(2)
    projection = attn.c_proj.weight.double()
    terms = parts @ projection.T
    after = capture["after"]
    rebuilt = terms.sum(1) + projection @ offset + attn.c_proj.bias.double()
    torch.testing.assert_close(rebuilt, after, atol=2e-5, rtol=1e-5)
    token, direct = gradients(z[:, HEAD], v[:, HEAD], g, which)
    return dict(first=first, terms=terms, weights=a, output=after, token=token.norm(dim=1),
                direct=direct.norm(dim=1), combined=(token+direct).norm(dim=1))


def components(rows, terms, output):
    """RMS within-group contrast, summing positions as vectors before taking any norm."""
    groups = defaultdict(list)
    signs = []
    for i, row in enumerate(rows):
        groups[row.family, tuple(sorted(row.values))].append(i)
        correct = row.values[row.order.index(row.query)]
        signs.append(1 if correct == min(row.values) else -1)
    if not groups or any(len(g) != 8 or len({rows[i] for i in g}) != 8 for g in groups.values()):
        raise ValueError("Expected matched groups of eight")
    index = torch.tensor(list(groups.values()))
    sign = torch.tensor(signs)[index]
    contrast = (terms[index]*sign[..., None, None]).mean(1)
    native = (output[index]*sign[..., None]).mean(1)
    parts = {name: contrast[:, cols].sum(1) for name, cols in FIELDS.items()}
    if not torch.allclose(sum(parts.values()), native, atol=2e-5, rtol=1e-5):
        raise ArithmeticError("Position contrasts do not reconstruct the output")
    return {k: v.square().sum(1).mean().sqrt().item() for k, v in dict(parts, total=native).items()}


def probe(model, rows, batch, draw):
    slots = len(FAMILIES)
    noise = _uniform_ids((slots, 2), model.allowed_tokens, torch.Generator().manual_seed(draw))
    results = []
    for start in range(0, len(rows), slots):
        part = slice(start, start+slots)
        lengths = {len(r.order) for r in rows[part]}
        if lengths == {1}:
            continue
        if lengths != {2} or not batch.valid[part].all():
            raise ValueError("Unexpected triplet")
        prefix = batch.tokens[part, :-2]
        results.append(inspect_batch(model, torch.cat((prefix, noise), 1), batch.tokens[part, -2:]))

    def join(k):
        return torch.cat([r[k] for r in results])

    two = [r for r in rows if len(r.order) == 2]
    pairs = contrasts(two)["key"]
    weights = join("weights")
    target = torch.tensor([r.order.index(r.query) for r in two])
    routes = {}
    for name, (left, right) in (("keys", KEYS), ("values", VALUES)):
        good = (weights[:, :, left]-weights[:, :, right])*(1-2*target[:, None]) > 2e-5
        routes[name] = torch.stack([good[i] & good[j] for i, j in pairs]).sum(0).tolist()
    return dict(decode_seed=draw, noise=noise.tolist(), first=[p for r in results for p in r["first"]],
                routes=routes, gradients={k: join(k).mean().item() for k in ("token", "direct", "combined")},
                rms=components(two, join("terms"), join("output")))


def summary(rows):
    if [(r["seed"], r["noise_seed"], r["decode_seed"]) for r in rows] != [
            (*c, d) for c in ALL for d in DRAWS]:
        raise ValueError("Unexpected trial order")
    result = []
    for cell in ALL:
        run = dict(seed=cell[0], noise_seed=cell[1])
        for name, draws in SETS.items():
            part = [r for r in rows if (r["seed"], r["noise_seed"]) == cell and r["decode_seed"] in draws]
            values = {k: sqrt(fmean(r["rms"][k]**2 for r in part)) for k in (*FIELDS, "total")}
            grads = {k: fmean(r["gradients"][k] for r in part) for k in ("token", "direct", "combined")}
            routes = {k: [sum(r["routes"][k][h] for r in part) for h in range(2)] for k in ("keys", "values")}
            run[name] = dict(rms=values, gradients=grads, routes=routes)
        result.append(run)
    return dict(experiment="S06 signal paths at the first call", source_sha256=SOURCE_SHA, runs=result)


def measure(root, output):
    runs, refs = archive()
    tok = noomo_tokenizer()
    rows, group = comparison_data(tok)[1]["held"]
    double = [i for i, r in enumerate(rows) if len(r.order) == 2]
    trials = []
    for cell, run in runs.items():
        model = _build("uniform_diffusion", tok, support(tok), cell[0]).eval().requires_grad_(False)
        state = torch.load(folder(root, cell)/run["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        digest = run["final"]["weights_sha256"]
        if weight_digest(model) != digest:
            raise ValueError("Wrong weights")
        for draw in DRAWS:
            item = probe(model, rows, group.batch, draw)
            old = refs.get((*cell, "held", draw))
            if old and (item["noise"] != old["noise"]
                        or [x[0] for x in item["first"]] != [old["first"][i] for i in double]):
                raise ValueError("First prediction differs from ADR-0027")
            trials.append(dict(seed=cell[0], noise_seed=cell[1], weights_sha256=digest, **item))
        if weight_digest(model) != digest or any(p.grad is not None for p in model.parameters()):
            raise ValueError("Parameter or gradient changed")
        print(cell, "verified", flush=True)
    save(output, summary(trials), trials)


def verify(output, decoded):
    raw = (output/"trials.jsonl").read_bytes()
    trials = list(map(json.loads, raw.splitlines()))
    meta = json.loads((output/"report.json").read_bytes())
    if sha256(raw).hexdigest() != meta.pop("trials_sha256") or meta != summary(trials):
        raise ValueError("Different path data")
    stream = decoded/"trials.jsonl.gz"
    if sha256(stream.read_bytes()).hexdigest() != json.loads((decoded/"report.json").read_bytes())["trials_sha256"]:
        raise ValueError("Corrupt decoding paths")
    rows, _ = comparison_data(noomo_tokenizer())[1]["held"]
    two = [i for i, r in enumerate(rows) if len(r.order) == 2]
    with gzip.open(stream, "rb") as f:
        records = (r for r in map(json.loads, f) if r["split"] == "held")
        for a, b in zip(trials, records, strict=True):
            visible = b["visible"]
            if (any(a[k] != b[k] for k in ("seed", "noise_seed", "decode_seed", "weights_sha256"))
                    or a["noise"] != visible["noise"]
                    or a["first"] != [visible["1"][0]["clean"][i] for i in two]):
                raise ValueError("Not the same first call")
    print("Verified", len(trials), "draws and", len(trials)*len(two), "first windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--decoded", type=Path, default=DECODED)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.verify:
        verify(args.output, args.decoded)
    else:
        if args.output.exists() or not args.output.parent.is_dir():
            parser.error("Expected new output directory and existing parent")
        measure(args.root, args.output)


if __name__ == "__main__":
    main()
