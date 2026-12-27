"""Reconstruct attention by position without changing the model backend (ADR-0020)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import torch

from diffusion.binding_attention import decompose, MAP_FIELDS, summarize
from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import save
from diffusion.binding_factors import TERMS
from diffusion.binding_readout import COMPONENTS
from diffusion.binding_schedule import fit
from diffusion.binding_signal import contrasts, QB
from diffusion.diagnose import SEEDS
from diffusion.observation import windows
from diffusion.sft import noomo_tokenizer
from diffusion.training import weight_digest
from tools import audit_factors, audit_signal
from tools.audit_observation import DIRECTORY, METHODS, SLOTS


SOURCE = audit_signal.SOURCE.parent / "binding-signal-v1"
SOURCE_SHA256 = "5b389d80bf5bbc20894bf4e64d02dd701a823336d4b2f955cd8985616b376f34"
BRANCH = COMPONENTS.index("attention2")


def primary(row):
    return row["split"] == "held" and audit_signal.first(row)


def reference():
    raw = (SOURCE / "report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected signal report")
    report = json.loads(raw)
    raw = (SOURCE / "trials.jsonl").read_bytes()
    if sha256(raw).hexdigest() != report["trials_sha256"]:
        raise ValueError("Unexpected signal trials")
    models, rows, noise = audit_signal.reference()
    if report["source_sha256"] != audit_signal.SOURCE_SHA256 or report["pieces"][BRANCH] != "attention2":
        raise ValueError("Different source or component")
    joined = []
    for row, ref in zip(rows, map(json.loads, raw.splitlines()), strict=True):
        if (any(row[k] != ref[k] for k in ("method", "seed", "split", "key"))
                or (ref["part"] == "first") != audit_signal.first(row)
                or ("precision" in ref) != primary(row)):
            raise ValueError("Unmatched records")
        joined.append((row, ref))
    return models, joined, noise


def hidden(a, u, y):
    if a[:, :, 15].count_nonzero() or any(
            not torch.equal(v[:4], v[4:]) for v in (a, a[..., None]*u, y)):
        raise ValueError("Question leak in blocked attention")


def check(actual, expected, tol=2e-5, rel=1e-5):
    expected = torch.as_tensor(expected, dtype=torch.float64)
    if not torch.allclose(actual, expected, atol=tol, rtol=rel):
        raise ArithmeticError("Attention reconstruction differs from the observed branch")
    return (actual-expected).abs().max().item()


def recover(attn, qkv, mask, before, after):
    """Derive just query 18, preserving the original RoPE signs and QKV bias."""
    n, length, _ = qkv.shape
    heads = attn.n_head
    expected = torch.ones(16, 20, dtype=torch.bool)
    expected[8:, 15] = False
    if (n != 16 or length != 20 or heads != 2 or not attn.use_rope or not torch.equal(mask, expected)):
        raise ValueError("Unexpected block layout or attention mask")
    q, k, v = [t.reshape(n, length, heads, -1).transpose(1, 2) for t in qkv.chunk(3, -1)]
    q = attn.rope.apply_rotary(q, length).double()
    k = attn.rope.apply_rotary(k, length).double()
    scores = (q[:, :, 18:19] @ k.transpose(-1, -2)).squeeze(2)/sqrt(q.size(-1))
    a = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
    raw = (a[..., None]*v.double()).sum(2).flatten(1)
    # Each head owns a disjoint set of input columns of W_O.
    proj = attn.c_proj.weight.double().reshape(attn.n_embd, heads, -1)
    u = torch.einsum("shjd,ohd->shjo", v.double(), proj)
    offset = attn.c_attn.bias.chunk(3)[2].double().reshape(heads, -1)
    bias = torch.einsum("hd,ohd->ho", offset, proj)
    predicted = (a[..., None]*u).sum((1, 2))+attn.c_proj.bias.double()
    # The unprojected product and the actual SDPA branch must agree exactly.
    # Batched FP64 GEMM can round identical rows differently in its last tile.
    hidden(a[8:], v[8:].double(), after[8:])
    check(predicted[8:12], predicted[12:], 1e-12, 1e-12)
    errors = dict(input=check(raw, before), output=check(predicted, after))
    return a[:8], u[:8], bias, errors


@torch.no_grad()
def inspect(model, prefix, valid, row, ref=None):
    slot = row["rows"][0] % SLOTS
    attn = model.transformer.h[1].attn
    qkv, before, after, masks = [], [], [], []

    def packed(module, args, out):
        qkv.append(out[slot].clone())

    def projected(module, args, out):
        before.append(args[0][slot, 18].clone())
        after.append(out[slot, 18].clone())

    def layout(module, args, kwargs, out):
        if kwargs["causal"] or kwargs["segment_ids"] is not None:
            raise ValueError("Expected bidirectional unsegmented attention")
        masks.append(kwargs["attention_mask"][slot].clone())

    with ExitStack() as stack:
        stack.enter_context(attn.c_attn.register_forward_hook(packed))
        stack.enter_context(attn.c_proj.register_forward_hook(projected))
        stack.enter_context(attn.register_forward_hook(layout, with_kwargs=True))
        x, g, top = audit_signal.capture(model, prefix, valid, row)
    if ref is not None and (g != row["g"] or top != row["top"]):
        raise ValueError("Different prediction from ADR-0018")
    a, u, offset, errors = recover(attn, torch.stack(qkv), torch.stack(masks),
                                   torch.stack(before), torch.stack(after))
    low, high = row["key"][1:3]
    weight, norm = model.lm_head.weight, model.transformer.ln_f
    scale = (x["block2"].double().square().mean(1)+norm.eps).rsqrt()
    direction = scale.mean()*norm.weight.double()*(weight[low].double()-weight[high].double())
    r = decompose(a, u, offset, direction)
    rebuilt = contrasts((a[..., None]*u).sum((1, 2)))
    errors["contrast"] = check(rebuilt[1:], contrasts(x["attention2"])[1:])
    errors["total"] = check(rebuilt[QB].norm(), r["lengths"]["qb"][2], 1e-12, 1e-12)
    errors["signed"] = check(rebuilt[QB] @ direction, sum(r["heads"]), 1e-12, 1e-12)
    if ref is not None:
        errors["length"] = check(rebuilt[QB].norm(), ref["branches"][BRANCH])
        errors["projection"] = check(rebuilt[QB] @ direction, ref["pieces"][BRANCH])
    return dict(**r, errors=errors)


def replay(model, precise, prefix, valid, row, ref):
    r = inspect(model, prefix, valid, row, ref)
    if primary(row):
        r["double"] = inspect(precise, prefix, valid, row)
    return r


def audit_seed(seed):
    torch.set_num_threads(1)
    models, joined, noise = reference()
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    runs, output = [], []
    for weight, method in enumerate(METHODS):
        model, info = fit(tok, train["varied"], "varied", seed=seed, loss="ce",
                          directory=DIRECTORY, choice_weight=weight, train_missing=False)
        base = models[method, seed]
        if any(base[k] != v for k, v in info.items()):
            raise ValueError("Different frozen model")
        precise = deepcopy(model).double()
        summary = {}
        for name, (cases, group) in evaluation.items():
            prefix, valid = group.batch.tokens[:, :-2], group.batch.valid[:, :-2]
            pairs, _ = windows(tok, cases, prefix, noise)
            tables = audit_factors.design(cases, pairs)
            parts = {"first": [], "later": []}
            for row, ref in joined:
                if (row["seed"], row["method"], row["split"]) != (seed, method, name):
                    continue
                if tables[tuple(row["key"][:3])] != row["rows"]:
                    raise ValueError("Different prefix order")
                result = replay(model, precise, prefix, valid, row, ref)
                result.update(method=method, seed=seed, split=name, key=row["key"], part=ref["part"])
                parts[ref["part"]].append(result)
                output.append(result)
            summary[name] = {}
            for part, records in parts.items():
                if len(records) != base["summary"][name][part]["n"]:
                    raise ValueError("Different window counts")
                stats = summarize(records)
                if (name, part) == ("held", "first"):
                    stats["double"] = summarize([r["double"] for r in records])
                summary[name][part] = stats
                # Retain the 2 x 20 maps in the grouped report only.
                for r in records:
                    del r["map"]
                    if "double" in r:
                        del r["double"]["map"]
            print(seed, method, name, *(len(v) for v in parts.values()), flush=True)
        if weight_digest(model) != info["weights_sha256"]:
            raise ValueError("Weights changed during audit")
        runs.append(dict(method=method, seed=seed, **info, summary=summary))
    return runs, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new directory within an existing parent")
    runs, records = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for models, rows in pool.map(audit_seed, SEEDS):
            runs.extend(models)
            records.extend(rows)
    report = dict(experiment="S06 second attention branch", source_sha256=SOURCE_SHA256,
                  terms=TERMS, lengths=["d", "e", "f", "d_no_bias"], map_fields=MAP_FIELDS,
                  route_fields=["mass", "margin", "strict_pairs", "pairs"], runs=runs)
    save(args.output, report, records)


if __name__ == "__main__":
    main()
