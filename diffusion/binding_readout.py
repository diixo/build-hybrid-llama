"""Compare the first predicted letter and exact multi-question outcomes (ADR-0014)."""
from collections import defaultdict
from contextlib import ExitStack
import math

import torch

from modeling_gptr import GPTRForCausalLM
from .binding import FAMILIES, contrasts


COMPONENTS = ("attention1", "mlp1", "attention2", "mlp2")


def geometry(h, u, direction, parts, gamma, eps):
    """For two prompts, recover D from branch outputs with the final RMS scale."""
    delta = u[0] - u[1]
    d = direction.dot(delta).item()/2
    length = delta.norm().item()
    width = direction.norm().item()
    cosine = 2*d/(length*width) if length*width else None
    a = (h.square().mean(-1) + eps).rsqrt()
    v = gamma * direction/2
    terms = dict(zip(COMPONENTS, (a.mean() * (parts @ v)).tolist(), strict=True))
    terms["norm"] = ((a[0]-a[1]) * v.dot(h.mean(0))).item()
    reconstructed = math.fsum(terms.values())
    if not math.isclose(reconstructed, d, abs_tol=2e-5, rel_tol=1e-5):
        raise ArithmeticError("RMS decomposition differs from the output projection")
    return dict(D=d, length=length, width=width, cosine=cosine,
                residual_error=abs(reconstructed-d), **terms)


@torch.no_grad()
def inspect_call(model, prefix, valid, rows, noise):
    """Retain one position per network, with identical family slots for the two queries."""
    ar = isinstance(model, GPTRForCausalLM)
    if ar != (noise is None) or model.training:
        raise ValueError("Use a frozen model and supply noise only for Uniform")
    slots = len(FAMILIES)
    if prefix.shape != valid.shape or len(rows) != len(prefix) or len(rows) % slots:
        raise ValueError("Incomplete prompts")
    pairs = contrasts(rows)["key"]
    key = prefix.size(1)-3  # question key, '?', assistant tag
    tokens = prefix
    if not ar:
        window = torch.tensor(noise, dtype=torch.long)
        if window.shape != (slots, 2):
            raise ValueError("Expected one two-token window per family")
        answer = window.repeat(len(rows)//slots, 1)
        tokens = torch.cat([prefix, answer], 1)
        valid = torch.cat([valid, torch.ones_like(answer, dtype=torch.bool)], 1)
    for i, j in pairs:
        if ((tokens[i] != tokens[j]).nonzero().flatten().tolist() != [key]
                or not torch.equal(valid[i], valid[j]) or not valid[i, key]):
            raise ValueError("Expected a change only at the question key")
    keep = 1 if ar else 2
    states = defaultdict(list)

    def capture(name):
        def record(module, args, out):
            if name == "normalized":
                states["raw"].append(args[0][:, -keep].clone())
            states[name].append(out[:, -keep].clone())
        return record

    def forward(mask):
        return torch.cat([
            model(tokens[i:i+slots], attention_mask=mask[i:i+slots], logits_to_keep=keep).logits[:, 0]
            for i in range(0, len(prefix), slots)
        ])

    with ExitStack() as stack:
        for layer, block in enumerate(model.transformer.h, 1):
            for kind, module in (("attention", block.attn), ("mlp", block.mlp)):
                stack.enter_context(module.register_forward_hook(capture(f"{kind}{layer}")))
        stack.enter_context(model.transformer.ln_f.register_forward_hook(capture("normalized")))
        logits = forward(valid)
    hidden = valid.clone()
    hidden[:, key] = False
    check = forward(hidden)
    if any(not torch.equal(check[i], check[j]) for i, j in pairs):
        raise ValueError("Different logits with the question key hidden")
    return logits, {k: torch.cat(v) for k, v in states.items()}


def interactions(rows, oriented):
    """Pair both assignments while keeping key order and the noise slot fixed."""
    by_order = defaultdict(dict)
    for (i, j), value in oriented.items():
        a, b = rows[i], rows[j]
        if a.order != b.order or a.values != b.values or a.query != a.family[0] or b.query != a.family[1]:
            raise ValueError("Unmatched pair of questions")
        x, y = a.chat()["answer"], b.chat()["answer"]
        values = by_order[a.order, tuple(sorted(a.values))]
        if (x < y) in values:
            raise ValueError("Duplicate binding")
        values[x < y] = value
    if len(oriented)*2 != sum(len(r.order) == 2 for r in rows) or any(len(v) != 2 for v in by_order.values()):
        raise ValueError("Both assignments required for every order")
    joint = []
    for v in by_order.values():
        plus, minus = v[True]["D"], v[False]["D"]
        # Use the original signs at ties, without reconstructing margins from J and Q.
        joint.append(dict(J=(plus+minus)/2, Q=(plus-minus)/2,
                          direction=plus > 0 and minus > 0,
                          strict=bool(v[True]["both"] and v[False]["both"])))
    return joint


def grade(rows, expected, first, sample):
    """One count per assignment and another for all eight questions about a value pair."""
    if not len(rows) == len(expected) == len(first) == len(sample):
        raise ValueError("Incomplete trial")
    letters = [a == b[0] for a, b in zip(first, expected)]
    exact = [a == b for a, b in zip(sample, expected)]
    single = {}
    four, eight = defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        if len(r.order) == 1:
            single[r.query, r.values] = exact[i]
        else:
            binding = tuple(sorted(zip(r.order, r.values)))
            four[binding].append(i)
            eight[r.family, tuple(sorted(r.values))].append(i)
    if any(len(g) != 4 for g in four.values()) or any(len(g) != 8 for g in eight.values()):
        raise ValueError("Expected two orders, two questions and both assignments")
    groups = {"two": contrasts(rows)["key"], "four": four.values(), "eight": eight.values()}
    totals = dict(single_n=len(single), single=sum(single.values()),
                  double_n=len(rows)-len(single), double=sum(exact)-sum(single.values()))
    for name, edges in groups.items():
        totals[name+"_n"] = len(edges)
        for prefix, checks in (("", exact), ("letter_", letters)):
            totals[prefix+name] = sum(all(checks[k] for k in group) for group in edges)
    eligible = [(i, j) for i, j in groups["two"]
                if all(single[k, v] for k, v in zip(rows[i].order, rows[i].values))]
    totals["eligible"] = len(eligible)
    totals["two_given_copy"] = sum(exact[i] and exact[j] for i, j in eligible)
    totals["same"] = sum(sample[i] == sample[j] for i, j in groups["two"])
    totals["presented"] = sum(sample[k] in (expected[i], expected[j])
                              for i, j in groups["two"] for k in (i, j))
    return totals
