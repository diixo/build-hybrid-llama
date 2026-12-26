"""Post-hoc CE sampler sensitivity on the frozen toy8 models. Never trains."""
from collections import Counter
import json
from math import log1p

import torch

from diffusion.diagnose import REFERENCE_STEPS, weight_digest
from diffusion.memory_noise import exchanged_groups, memory_pairs
from diffusion.memory_order import CHECKPOINTS, _load_or_train
from diffusion.memory_transfer import SPEC, build_cases, protocol
from diffusion.real import _build
from diffusion.sft import grade, noomo_tokenizer, support, toy_groups
from diffusion.uniform import reverse_probs


def loo_logits(logits, observed, allowed, t):
    """Remove the observed symbol's likelihood from a putative denoising posterior."""
    shift = log1p(int(allowed.sum()) * (1 - t) / t)
    penalty = logits.new_full((*observed.shape, 1), -shift)
    return logits.scatter_add(-1, observed.unsqueeze(-1), penalty)


def paired(correct, swapped, pairs):
    """Original left and swapped right occupy the same sampling slot, and vice versa."""
    return sum((a in correct and b in swapped) + (b in correct and a in swapped)
               for a, b in pairs)


@torch.no_grad()
def _decode(model, group, rng, convert):
    # Reconstruct the eight draws independently of sample_uniform. No reference IDs.
    width = group.capacity
    prefix, valid = group.batch.tokens[:, :-width], group.batch.valid[:, :-width]
    allowed = model.allowed_tokens
    choices = allowed.nonzero().flatten()
    x = choices[torch.randint(len(choices), (len(prefix), width), generator=rng)]
    mask = torch.cat((valid, torch.ones_like(x, dtype=torch.bool)), 1)
    for k in range(REFERENCE_STEPS, 0, -1):
        t, s = k / REFERENCE_STEPS, (k - 1) / REFERENCE_STEPS
        logits = model(torch.cat((prefix, x), 1), mask, logits_to_keep=width).logits
        if convert:
            logits = loo_logits(logits, x, allowed, t)
        probs = reverse_probs(logits, x, allowed, t=t, s=s)
        x = torch.multinomial(probs.flatten(0, 1), 1, generator=rng).view_as(x)
    return x.tolist()


def _correct(tokenizer, model, groups, seed, convert):
    rng = torch.Generator().manual_seed(seed)
    correct = set()
    for group in groups:
        output = _decode(model, group, rng, convert)
        targets = group.batch.tokens[:, -group.capacity:].tolist()
        for key, actual, expected in zip(group.ids, output, targets, strict=True):
            if grade(tokenizer, actual, expected)["exact"]:
                correct.add(key)
    return correct


def evaluate():
    spec, baseline = protocol()
    tokenizer = noomo_tokenizer()
    allowed, train = support(tokenizer), toy_groups(tokenizer)
    cases = build_cases(tokenizer, spec)
    cases.update(build_cases(tokenizer, protocol(known_digits=True)[0]))
    records = {}
    for label in ("transfer", "known-digits"):
        path = SPEC.with_name(f"toy8-{label}-2026-12-26.json")
        for run in json.loads(path.read_text(encoding="utf-8"))["runs"]:
            if run["uniform_loss"] == "ce":
                for name, trials in run["trials"].items():
                    for trial in trials:
                        records[run["seed"], name, trial["decode_seed"]] = trial

    runs = []
    for prior in baseline["runs"]:
        if prior["uniform_loss"] != "ce":
            continue
        seed = prior["seed"]
        model = _build("uniform_diffusion", tokenizer, allowed, seed)
        _load_or_train(CHECKPOINTS / prior["checkpoint"], model, train, allowed,
                       seed, spec["steps"], False, uniform_loss="ce")
        if weight_digest(model) != prior["weights_sha256"]:
            raise ValueError("Unexpected CE weights")
        for convert in (False, True):
            scores = {}
            for name, (group, rows) in cases.items():
                compare = memory_pairs(rows)
                if name == "known_digits":
                    compare = [pair for pair in compare if rows[pair[0]]["group"] == "m1"]
                keys = {key for pair in compare for key in pair}
                swapped = exchanged_groups([group], compare)
                counts = Counter()
                for trial in prior["trials"]:
                    draw = trial["decode_seed"]
                    groups = train if name == "original" else [group]
                    all_correct = _correct(tokenizer, model, groups, draw, convert)
                    other = _correct(tokenizer, model, swapped, draw, convert)
                    exact = all_correct & keys
                    successes = paired(exact, other, compare)
                    if name == "original":
                        counts["toy8"] += len(all_correct)
                        counts["toy8_denominator"] += sum(len(g.ids) for g in train)
                        if not convert and all_correct != set(trial["sample"]["correct_ids"]):
                            raise ValueError("Original eight-task scores changed")
                    if not convert:
                        ref = records[seed, name, draw]
                        if exact != set(ref["sample"]) or successes != sum(ref["final_pairs"].values()):
                            raise ValueError(f"Original paired scores changed for {seed}/{name}/{draw}")
                    counts.update(denominator=len(keys), exact=len(exact), pairs=successes)
                scores[name] = dict(counts)
            if weight_digest(model) != prior["weights_sha256"]:
                raise RuntimeError("Evaluation changed the weights")
            runs.append({"seed": seed, "conversion": convert, "scores": scores})
    return runs


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), indent=2))
