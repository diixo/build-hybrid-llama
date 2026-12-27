"""Paired check of a clean-posterior mixture on the ADR-0015 weights (ADR-0021)."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch

from diffusion.binding import contrasts
from diffusion.binding_control import comparison_data
from diffusion.binding_experiment import decode, save
from diffusion.binding_readout import grade
from diffusion.binding_schedule import fit
from diffusion.diagnose import DECODE_SEEDS, REFERENCE_STEPS, SEEDS
from diffusion.sft import noomo_tokenizer
from diffusion.training import weight_digest
from tools import audit_onset as archive
from tools.audit_ce_bridge import loo_logits
from tools.audit_observation import DIRECTORY, METHODS, replay, SLOTS


class Mixture:
    """Adapt CE logits only. Reuse the same sampler and RNG reset for every triple."""

    def __init__(self, model):
        self.model = model
        self.config = model.config
        self.allowed_tokens = model.allowed_tokens
        self.calls = 0
        self.path = [[] for _ in range(REFERENCE_STEPS)]

    def __call__(self, tokens, attention_mask, logits_to_keep):
        step = self.calls % REFERENCE_STEPS
        observed = tokens[:, -2:]
        self.path[step].extend(observed.tolist())
        self.calls += 1
        z = self.model(tokens, attention_mask=attention_mask, logits_to_keep=logits_to_keep).logits
        t = (REFERENCE_STEPS-step)/REFERENCE_STEPS
        return SimpleNamespace(logits=loo_logits(z, observed, self.allowed_tokens, t))


@torch.no_grad()
def paired(model, prefix, valid, path, old):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected frozen weights")
    if replay(model, prefix, valid, old) != path:
        raise ValueError("Control trajectory differs from ADR-0016")
    proxy = Mixture(model)
    alt = decode(proxy, prefix, valid, seed=old["decode_seed"])
    if (proxy.calls*SLOTS != len(prefix)*REFERENCE_STEPS or proxy.path[:2] != path[:2]
            or alt["noise"] != old["noise"] or [w[0] for w in alt["first"]] != old["first"]):
        raise ValueError("Unmatched starting windows, rankings or first draws")
    return proxy.path+[alt["sample"]]


def changes(pairs, expected, raw, adjusted):
    if not len(expected) == len(raw) == len(adjusted):
        raise ValueError("Incomplete paired predictions")
    counts = dict(both=0, gained=0, lost=0, neither=0)
    for i, j in pairs:
        a, b = (s[i] == expected[i] and s[j] == expected[j] for s in (raw, adjusted))
        name = ("both" if b else "lost") if a else ("gained" if b else "neither")
        counts[name] += 1
    return counts


def compare(seed):
    torch.set_num_threads(1)
    models, trials = archive.reference()
    lookup = {archive.key(t): (t["path"], old) for t, old in trials}
    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    runs, output = [], []
    for weight, method in enumerate(METHODS):
        model, info = fit(tok, train["varied"], "varied", seed=seed, loss="ce",
                          directory=DIRECTORY, choice_weight=weight, train_missing=False)
        ref = models[method, seed]
        if ref["choice_weight"] != weight or any(ref[k] != v for k, v in info.items()):
            raise ValueError("Different frozen model")
        summary = {}
        for name, (rows, group) in evaluation.items():
            tokens, mask = group.batch.tokens, group.batch.valid
            expected = tokens[:, -2:].tolist()
            pairs = contrasts(rows)["key"]
            raw, mixture, delta = Counter(), Counter(), Counter()
            for draw in DECODE_SEEDS:
                path, old = lookup[method, seed, name, draw]
                alt = paired(model, tokens[:, :-2], mask[:, :-2], path, old)
                raw.update(grade(rows, expected, old["first"], path[-1]))
                mixture.update(grade(rows, expected, old["first"], alt[-1]))
                delta.update(changes(pairs, expected, path[-1], alt[-1]))
                output.append(dict(method=method, seed=seed, split=name, decode_seed=draw, path=alt))
            if (dict(raw) != ref["summary"][name]["counts"] or sum(delta.values()) != raw["two_n"]
                    or raw["two"] != delta["both"]+delta["lost"]
                    or mixture["two"] != delta["both"]+delta["gained"]):
                raise ValueError("Inconsistent control scores or paired results")
            summary[name] = dict(raw=raw, mixture=mixture, pairs=delta)
            print(seed, method, name, raw["two"], mixture["two"], mixture["four"], flush=True)
        if weight_digest(model) != info["weights_sha256"]:
            raise ValueError("Weights changed during comparison")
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
        for models, rows in pool.map(compare, SEEDS):
            runs.extend(models)
            records.extend(rows)
    report = dict(experiment="S06 clean posterior mixture", source_sha256=archive.SOURCE_SHA256,
                  steps=REFERENCE_STEPS, runs=runs)
    save(args.output, report, records)


if __name__ == "__main__":
    main()
