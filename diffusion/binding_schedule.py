"""CPU binding controls with replayable inputs and optional crossed seeds (ADR-0023)."""
import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path

import torch

from . import binding_routing
from .binding import ANSWERS, FAMILIES, Case, _cases, contrasts, encode_rows
from .binding_experiment import decode, save, score
from .diagnose import DECODE_SEEDS, SEEDS
from .memory_order import MICROBATCH_SIZE
from .real import _build
from .sft import Group, TOKENIZER, chat_batch, noomo_tokenizer, support
from .training import _setup, backward_window, weight_digest
from .uniform import corrupt_uniform


CHECKPOINTS = Path(__file__).resolve().parents[1] / "train_products/binding-schedule"
STEPS = 498


def design():
    def block(values):
        columns = [_cases("train", family, pair) for family, pair in zip(FAMILIES, values, strict=True)]
        return [r for triple in zip(*columns, strict=True) for r in triple]

    varied = [block(v[i:] + v[:i]) for v in (ANSWERS, ("HI", "JK", "LG")) for i in range(3)]
    used = {tuple(sorted(r.values)) for rows in varied for r in rows if len(r.order) == 2}
    held = [Case(f, -1, f[i], v, f[i]) for v in "GHIJKL" for i in range(2) for f in FAMILIES]
    for i, pair in enumerate(combinations("GHIJKL", 2)):
        if pair not in used:
            held.extend(r._replace(block=i) for r in block(["".join(pair)] * 3) if len(r.order) == 2)
    return [varied[0]] * 6, varied, held


def group(rows, key, tokenizer):
    batch = chat_batch([r.chat() for r in rows], tokenizer, capacity=2)
    return Group(tuple(f"{key}-{i}" for i in range(len(rows))), batch, 2)


def datasets(tokenizer):
    fixed, varied, held = design()
    cycle = [group(rows, f"block-{i}", tokenizer) for i, rows in enumerate(varied)]
    return ({"fixed": [cycle[0]] * len(fixed), "varied": cycle},
            {"common": (fixed[0], cycle[0]), "held": (held, group(held, "held", tokenizer))})


def _validate_varied(tokenizer, blocks):
    for i, (rows, block) in enumerate(zip(design()[1], blocks, strict=True)):
        expected = group(rows, f"block-{i}", tokenizer)
        if (block.ids != expected.ids or block.capacity != 2 or
                any(not torch.equal(a, b) for a, b in zip(block.batch, expected.batch, strict=True))):
            raise ValueError("Auxiliary supervision requires the exact varied schedule")


def choice_ids(tokenizer, blocks):
    """Use clean partner targets before splitting a block into microbatches."""
    _validate_varied(tokenizer, blocks)
    result = []
    for rows, block in zip(design()[1], blocks, strict=True):
        letters = block.batch.tokens[:, -2]
        other = torch.full_like(letters, -1)
        for a, b in contrasts(rows)["key"]:
            if other[a] != -1 or other[b] != -1 or letters[a] == letters[b]:
                raise ValueError("Expected disjoint question pairs with distinct answers")
            other[a], other[b] = letters[b], letters[a]
        if (other >= 0).tolist() != [len(row.order) == 2 for row in rows]:
            raise ValueError("Only two-fact questions require an alternative")
        result.append(other)
    return result


def _train(path, model, blocks, allowed, seed, steps, loss, setup, alternatives, observer=None, midpoint=None):
    initial = weight_digest(model)
    rng = torch.Generator().manual_seed(seed)
    if "muon" in setup:
        from .binding_muon import Hybrid
        optimizer = Hybrid(model)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=setup.get("learning_rate", .001), weight_decay=0.)
    # GPT-R predicts at the previous position. Its last input is the clean letter.
    ar = loss == "gptr"
    source = blocks[0].batch.tokens
    shape = source[:, :-1].shape if ar else source.shape
    inputs = torch.empty((steps, *shape), dtype=torch.long)
    model.train()
    if observer is not None:
        observer(0, model, None)
    for step in range(steps):
        group = blocks[step % len(blocks)]
        seen = 0

        def capture(module, args):
            nonlocal seen
            tokens, valid = args
            part = slice(seen, seen + len(tokens))
            expected = group.batch.valid[part]
            if not torch.equal(valid, expected[:, :-1] if ar else expected):
                raise ValueError("Unexpected training mask")
            inputs[step, part].copy_(tokens)
            seen += len(tokens)

        optimizer.zero_grad(set_to_none=True)
        with model.register_forward_pre_hook(capture):
            options = {} if ar else {"uniform_loss": loss}
            if "route" in setup:
                options["route"] = True
            if alternatives is not None:
                options["choice_ids"] = alternatives[step % len(blocks)]
            backward_window(model, [group], allowed, rng, MICROBATCH_SIZE, **options)
        if seen != len(group.ids):
            raise ValueError("Incomplete training step")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        if observer is not None:
            observer(step + 1, model, norm)
        if midpoint is not None and step + 1 == STEPS:
            # Copy the prefix so serialization cannot include uninitialized future storage.
            # state_dict() alone shares storage with later updates.
            midpoint(dict(setup=dict(setup, steps=STEPS), initial=initial,
                          model=deepcopy(model.state_dict()), rng=rng.get_state(),
                          weights=weight_digest(model), train_inputs=inputs[:STEPS].clone(),
                          optimizer=deepcopy(optimizer.state_dict())))
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(setup=setup, initial=initial, model=model.state_dict(), rng=rng.get_state(),
                 weights=weight_digest(model), train_inputs=inputs)
    if midpoint is not None:
        state["optimizer"] = optimizer.state_dict()
    with path.open("xb") as stream:
        torch.save(state, stream)


def fit(tokenizer, blocks, arm, *, seed, loss, steps=STEPS, directory=CHECKPOINTS, train_missing=False,
        choice_weight=0, route_weight=0, noise_seed=None, learning_rate=.001, observer=None, muon=False,
        midpoint=None):
    if midpoint is not None and (steps != 2*STEPS or not callable(midpoint) or not train_missing
                                 or not route_weight or muon or learning_rate != .001 or noise_seed is None):
        raise ValueError("Duration control requires fresh supervised AdamW with explicit seeds")
    if muon and (not route_weight or learning_rate != .001):
        raise ValueError("Muon requires supervised routing and the fixed base learning rate")
    if learning_rate != .001 and (learning_rate != .0003 or not route_weight):
        raise ValueError("The smaller AdamW step is only for supervised routing")
    # The original runs used the initialization seed for both independent generators.
    if noise_seed is not None and (arm != "varied" or loss != "ce" or choice_weight
                                   or type(noise_seed) is not int or not 0 <= noise_seed < 2**63):
        raise ValueError("Explicit noise seed requires nonnegative integers and varied CE")
    corruption = seed if noise_seed is None else noise_seed
    if route_weight not in (0, 1) or (route_weight and (choice_weight or arm != "varied" or loss != "ce")):
        raise ValueError("Routing weight must be zero or one, enabled only for plain varied CE")
    if choice_weight not in (0, 1) or (choice_weight and (arm != "varied" or loss != "ce")):
        raise ValueError("Choice weight must be zero or one, enabled only for varied CE")
    budget = 2*STEPS if midpoint is not None else STEPS
    if arm not in ("fixed", "varied", "matched") or len(blocks) != 6 or not 1 <= steps <= budget:
        raise ValueError("Invalid schedule")
    allowed = support(tokenizer)
    ar = loss == "gptr"
    model = _build("gptr" if ar else "uniform_diffusion", tokenizer, allowed, seed)
    options = {} if ar else {"uniform_loss": loss}
    setup = _setup(model, blocks, allowed, seed, MICROBATCH_SIZE, **options)
    setup.update(arm=arm, steps=steps)
    alternatives = choice_ids(tokenizer, blocks) if choice_weight else None
    if alternatives is not None:
        setup["choice"] = dict(version=1, weight=choice_weight, ids=[a.tolist() for a in alternatives])
    suffix = "-choice" if choice_weight else ""
    if route_weight or noise_seed is not None:
        _validate_varied(tokenizer, blocks)
    if route_weight:
        setup["route"] = dict(version=1, weight=route_weight, head=binding_routing.HEAD,
                              block=binding_routing.BLOCK, keys=binding_routing.KEYS,
                              values=binding_routing.VALUES, query=binding_routing.QUESTION,
                              answer=binding_routing.ANSWER)
        suffix = "-route"
    stem = f"{arm}-{loss}{suffix}-{seed}"
    if corruption != seed:
        setup["noise_seed"] = corruption
        stem += f"-noise-{corruption}"
    if learning_rate != .001:
        setup["learning_rate"] = learning_rate
        stem += "-lr3e-4"
    if muon:
        setup["muon"] = dict(version=1, split_qkv=True, ns_steps=5, momentum=.95, scale=.2)
        stem += "-muon-v1"
    if midpoint is not None:
        stem += f"-{steps}"
    path = Path(directory) / (stem + ".pt")
    initial = weight_digest(model)
    if (observer is not None or midpoint is not None) and (not train_missing or path.exists() or not route_weight):
        raise ValueError("Observation requires fresh supervised training")
    if train_missing and not path.exists():
        _train(path, model, blocks, allowed, corruption, steps, loss, setup, alternatives, observer, midpoint)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if setup != state["setup"] or state["initial"] != initial:
        raise ValueError("Checkpoint schedule or initialization differs")
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    if state["weights"] != weight_digest(model):
        raise ValueError("Checkpoint weights differ")
    inputs = state["train_inputs"]
    source = blocks[0].batch.tokens
    shape = source[:, :-1].shape if ar else source.shape
    if inputs.shape != (steps, *shape) or inputs.dtype != torch.long:
        raise ValueError("Invalid shape of training inputs")
    rng = torch.Generator().manual_seed(corruption)
    for i, actual in enumerate(inputs):
        batch = blocks[i % len(blocks)].batch
        expected = batch.tokens[:, :-1] if ar else corrupt_uniform(*batch, allowed, generator=rng).tokens
        if not torch.equal(actual, expected):
            raise ValueError("Unexpected training inputs")
    if not torch.equal(state["rng"], rng.get_state()):
        raise ValueError("Training RNG mismatch")
    stream = BytesIO()
    torch.save(inputs, stream)
    return model, dict(checkpoint=path.name, initial_sha256=state["initial"], weights_sha256=state["weights"],
                       schedule_sha256=setup["data"], inputs_sha256=sha256(stream.getbuffer()).hexdigest(),
                       rng_sha256=sha256(bytes(state["rng"].tolist())).hexdigest())


def manifest():
    fixed, varied, held = design()
    return {name: sha256(encode_rows({str(i): rows for i, rows in enumerate(blocks)})).hexdigest()
            for name, blocks in (("fixed", fixed), ("varied", varied), ("held", [held]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-seed", type=int, choices=SEEDS, help="Train missing runs for one seed, then verify")
    parser.add_argument("--output", type=Path, help="Evaluate all saved models into a new directory")
    args = parser.parse_args()
    if args.fit_seed is not None and args.output:
        parser.error("Finish training before evaluation")
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("Expected new directory with existing parent")
    torch.set_num_threads(1)
    print(manifest())
    if not args.output and args.fit_seed is None:
        return
    tok = noomo_tokenizer()
    train, evaluation = datasets(tok)
    runs, trials = [], []
    noise = {}
    for seed in SEEDS if args.fit_seed is None else [args.fit_seed]:
        shared = {}
        for loss in ("gidd", "ce"):
            for arm, blocks in train.items():
                model, info = fit(tok, blocks, arm, seed=seed, loss=loss, train_missing=args.fit_seed is not None)
                for key in ("initial_sha256", "rng_sha256", "inputs_sha256"):
                    scope = (key, arm if key == "inputs_sha256" else None)
                    if shared.setdefault(scope, info[key]) != info[key]:
                        raise ValueError("Unmatched training conditions")
                print(seed, loss, arm, info["weights_sha256"], flush=True)
                if not args.output:
                    continue
                summary = {}
                for name, (rows, group) in evaluation.items():
                    batch = group.batch
                    totals = {}
                    for draw in DECODE_SEEDS:
                        trial = decode(model, batch.tokens[:, :-2], batch.valid[:, :-2], seed=draw)
                        if noise.setdefault(draw, trial["noise"]) != trial["noise"]:
                            raise ValueError("Matched draws required")
                        trials.append(dict(arm=arm, seed=seed, loss=loss, split=name, decode_seed=draw, **trial))
                        counts = score(rows, batch.tokens[:, -2:].tolist(), trial["first"], trial["sample"])
                        for key, value in counts.items():
                            if key.startswith(("single_", "double_", "key_", "order_")):
                                totals[key] = totals.get(key, 0) + value
                    summary[name] = totals
                if weight_digest(model) != info["weights_sha256"]:
                    raise ValueError("Evaluation changed weights")
                runs.append(dict(seed=seed, arm=arm, loss=loss, **info, summary=summary))
    if args.output:
        save(args.output, dict(experiment="E0 binding-schedule", data_sha256=manifest(), steps=STEPS,
                               tokenizer_sha256=sha256(TOKENIZER.read_bytes()).hexdigest(),
                               decode_seeds=list(DECODE_SEEDS), runs=runs), trials)


if __name__ == "__main__":
    main()
