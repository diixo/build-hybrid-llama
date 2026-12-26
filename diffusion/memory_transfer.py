"""Evaluate new fact values and rephrased questions on the frozen toy8 checkpoints."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from .data import AnswerBatch
from .diagnose import REFERENCE_STEPS, weight_digest
from .memory_noise import exchanged_groups, final_probe, memory_pairs
from .memory_order import CHECKPOINTS, _load_or_train, _rows, reference_trial
from .real import _build
from .sft import TOKENIZER, Group, chat_batch, noomo_tokenizer, support, toy_groups
from .tiny import TOY


SPEC = Path(__file__).resolve().parents[1] / "docs/experiments/toy8-transfer-v1.json"
KNOWN = SPEC.with_name("toy8-known-digits-v1.json")
KNOWN_HASH = "de152636d6208b73b8fcb1e988731eac46a3a6a0d4a8410df54acbeee85ce1d0"
SPEC_HASH = "deeb9274bfbefa9480389e033f85f0d0b6ac0f495b078dc2a4544873b47499a9"
BASELINE_HASH = "6d2ddc00db4690b5d29094d019845cc0055ba0af32538e9fd2a9d94e45197e47"


def _checked_json(path, digest):
    text = path.read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != digest:
        raise ValueError(f"Unexpected hash for {path.name}")
    return json.loads(text)


def protocol(path=SPEC, *, known_digits=False):
    spec = _checked_json(path, SPEC_HASH)
    baseline = _checked_json(SPEC.parent / spec["baseline"], BASELINE_HASH)
    if (spec["training_data_sha256"] != baseline["data_sha256"]
            or sha256(TOY.read_bytes()).hexdigest() != baseline["data_sha256"]
            or sha256(TOKENIZER.read_bytes()).hexdigest() != baseline["tokenizer_sha256"]
            or spec["decode_steps"] != REFERENCE_STEPS):
        raise ValueError("The training data, tokenizer or decoding budget changed")
    if known_digits:
        control = _checked_json(KNOWN, KNOWN_HASH)
        if control["base_sha256"] != SPEC_HASH:
            raise ValueError("Different base protocol for arithmetic control")
        spec["cases"] = [spec["cases"][0], control]
    return spec, baseline


def build_cases(tokenizer, spec):
    """Materialize only evaluation rows. Left-pad all variants to the same prefix width."""
    train = toy_groups(tokenizer)
    base = train[0]
    seen = {i for group in train for i in group.batch.tokens.flatten().tolist()}
    source = _rows()
    inputs = {}
    for case in spec["cases"]:
        rows = {key: source[key].copy() for key in base.ids}
        for left, right in memory_pairs(rows):
            name = rows[left]["group"]
            known = case["factor"] == "arithmetic_answers"
            if known and name != "m1":
                continue
            if known or case["factor"] == "values":
                if known and case[name] != [source[k]["answer"] for k in case["answer_sources"]]:
                    raise ValueError("Expected the original arithmetic answers")
                for key, value in zip((left, right), case[name], strict=True):
                    ids = tokenizer.encode(" " + value, add_special_tokens=False).ids
                    if len(ids) != 1 or (not known and ids[0] in seen):
                        raise ValueError("Expected one unseen answer token")
                    row = rows[key]
                    row["memory"] = row["memory"].replace(row["answer"], value)
                    row["answer"] = value
            elif case["factor"] == "question":
                rows[left]["user"] = rows[right]["user"] = case[name]
        inputs[case["id"]] = rows

    batch = chat_batch([r for rows in inputs.values() for r in rows.values()],
                       tokenizer, capacity=base.capacity)
    size = len(base.ids)
    cases = {}
    for i, (name, rows) in enumerate(inputs.items()):
        part = slice(i * size, (i + 1) * size)
        group = Group(base.ids, AnswerBatch(*(x[part] for x in batch)), base.capacity)
        for left, right in memory_pairs(rows):
            a, b = group.batch.tokens[[base.ids.index(left), base.ids.index(right)], :-base.capacity]
            if int(a.ne(b).sum()) != 1:
                raise ValueError("Expected exactly one token to change in the prefix")
        cases[name] = group, rows
    return cases


def _transitions(records):
    lost, gained = Counter(), Counter()
    for first, sample in records:
        lost.update(sorted(set(first) - set(sample)))
        gained.update(sorted(set(sample) - set(first)))
    return {"lost": dict(lost), "gained": dict(gained)}


def changes(trials):
    """Identify exact answers lost and gained in the original eight-task report."""
    return _transitions((t["first"]["correct_ids"], t["sample"]["correct_ids"]) for t in trials)


def summarize(trials):
    result = {"per_pair": 2 * len(trials)}
    for mode in ("initial_pairs", "final_pairs"):
        result[mode] = {k: sum(t[mode][k] for t in trials) for k in trials[0][mode]}
    for mode in ("first", "sample"):
        result[mode] = sum(len(t[mode]) for t in trials)
    result.update(_transitions((t["first"], t["sample"]) for t in trials))
    return result


def check_reference(run, digest, previous, current, final):
    if digest != run["weights_sha256"]:
        raise ValueError("Unexpected frozen weights")
    if previous["memory_probe"] != current["memory_probe"] or previous["final_probe"] != final:
        raise ValueError("Paired reference predictions changed")
    for mode in ("first", "sample"):
        for key in ("t1", "t2", "t3", "t4", "t5", "t6"):
            a, b = previous[mode], current[mode]
            if (a["text"][key] != b["text"][key]
                    or (key in a["correct_ids"]) != (key in b["correct_ids"])):
                raise ValueError("Mismatch with the original reference answers")


def check_drawers(previous, current, final):
    if (previous["memory_probe"]["m2"] != current["memory_probe"]["m2"]
            or previous["final_probe"]["m2"] != final["m2"]):
        raise ValueError("The fixed drawer control changed")


def _trial(model, tokenizer, group, rows, previous, windows, run, digest, name):
    seed = previous["decode_seed"]
    pairs = memory_pairs(rows)
    other = exchanged_groups([group], pairs)
    result, noise = reference_trial(model, tokenizer, [group], rows, decode_seed=seed)
    swapped, extra = reference_trial(model, tokenizer, other, rows, decode_seed=seed)
    if (not torch.equal(windows.setdefault(seed, noise[0]), noise[0])
            or not torch.equal(noise[0], extra[0])):
        raise RuntimeError("Initial noise changed across cases")
    initial = result["memory_probe"]
    final = final_probe(result["sample"], swapped["sample"], rows, pairs)
    if name == "original":
        check_reference(run, digest, previous, result, final)
    if name == "known_digits":
        check_drawers(previous, result, final)
        initial, final = {"m1": initial["m1"]}, {"m1": final["m1"]}
    out = {"decode_seed": seed}
    for mode in ("first", "sample"):
        for key in ("t5", "t6"):
            if any(r[mode]["text"][key] != previous[mode]["text"][key] for r in (result, swapped)):
                raise RuntimeError("An arithmetic control changed")
        out[mode] = [k for k in result[mode]["correct_ids"] if rows[k]["group"] in initial]
    for label, values in (("initial", initial), ("final", final)):
        out[label + "_pairs"] = {k: v["switches"] for k, v in values.items()}
        out[label + "_predictions"] = {k: v["predictions"] for k, v in values.items()}
    out["final_exact"] = {k: v["exact"] for k, v in final.items()}
    return out


def evaluate(checkpoint_dir=CHECKPOINTS, *, known_digits=False):
    spec, baseline = protocol(known_digits=known_digits)
    tokenizer = noomo_tokenizer()
    allowed = support(tokenizer)
    train = toy_groups(tokenizer)
    cases = build_cases(tokenizer, spec)
    runs, windows, summary = [], {}, {}
    for prior in baseline["runs"]:
        seed, loss = prior["seed"], prior["uniform_loss"]
        model = _build("uniform_diffusion", tokenizer, allowed, seed)
        path = Path(checkpoint_dir) / prior["checkpoint"]
        changed, rng = _load_or_train(path, model, train, allowed, seed, spec["steps"],
                                      train_missing=False, uniform_loss=loss)
        digest = weight_digest(model)
        if (digest != prior["weights_sha256"] or changed != prior["changed_tokens"]
                or rng != prior["rng_sha256"]):
            raise ValueError(f"Checkpoint differs from baseline: {path.name}")
        trials = {}
        for name, (group, rows) in cases.items():
            trials[name] = [_trial(model, tokenizer, group, rows, t, windows, prior, digest, name)
                            for t in prior["trials"]]
        if weight_digest(model) != digest:
            raise RuntimeError("Weights changed while evaluating transfer")
        runs.append({"seed": seed, "uniform_loss": loss, "weights_sha256": digest,
                     "summary": {name: summarize(ts) for name, ts in trials.items()},
                     "toy8_changes": changes(prior["trials"]), "trials": trials})

    for loss in ("gidd", "ce"):
        records = [r for r in runs if r["uniform_loss"] == loss]
        summary[loss] = {
            name: summarize([t for r in records for t in r["trials"][name]]) for name in cases
        }
        summary[loss]["toy8_changes"] = changes(
            t for r in baseline["runs"] if r["uniform_loss"] == loss for t in r["trials"]
        )
    report = {"experiment": "E0", "dataset": "toy8-transfer-v1", "spec_sha256": SPEC_HASH,
              "baseline_sha256": BASELINE_HASH, "steps": spec["steps"],
              "decode_steps": REFERENCE_STEPS, "summary": summary, "runs": runs}
    if known_digits:
        report.update(dataset="toy8-known-digits-v1", control_sha256=KNOWN_HASH)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINTS)
    parser.add_argument("--known-digits", action="store_true",
                        help="Separately test box codes seen only in arithmetic answers")
    parser.add_argument("--output", type=Path, help="Optional new file for the full report")
    args = parser.parse_args()
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("Use a new filename inside an existing directory")
    torch.set_num_threads(1)
    report = evaluate(args.checkpoint_dir, known_digits=args.known_digits)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
