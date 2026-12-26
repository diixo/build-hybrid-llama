"""Deterministic grouped memory dialogues for development only (E0, never E2)."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import sys
from pathlib import Path

from .memory_noise import memory_pairs
from .sft import Group, TOKENIZER, WINDOWS, chat_batch, noomo_tokenizer
from .tiny import TOY


MANIFEST = Path(__file__).resolve().parents[1] / "docs/experiments/memory-grid-v1.json"
SPLITS = ("train", "combinations", "values", "questions")


def build_rows():
    """Assign a whole contrast to a split before expanding its two facts."""
    families = {
        "box": (
            "Код коробки — {}.", " Ответь одной цифрой.",
            ("Какой код у коробки?", "Покажи код коробки.", "Напиши код коробки.",
             "Какой у коробки код?"),
            ("25", "38", "69", "01"),
        ),
        "drawer": (
            "Ключ в ящике {}.", " Ответь буквой.",
            ("В каком ящике ключ?", "Где находится ключ?", "Назови ящик с ключом.",
             "Где ключ находится?"),
            ("CE", "DG", "FH", "IJ"),
        ),
    }
    splits = {name: [] for name in SPLITS}
    for family, (fact, instruction, questions, pairs) in families.items():
        for q, question in enumerate(questions):
            for p, values in enumerate(pairs):
                if q == 3 and p == 3:
                    continue  # Never change both factors in a single probe.
                if q == 3:
                    split = "questions"
                elif p == 3:
                    split = "values"
                else:
                    split = "combinations" if q == p else "train"
                group = f"{family}-q{q}-p{p}"
                for side, value in enumerate(values):
                    splits[split].append({
                        "id": f"{group}-{side}", "group": group, "family": family,
                        "task": "memory", "memory": fact.format(value),
                        "user": question + instruction, "answer": value,
                    })
    return splits


def _lines(rows):
    for row in rows:
        yield json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def prepare(tokenizer, splits):
    """Check group isolation and factual contrasts on the actual SFT token stream."""
    if set(splits) != set(SPLITS):
        raise ValueError("Expected the training split and three probes")
    seen_ids, seen_groups, prompts = set(), set(), set()
    width = WINDOWS["memory"]
    data, stats = {}, {}
    for name in SPLITS:
        items = splits[name]
        rows = {r["id"]: r for r in items}
        if len(rows) != len(items) or not seen_ids.isdisjoint(rows):
            raise ValueError("Duplicate dialogue ID")
        seen_ids.update(rows)
        if any(r["task"] != "memory" for r in items):
            raise ValueError("Every grid row must be a memory task")
        pairs = memory_pairs(rows)
        groups = {r["group"] for r in items}
        if not groups.isdisjoint(seen_groups):
            raise ValueError("A contrast group occurs in multiple splits")
        seen_groups.update(groups)
        batch = chat_batch(items, tokenizer, capacity=width)
        data[name] = Group(tuple(rows), batch, width), rows
        prefixes = batch.tokens[:, :-width]
        tokens = batch.tokens[:, -width]
        positions = {key: i for i, key in enumerate(rows)}
        for left, right in pairs:
            i, j = positions[left], positions[right]
            diff = prefixes[i].ne(prefixes[j])
            if (int(diff.sum()) != 1 or prefixes[i][diff].item() != tokens[i].item()
                    or prefixes[j][diff].item() != tokens[j].item()):
                raise ValueError("Only the fact token may change and it must match the answer")
        for prefix, mask in zip(prefixes, batch.valid[:, :-width], strict=True):
            key = tuple(prefix[mask].tolist())
            if key in prompts:
                raise ValueError("Duplicate prompt across memory dialogues")
            prompts.add(key)

        counts = Counter(tokens.tolist())
        context = Counter(prefixes[batch.valid[:, :-width]].tolist())
        stats[name] = {
            "rows": len(items), "groups": len(groups),
            "rows_sha256": sha256("".join(_lines(items)).encode()).hexdigest(),
            "prefix_tokens": context.total(), "eos_targets": len(items),
            "values": {
                tokenizer.decode([token]).strip(): {
                    "token": token, "in_prefix": context[token], "as_answer": counts[token],
                } for token in sorted(counts)
            },
        }

    train = set(data["train"][0].batch.tokens.flatten().tolist())
    novel = data["values"][0].batch.tokens[:, -width].tolist()
    if not train.isdisjoint(novel):
        raise ValueError("New value ID present in clean training tokens")
    return data, {
        "dataset": "memory-grid-v1", "capacity": width,
        "tokenizer_sha256": sha256(TOKENIZER.read_bytes()).hexdigest(),
        "toy8_sha256": sha256(TOY.read_bytes()).hexdigest(), "splits": stats,
    }


def load_grid(tokenizer, manifest=MANIFEST):
    data, report = prepare(tokenizer, build_rows())
    if report != json.loads(manifest.read_text(encoding="utf-8")):
        raise ValueError("Memory grid differs from the frozen manifest")
    return data, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, help="Print one verified split as UTF-8 JSONL")
    args = parser.parse_args()
    data, report = load_grid(noomo_tokenizer())
    if args.split:
        for line in _lines(data[args.split][1].values()):
            sys.stdout.buffer.write(line.encode("utf-8"))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
