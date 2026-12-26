"""One-fact copy and two-fact selection controls for S06, separate from E2."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from typing import NamedTuple

from .sft import Group, TOKENIZER, chat_batch, noomo_tokenizer


INPUTS = Path(__file__).resolve().parents[1] / "docs/experiments/binding-v1.jsonl"
FAMILIES = ("AB", "CD", "EF")
ANSWERS = ("GH", "IJ", "KL")
SPLITS = ("train", "combinations", "roles", "novel")


class Case(NamedTuple):
    family: str
    block: int
    order: str
    values: str
    query: str

    def chat(self):
        facts = dict(zip(self.order, self.values, strict=True))
        return {"memory": " ".join(f"{k} = {v}." for k, v in facts.items()),
                "user": f"Код {self.query}?", "answer": facts[self.query]}


def _cases(split, family, learned):
    a, b = family
    if split == "train":
        # Both assignments, presentation orders and questions on the same two values.
        blocks = [(learned, learned)]
    else:
        candidates = {"combinations": [v for v in ANSWERS if v != learned],
                      "roles": [k for k in FAMILIES if k != family],
                      "novel": ["MN", "OP"]}[split]
        blocks = [candidates, candidates[::-1]]
    for block, (left, right) in enumerate(blocks):
        for key, choices in ((a, left), (b, right)):
            for value in choices:
                yield Case(family, block, key, value, key)
        for x, y in product(left, right):
            if x == y:
                continue
            for order, values in ((family, x + y), (family[::-1], y + x)):
                for query in family:
                    yield Case(family, block, order, values, query)


def build_rows():
    splits = {}
    for split in SPLITS:
        columns = [_cases(split, k, v) for k, v in zip(FAMILIES, ANSWERS, strict=True)]
        # Every consecutive triple has one slot per family, always in the same order.
        splits[split] = [case for triple in zip(*columns, strict=True) for case in triple]
    return splits


def encode_rows(splits):
    lines = (dict(split=split, **row._asdict(), **row.chat())
             for split, rows in splits.items() for row in rows)
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for r in lines).encode("utf-8")


def load_data(tokenizer, path=INPUTS):
    splits = build_rows()
    if encode_rows(splits) != path.read_bytes():
        raise ValueError("Cases differ from frozen binding inputs")
    data = {}
    for name, rows in splits.items():
        batch = chat_batch([r.chat() for r in rows], tokenizer, capacity=2)
        ids = tuple(f"{name}-{i}" for i in range(len(rows)))
        data[name] = rows, Group(ids, batch, 2)
    return data


def contrasts(rows):
    """Undirected, within-block pairs. Never compare different noise slots."""
    edges = defaultdict(list)
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if (a.family, a.block) != (b.family, b.block):
            continue
        if a.order != b.order:
            if (len(a.order) == 2 and a.order == b.order[::-1]
                    and a.values == b.values[::-1] and a.query == b.query):
                edges["order"].append((i, j))
        elif a.query != b.query:
            if a.values == b.values:
                edges["key"].append((i, j))
        elif len(a.order) == 1:
            edges["copy"].append((i, j))
        else:
            changed = [k for k, x, y in zip(a.order, a.values, b.values, strict=True) if x != y]
            if len(changed) == 1:
                kind = "target" if changed[0] == a.query else "distractor"
                edges[kind].append((i, j))
    return dict(edges)


if __name__ == "__main__":
    data = load_data(noomo_tokenizer())
    print("inputs", sha256(INPUTS.read_bytes()).hexdigest())
    print("tokenizer", sha256(TOKENIZER.read_bytes()).hexdigest())
    for name, (rows, _) in data.items():
        print(name, len(rows), {k: len(v) for k, v in contrasts(rows).items()})
