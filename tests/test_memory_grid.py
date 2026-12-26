"""Check the grouped, single-factor memory development set independently of its hashes."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json

import pytest

from diffusion.memory_grid import MANIFEST, build_rows, load_grid, prepare
from diffusion.memory_noise import memory_pairs
from diffusion.sft import EOS, noomo_tokenizer
from diffusion.tiny import TOY


@pytest.fixture(scope="module")
def tokenizer():
    return noomo_tokenizer()


def test_grid_reserves_groups_and_changes_one_factor(tokenizer):
    def words(text):
        return sorted(tokenizer.encode(" " + text, add_special_tokens=False).ids)

    splits, report = load_grid(tokenizer)
    assert list(splits) == ["train", "combinations", "values", "questions"]
    assert report == json.loads(MANIFEST.read_text(encoding="utf-8"))
    seen = {}
    toy = {(r["memory"], r["user"]) for r in map(json.loads, TOY.read_text(encoding="utf-8").splitlines())}
    for name, (group, rows) in splits.items():
        assert group.ids == tuple(rows)
        assert len(rows) == (24 if name == "train" else 12)
        pairs = memory_pairs(rows)
        assert len(pairs) * 2 == len(rows)
        seen[name] = {r["group"] for r in rows.values()}
        batch = group.batch
        assert group.capacity == 2
        assert batch.eligible[:, -2:].all() and not batch.eligible[:, :-2].any()
        assert batch.tokens[:, -1].eq(tokenizer.token_to_id(EOS)).all()
        for a, b in pairs:
            left, right = [batch.tokens[group.ids.index(k)] for k in (a, b)]
            different = left[:-2].ne(right[:-2])
            assert different.sum().item() == 1
            for key, line in ((a, left), (b, right)):
                r = rows[key]
                assert (r["memory"], r["user"]) not in toy
                assert line[:-2][different].item() == line[-2].item()
                assert tokenizer.decode([int(line[-2])]) == " " + r["answer"]
        for family in ("box", "drawer"):
            part = [r for r in rows.values() if r["family"] == family]
            assert len(part) == len(rows) // 2
            train = [r for r in splits["train"][1].values() if r["family"] == family]
            questions = Counter(r["user"] for r in train)
            values = Counter(r["answer"] for r in train)
            assert sorted(questions.values()) == [4] * 3
            assert sorted(values.values()) == [2] * 6
            for r in part:
                assert (r["user"] in questions) == (name != "questions")
                assert (r["answer"] in values) == (name != "values")
                if name != "train":
                    assert all((r["user"], r["answer"]) != (t["user"], t["answer"]) for t in train)
                if name == "questions":
                    assert any(words(r["user"]) == words(q) for q in questions)
    for a, b in combinations(seen.values(), 2):
        assert a.isdisjoint(b)
    clean = set(splits["train"][0].batch.tokens.flatten().tolist())
    assert clean.isdisjoint(splits["values"][0].batch.tokens[:, -2].tolist())


def test_grid_requires_a_memory_task_for_every_pair(tokenizer):
    rows = build_rows()
    for row in rows["train"][:2]:
        row["task"] = "qa"
    with pytest.raises(ValueError, match="memory task"):
        prepare(tokenizer, rows)


def test_rejects_split_pair_and_renamed_duplicate(tokenizer):
    rows = build_rows()
    broken = deepcopy(rows)
    broken["combinations"].append(broken["train"].pop())
    with pytest.raises(ValueError, match="two examples"):
        prepare(tokenizer, broken)
    repeated = deepcopy(rows["train"][:2])
    for original, replacement in zip(rows["combinations"][:2], repeated, strict=True):
        replacement.update(id=original["id"], group=original["group"])
    rows["combinations"][:2] = repeated
    with pytest.raises(ValueError, match="Duplicate prompt"):
        prepare(tokenizer, rows)


def test_rejects_mismatched_fact_and_new_token_in_training_prompt(tokenizer):
    rows = build_rows()
    broken = deepcopy(rows)
    broken["values"][0]["answer"] = "4"
    with pytest.raises(ValueError, match="fact"):
        prepare(tokenizer, broken)
    fresh = rows["values"][0]["answer"]
    for row in rows["train"]:
        row["user"] += " " + fresh
    with pytest.raises(ValueError, match="training"):
        prepare(tokenizer, rows)


def test_rejects_reordered_rows_and_altered_manifest(tokenizer, tmp_path):
    _, baseline = load_grid(tokenizer)
    rows = build_rows()
    rows["train"].reverse()
    _, other = prepare(tokenizer, rows)
    assert other["splits"]["train"]["rows_sha256"] != baseline["splits"]["train"]["rows_sha256"]
    path = tmp_path / "different.json"
    path.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        load_grid(tokenizer, path)
