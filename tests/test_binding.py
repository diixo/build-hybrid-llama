"""Independent checks of the clean split and the single-factor contrasts."""
from collections import Counter

import pytest

from diffusion.sft import EOS, noomo_tokenizer


def test_binding_splits_isolate_roles_and_balance_keys():
    from diffusion.binding import load_data

    tok = noomo_tokenizer()
    data = load_data(tok)
    assert list(data) == ["train", "combinations", "roles", "novel"]
    seen = set()
    train = data["train"][1].batch
    clean = set(train.tokens.flatten().tolist())
    labels = set(train.tokens[:, -2].tolist())
    assert len(labels) == 6 and set(Counter(train.tokens[:, -2].tolist()).values()) == {6}
    for name, (rows, group) in data.items():
        batch = group.batch
        assert len(rows) == (36 if name == "train" else 120)
        assert group.capacity == 2
        assert batch.eligible[:, -2:].all() and not batch.eligible[:, :-2].any()
        assert batch.tokens[:, -1].eq(tok.token_to_id(EOS)).all()
        assert [r.family for r in rows] == ["AB", "CD", "EF"] * (len(rows) // 3)
        for n, row in enumerate(rows):
            facts = dict(zip(row.order, row.values, strict=True))
            assert len(set(row.values)) == len(row.order)
            assert set(row.values).isdisjoint(row.family)
            assert row.query in facts and set(row.order) <= set(row.family)
            value = facts[row.query]
            if name == "train":
                assert value in {"AB": "GH", "CD": "IJ", "EF": "KL"}[row.family]
            text = " ".join(f"{k} = {v}." for k, v in facts.items())
            prompt = EOS + "<|memory|> " + text + "<|user|> Код " + row.query + "?<|assistant|>"
            prefix = batch.tokens[n, :-2][batch.valid[n, :-2]].tolist()
            assert tuple(prefix) not in seen
            seen.add(tuple(prefix))
            assert prefix == tok.encode(prompt, add_special_tokens=False).ids
            answer = int(batch.tokens[n, -2])
            assert [answer] == tok.encode(" " + value, add_special_tokens=False).ids
            assert prefix.count(answer) == 1
            if name == "combinations":
                assert answer in labels
            elif name == "roles":
                assert answer in clean - labels
            elif name == "novel":
                assert answer not in clean
        dual = [r for r in rows if len(r.order) == 2]
        assert len(dual) == (24 if name == "train" else 96)
        assert Counter(r.order.index(r.query) for r in dual) == {0: len(dual)//2, 1: len(dual)//2}
        for fam in ("AB", "CD", "EF"):
            members = [r for r in rows if r.family == fam]
            values = set("".join(r.values for r in members))
            known = {"AB": "GH", "CD": "IJ", "EF": "KL"}[fam]
            assert values == {"train": set(known), "roles": set("ABCDEF") - set(fam),
                              "novel": set("MNOP"), "combinations": set("GHIJKL") - set(known)}[name]
            for k in fam:
                assert {r.values for r in members if r.order == k} == values
    assert len(seen) == 396


def test_each_intervention_changes_just_the_intended_field():
    from diffusion.binding import contrasts, load_data

    for name, (rows, group) in load_data(noomo_tokenizer()).items():
        edges = contrasts(rows)
        sizes = dict(copy=6, key=12, order=12) if name == "train" else dict(
            copy=12, key=48, order=48, target=48, distractor=48)
        assert {k: len(v) for k, v in edges.items()} == sizes
        for kind, pairs in edges.items():
            used = set()
            for i, j in pairs:
                a, b = rows[i], rows[j]
                assert i < j and i % 3 == j % 3
                assert not used.intersection([i, j])
                used.update([i, j])
                assert a.family == b.family and a.block == b.block
                x = dict(zip(a.order, a.values))
                y = dict(zip(b.order, b.values))
                assert x.keys() == y.keys()
                assert (a.query != b.query) == (kind == "key")
                assert (a.order != b.order) == (kind == "order")
                assert (x[a.query] != y[b.query]) == (kind in ("copy", "target", "key"))
                if kind == "distractor":
                    assert x != y
                diff = group.batch.tokens[i, :-2] != group.batch.tokens[j, :-2]
                assert int(diff.sum()) == (4 if kind == "order" else 1)


def test_frozen_inputs_reject_a_changed_answer_or_row_order(tmp_path):
    from diffusion.binding import INPUTS, load_data

    rows = INPUTS.read_bytes().splitlines(keepends=True)
    dst = tmp_path / "binding.jsonl"
    for changed in (rows[::-1], [rows[0].replace(b'"answer":"G"', b'"answer":"H"'), *rows[1:]]):
        assert changed != rows
        dst.write_bytes(b"".join(changed))
        with pytest.raises(ValueError, match="frozen"):
            load_data(noomo_tokenizer(), dst)
