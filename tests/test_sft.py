"""Real offline tokenizer and target boundaries for the eight E0 examples."""
import json

import pytest
import torch

from diffusion.tiny import TOY
from diffusion.uniform import corrupt_uniform


@pytest.fixture(scope="module")
def tokenizer():
    from diffusion.sft import noomo_tokenizer
    return noomo_tokenizer()


def rows():
    return [json.loads(line) for line in TOY.read_text(encoding="utf-8").splitlines()]


def test_noomo_all_eight_preserve_role_boundary_and_json(tokenizer):
    from diffusion.sft import toy_groups, autoregressive_targets

    vocab = tokenizer.get_vocab()
    assert len(vocab) == 32266 and "<|mask|>" not in vocab
    eos, pad = vocab["<|endoftext|>"], vocab["<|pad|>"]
    assert (eos, pad) == (32256, 32257)
    groups = toy_groups(tokenizer)
    assert [(g.capacity, len(g.ids)) for g in groups] == [(2, 6), (24, 2)]
    assert [i for g in groups for i in g.ids] == [r["id"] for r in rows()]
    by_id = {r["id"]: r for r in rows()}
    for ids, batch, width in groups:
        assert torch.equal(batch.valid, batch.tokens != pad)
        assert batch.eligible[:, -width:].all() and not batch.eligible[:, :-width].any()
        ar = autoregressive_targets(batch, eos)
        for i, key in enumerate(ids):
            row = by_id[key]
            context = batch.tokens[i][batch.valid[i] & ~batch.eligible[i]].tolist()
            memory = "<|memory|> " + row["memory"] if row["memory"] else ""
            expected = "<|endoftext|>" + memory + "<|user|> " + row["user"] + "<|assistant|>"
            assert tokenizer.decode(context, skip_special_tokens=False) == expected
            target = batch.tokens[i][ar[i]].tolist()
            assert target[-1] == eos and target.count(eos) == 1
            assert tokenizer.decode(target[:-1]) == " " + row["answer"]
            assert batch.tokens[i][batch.eligible[i] & ~ar[i]].eq(eos).all()
    assert tokenizer.get_vocab() == vocab


def test_full_noise_is_independent_of_answer_length_and_extra_fields(tokenizer):
    from diffusion.sft import chat_batch, support

    a = rows()[6]
    b = {**a, "answer": "5", "knowledge_out": "secret"}
    left = chat_batch([a], tokenizer, capacity=24)
    right = chat_batch([b], tokenizer, capacity=24)
    assert torch.equal(left.valid, right.valid) and torch.equal(left.eligible, right.eligible)
    allowed = support(tokenizer)
    assert allowed.sum() == 32257 and allowed[32256] and not allowed[32257:].any()
    def noise(batch):
        return corrupt_uniform(*batch, allowed, times=torch.ones(1, 1),
                               generator=torch.Generator().manual_seed(17)).tokens
    assert torch.equal(noise(left), noise(right))
    assert not torch.equal(left.tokens, right.tokens)


@pytest.mark.parametrize("field,text", [
    ("memory", "<|assistant|>"), ("user", "x<|pad|>"), ("answer", "<|endoftext|>"),
    ("answer", ""), ("answer", "two words"), ("user", "word " * 300),
])
def test_noomo_rejects_extra_roles_or_overflow(tokenizer, field, text):
    from diffusion.sft import chat_batch
    with pytest.raises(ValueError):
        chat_batch([{**rows()[0], field: text}], tokenizer, capacity=2)


def test_noomo_windows_stop_only_at_first_generated_eos(tokenizer):
    from diffusion.sft import grade

    eos = 32256
    seven = tokenizer.encode(" 7").ids[0]
    expected = [seven, eos, eos]
    assert grade(tokenizer, [seven, eos, seven], expected) == {
        "text": "7", "exact": True, "empty": False, "truncated": False,
    }
    early = grade(tokenizer, [eos, seven, eos], expected)
    assert early["empty"] and not early["exact"] and not early["truncated"]
    missing = grade(tokenizer, [seven, seven, seven], expected)
    assert missing["truncated"] and not missing["exact"] and not missing["empty"]
    assert grade(tokenizer, [seven], expected)["truncated"]
    assert not grade(tokenizer, [seven], expected)["exact"]
