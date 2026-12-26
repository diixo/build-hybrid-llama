"""Matched prompt layouts on the local E0 examples."""
import json

import pytest
import torch

from diffusion.sft import noomo_tokenizer, support, toy_groups
from diffusion.tiny import TOY
from diffusion.uniform import corrupt_uniform


@pytest.fixture(scope="module")
def tokenizer():
    return noomo_tokenizer()


def test_order_moves_only_memory_and_leaves_targets_and_draws_unchanged(tokenizer):
    rows = {r["id"]: r for r in map(json.loads, TOY.read_text(encoding="utf-8").splitlines())}
    default = toy_groups(tokenizer)
    before = toy_groups(tokenizer, memory_order="memory_first")
    after = toy_groups(tokenizer, memory_order="user_first")
    for base, left, right in zip(default, before, after, strict=True):
        assert left.ids == right.ids and left.capacity == right.capacity
        torch.testing.assert_close(base.batch, left.batch, rtol=0, atol=0)
        a, b = left.batch, right.batch
        assert torch.equal(a.eligible, b.eligible) and torch.equal(a.valid, b.valid)
        assert torch.equal(a.tokens[a.eligible], b.tokens[b.eligible])
        for i, key in enumerate(right.ids):
            row = rows[key]
            prefix = b.tokens[i][b.valid[i] & ~b.eligible[i]]
            prompt = "<|endoftext|><|user|> " + row["user"]
            if row["memory"]:
                prompt += "<|memory|> " + row["memory"]
                assert not torch.equal(a.tokens[i], b.tokens[i])
            else:
                assert torch.equal(a.tokens[i], b.tokens[i])
            assert tokenizer.decode(prefix.tolist(), skip_special_tokens=False) == prompt + "<|assistant|>"
        def draw(batch):
            return corrupt_uniform(*batch, support(tokenizer), generator=torch.Generator().manual_seed(17))
        x, y = draw(a), draw(b)
        assert torch.equal(x.tokens[a.eligible], y.tokens[b.eligible])
        assert torch.equal(x.times, y.times)
    with pytest.raises(ValueError):
        toy_groups(tokenizer, memory_order="other")


def test_paired_trials_preserve_baseline_and_intervene_on_the_same_weights(tokenizer):
    from diffusion.diagnose import probe, weight_digest
    from diffusion.memory_order import paired_trial
    from modeling_diffusion import UniformDiffusionTransformer

    inputs = {k: toy_groups(tokenizer, memory_order=k) for k in ("memory_first", "user_first")}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = UniformDiffusionTransformer(
            n_layer=1, n_head=1, n_embd=8, block_size=128, vocab_size=32266,
            pad_token_id=32257, eos_token_id=32256, excluded_ids=tuple(range(32258, 32266)),
        ).eval()
    before = weight_digest(model)
    records = []
    handle = model.register_forward_pre_hook(lambda _, args: records.append(args[0].clone()))
    pair = paired_trial(model, tokenizer, inputs, decode_seed=101)
    handle.remove()
    for width, left in enumerate(inputs["memory_first"]):
        right = inputs["user_first"][width]
        calls = [x for x in records if x.shape == left.batch.tokens.shape]
        assert len(calls) == 16
        n = left.capacity
        assert torch.equal(calls[0][:, -n:], calls[8][:, -n:])
        assert torch.equal(calls[0][:, :-n], left.batch.tokens[:, :-n])
        assert torch.equal(calls[8][:, :-n], right.batch.tokens[:, :-n])
    for name in inputs:
        old = probe(model, tokenizer, inputs[name], decode_seed=101)
        assert pair[name]["first"] == old["first"]
        assert pair[name]["sample"] == old["sample"]["8"]
        assert pair[name]["memory_probe"] == old["memory_probe"]
    assert weight_digest(model) == before


def test_prompt_layout_rejects_control_with_same_text_but_different_score(monkeypatch):
    from diffusion import memory_order

    scores = iter((["t5"], []))

    def replay(*args, **kwargs):
        control = {"text": {k: "5" for k in ("t5", "t6", "t7", "t8")},
                   "correct_ids": next(scores)}
        return {"first": control, "sample": control}, []

    monkeypatch.setattr(memory_order, "reference_trial", replay)
    inputs = {"memory_first": [], "user_first": []}
    with pytest.raises(ValueError, match="control t5"):
        memory_order.paired_trial(None, None, inputs, decode_seed=101)


def test_switch_summary_separates_memory_from_arithmetic_and_json():
    from diffusion.memory_order import summarize

    answers = {"exact": 4, "memory": 2, "json_valid": 2, "json_match": 1, "empty": 0,
               "truncated": 1, "correct_ids": ["t1", "t2", "t5", "t8"]}
    result = {"first": answers, "sample": answers, "memory_probe": {
        "m1": {"switches": 2, "margins": [[2., -2.], [1., -1.]]},
        "m2": {"switches": 0, "margins": [[1., 1.], [2., 2.]]},
    }}
    counts = summarize([result, result])
    assert counts["trials"] == 2
    assert counts["switches"] == {"m1": 4, "m2": 0}
    assert counts["pair_trials"] == 8
    assert counts["sample"] == {"exact": 8, "memory": 4, "qa": 2,
                                "json_valid": 4, "json_match": 2, "empty": 0, "truncated": 2}


def test_checkpoint_replay_skips_training_and_rejects_wrong_layout_or_budget(tmp_path, monkeypatch):
    from diffusion import memory_order as experiment

    def run(**opts):
        return experiment.compare_orders(tmp_path, seeds=[17], decode_seeds=[101], **opts)

    with pytest.raises(FileNotFoundError):
        run(steps=1)
    assert not list(tmp_path.iterdir())
    trained = run(steps=1, train_missing=True)
    assert len(trained["runs"]) == 2 and len(trained["summary"]) == 4
    assert {r["training_order"] for r in trained["runs"]} == {"user_first", "memory_first"}
    a, b = trained["runs"]
    assert a["initial_sha256"] == b["initial_sha256"]
    assert a["weights_sha256"] != b["weights_sha256"]
    assert a["changed_tokens"] == b["changed_tokens"]
    assert a["weights_sha256"] != a["initial_sha256"]
    monkeypatch.setattr(experiment, "train", lambda *a, **k: pytest.fail("Unexpected retraining"))
    assert run(steps=1, train_missing=True) == trained == run(steps=1)
    with pytest.raises(ValueError, match="step"):
        run(steps=2)
    a_path, b_path = tmp_path / "memory_first-17.pt", tmp_path / "user_first-17.pt"
    b_path.write_bytes(a_path.read_bytes())
    with pytest.raises(ValueError, match="settings"):
        run(steps=1, train_missing=True)
    with pytest.raises(ValueError):
        experiment.compare_orders(tmp_path, seeds=[17, 17])
