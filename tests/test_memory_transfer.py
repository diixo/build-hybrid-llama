"""Frozen toy8 transfer probes. The original training corpus never changes."""
import pytest
import torch

from diffusion.sft import noomo_tokenizer, toy_groups


def test_transfer_conditions_change_one_factor_and_preserve_batch_slots():
    from diffusion.memory_transfer import build_cases, protocol

    tokenizer = noomo_tokenizer()
    spec, _ = protocol()
    cases = build_cases(tokenizer, spec)
    original, rows = cases["original"]
    base, json_group = toy_groups(tokenizer)
    torch.testing.assert_close(original.batch, base.batch, rtol=0, atol=0)
    seen = set(base.batch.tokens.flatten().tolist() + json_group.batch.tokens.flatten().tolist())
    assert len(cases) == 5 and original.ids == base.ids
    novel = []
    for name, (group, inputs) in cases.items():
        assert group.ids == original.ids and group.capacity == 2
        assert group.batch.tokens.shape == original.batch.tokens.shape
        assert torch.equal(group.batch.tokens[4:], original.batch.tokens[4:])
        for i, key in enumerate(group.ids[:4]):
            a, b = rows[key], inputs[key]
            if name.startswith("values_"):
                assert a["user"] == b["user"] and a["answer"] != b["answer"]
                assert a["memory"].replace(a["answer"], b["answer"]) == b["memory"]
                answer = tokenizer.encode(" " + b["answer"], add_special_tokens=False).ids
                assert len(answer) == 1 and answer[0] not in seen
                assert group.batch.tokens[i, -2:].tolist() == answer + [32256]
                novel.extend(answer)
            elif name != "original":
                assert a["user"] != b["user"] and a["memory"] == b["memory"]
                assert a["answer"] == b["answer"]
                delta = group.batch.valid[i].sum() - base.batch.valid[i].sum()
                assert int(delta) == (0 if name == "same_length" else (-2 if i < 2 else -8))
        for i in (0, 2):
            left, right = group.batch.tokens[i:i+2, :-2]
            assert int((left != right).sum()) == 1
    assert len(set(novel)) == len(novel) == 8


def test_transfer_refuses_modified_inputs_and_training_tokens(tmp_path):
    from diffusion.memory_transfer import SPEC, build_cases, protocol

    other = tmp_path / SPEC.name
    other.write_bytes(SPEC.read_bytes().replace(b'"8"', b'"5"'))
    with pytest.raises(ValueError, match="hash"):
        protocol(other)
    spec, _ = protocol()
    spec["cases"][1]["m1"] = ["5", "6"]  # These occur in arithmetic answers.
    with pytest.raises(ValueError, match="unseen"):
        build_cases(noomo_tokenizer(), spec)


def test_transfer_separates_first_tokens_exact_answers_and_changed_ids():
    from diffusion.memory_transfer import changes, summarize

    trial = {
        "first": ["t1", "t3", "t4"], "sample": ["t2", "t3", "t4"],
        "initial_pairs": {"m1": 1, "m2": 2}, "final_pairs": {"m1": 0, "m2": 1},
    }
    summary = summarize([trial, trial])
    assert summary["per_pair"] == 4
    assert summary["initial_pairs"] == {"m1": 2, "m2": 4}
    assert summary["final_pairs"] == {"m1": 0, "m2": 2}
    assert summary["first"] == summary["sample"] == 6
    assert summary["lost"] == {"t1": 2} and summary["gained"] == {"t2": 2}
    earlier = [{"first": {"correct_ids": ["t5", "t8"]}, "sample": {"correct_ids": ["t3", "t5"]}}]
    assert changes(earlier) == {"lost": {"t8": 1}, "gained": {"t3": 1}}


def test_checkpoint_free_installation_does_not_fit_or_create_files(tmp_path, monkeypatch):
    from diffusion import memory_order
    from diffusion.memory_transfer import evaluate

    monkeypatch.setattr(memory_order, "train", lambda *a, **k: pytest.fail("Unexpected training"))
    with pytest.raises(FileNotFoundError):
        evaluate(tmp_path)
    assert not list(tmp_path.iterdir())


def test_original_answers_and_frozen_weights_are_required():
    from copy import deepcopy
    from diffusion.memory_transfer import check_reference, protocol

    _, baseline = protocol()
    run = baseline["runs"][0]
    prior = run["trials"][0]
    trial = deepcopy(prior)
    check_reference(run, run["weights_sha256"], prior, trial, trial["final_probe"])
    with pytest.raises(ValueError, match="weights"):
        check_reference(run, "wrong", prior, trial, trial["final_probe"])
    trial["sample"]["text"]["t1"] = "drift"
    with pytest.raises(ValueError, match="reference"):
        check_reference(run, run["weights_sha256"], prior, trial, trial["final_probe"])
    trial = deepcopy(prior)
    trial["first"]["correct_ids"].remove("t5")
    with pytest.raises(ValueError, match="reference"):
        check_reference(run, run["weights_sha256"], prior, trial, trial["final_probe"])
