"""A matched CPU run must never train on the development probes."""
import pytest
import torch


def test_only_training_grid_reaches_optimizer_and_replay_is_exact(monkeypatch, tmp_path):
    from diffusion import memory_order
    from diffusion.grid_experiment import compare_grid
    from diffusion.memory_grid import load_grid
    from diffusion.sft import noomo_tokenizer

    data, _ = load_grid(noomo_tokenizer())
    expected = data["train"][0]
    fit = memory_order.train
    calls = []

    def record(model, groups, *args, **kwargs):
        assert len(groups) == 1 and groups[0].ids == expected.ids
        torch.testing.assert_close(groups[0].batch, expected.batch, rtol=0, atol=0)
        calls.append(kwargs["uniform_loss"])
        return fit(model, groups, *args, **kwargs)

    monkeypatch.setattr(memory_order, "train", record)
    options = dict(steps=1, seeds=[17], decode_seeds=[101])
    with pytest.raises(FileNotFoundError):
        compare_grid(tmp_path, **options)
    result = compare_grid(tmp_path, train_missing=True, **options)
    assert calls == ["gidd", "ce"]
    left, right = result["runs"]
    assert left["weights_sha256"] != right["weights_sha256"]
    for key in ("initial_sha256", "changed_tokens", "rng_sha256"):
        assert left[key] == right[key]
    for run in result["runs"]:
        scores = run["summary"]
        assert scores == result["summary"][run["uniform_loss"]]
        assert set(scores) == set(data)
        for split, score in scores.items():
            assert score["denominator"] == len(data[split][1])
            assert score["first"] - score["lost"] + score["gained"] == score["sample"]
    assert compare_grid(tmp_path, **options) == result
    assert calls == ["gidd", "ce"]
    path = tmp_path / right["checkpoint"]
    state = torch.load(path, weights_only=True)
    assert state["initial_sha256"] == right["initial_sha256"]
    torch.save({**state, "initial_sha256": "0" * 64}, path)
    with pytest.raises(ValueError, match="initial"):
        compare_grid(tmp_path, **options)
    state["changed"] += 1
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="training"):
        compare_grid(tmp_path, **options)


def test_grid_scores_both_slots_with_eos_and_counts_transitions():
    from diffusion.grid_experiment import score_trial

    rows = {"a": {"group": "pair"}, "b": {"group": "pair"}}

    def prediction(correct):
        return {"correct_ids": correct, "text": {"a": "2", "b": "5"},
                "empty": 0, "truncated": 2 - len(correct)}

    trial = {"memory_probe": {"pair": {"switches": 2}},
             "first": prediction(["a"]), "sample": prediction(["b"])}
    swapped = {"sample": prediction(["a", "b"])}
    scores = score_trial(trial, swapped, rows, [("a", "b")])
    assert scores == dict(denominator=2, initial_pairs=2, final_pairs=1, first=1, sample=1,
                          lost=1, gained=1, empty=0, truncated=1)
    swapped["sample"] = prediction(["b"])
    assert score_trial(trial, swapped, rows, [("a", "b")])["final_pairs"] == 0
