"""Paired successes require two correct windows under the same draws."""
from types import SimpleNamespace

import pytest
import torch

from diffusion.binding import build_rows, contrasts
from diffusion.uniform import sample_uniform


def test_exact_pairs_eos_and_conditioning_on_copy():
    from diffusion.binding_experiment import score

    rows = build_rows()["combinations"]
    expected = [[ord(r.chat()["answer"]), 1] for r in rows]
    clean = score(rows, expected, expected, expected)
    assert clean["single_final"] == clean["single_n"] == 24
    assert clean["double_final"] == clean["double_n"] == 96
    assert clean["copy_final"] == clean["copy_n"] == 12
    for key in ("key", "target", "distractor", "order", "key_given_copy"):
        assert clean[key + "_final"] == clean[key + "_n"] == 48
    edges = contrasts(rows)
    i, j = edges["distractor"][0]
    bad = expected.copy()
    bad[i] = bad[j] = [expected[i][0], 2]  # Right symbol, missing EOS.
    damaged = score(rows, expected, expected, bad)
    assert damaged["distractor_final"] == 47 and damaged["distractor_same_wrong"] == 1
    for key in ("key", "order", "target", "key_given_copy"):
        assert damaged[key + "_final"] == 46
    assert damaged["double_lost"] == 2 and damaged["double_gained"] == 0
    assert score(rows, expected, bad, expected)["double_gained"] == 2
    bad = [[0, 0] if len(r.order) == 1 else value for r, value in zip(rows, expected)]
    missing = score(rows, expected, expected, bad)
    assert missing["key_final"] == 48
    assert missing["key_given_copy_n"] == missing["key_given_copy_final"] == 0
    assert missing["copy_final"] == 0 and missing["copy_first"] == 12
    # A single failed copy excludes four contexts, even if the partner copied correctly.
    one = expected.copy()
    one[0] = [expected[0][0], 2]
    partial = score(rows, expected, expected, one)
    assert partial["copy_final"] == 11 and partial["key_final"] == 48
    assert partial["key_given_copy_final"] == partial["key_given_copy_n"] == 44
    k = next(i for i, r in enumerate(rows) if len(r.order) == 2
             and r.query == rows[0].query and expected[i] == expected[0])
    one[k] = [0, 0]
    partial = score(rows, expected, expected, one)
    assert partial["key_final"] == 47 and partial["key_given_copy_final"] == 44


def test_decode_has_only_prefix_and_uses_the_same_stream_as_uniform():
    from diffusion.binding_experiment import decode

    class Fake:
        config = SimpleNamespace(block_size=16)
        allowed_tokens = torch.tensor([False, True, True, True, True, True])

        def __init__(self):
            self.observed = []

        def __call__(self, x, attention_mask, *, logits_to_keep=0):
            self.observed.append((x.clone(), attention_mask.clone()))
            logits = torch.nn.functional.one_hot(x, 6).float() * 2
            logits[:, :, 0] = 100
            return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    model = Fake()
    prefix = torch.tensor([[1, 2], [1, 3], [1, 4], [0, 5], [0, 1], [0, 2]])
    mask = prefix.ne(0)
    actual = decode(model, prefix, mask, seed=101)
    assert len(model.observed) == 16
    start, other = model.observed[0][0], model.observed[8][0]
    assert torch.equal(start[:, -2:], other[:, -2:])
    assert actual["noise"] == start[:, -2:].tolist()
    assert actual["first"] == actual["noise"] * 2
    for offset in (0, 3):
        one = prefix[offset:offset+3]
        valid = mask[offset:offset+3]
        for inputs, attention in model.observed[8*(offset//3):8*(offset//3+1)]:
            assert torch.equal(inputs[:, :-2], one)
            assert torch.equal(attention[:, :-2], valid) and attention[:, -2:].all()
        expected = sample_uniform(Fake(), one, valid, capacity=2, steps=8,
                                  generator=torch.Generator().manual_seed(101))
        assert expected.tolist() == actual["sample"][offset:offset+3]
    with pytest.raises(ValueError):
        decode(model, prefix[:-1], mask[:-1], seed=101)


def test_report_replay_and_training_evidence(monkeypatch, tmp_path):
    from diffusion import binding_experiment as exp
    from diffusion.binding import load_data
    from diffusion.sft import noomo_tokenizer

    data = load_data(noomo_tokenizer())
    widths = [g.batch.tokens.shape[1] - 2 for rows, g in data.values()]
    calls = []

    def predict(model, prefix, valid, *, seed):
        n = len(prefix)
        assert seed == 101 and prefix.shape[1] == widths[len(calls) % 4]
        calls.append(n)
        return dict(first=[[2, 3]] * n, sample=[[2, 3]] * n, noise=[[4, 5]] * 3)

    monkeypatch.setattr(exp, "decode", predict)
    opts = dict(directory=tmp_path, steps=1, seeds=[17], decode_seeds=[101])
    with pytest.raises(FileNotFoundError):
        exp.compare(**opts)
    report, trials = exp.compare(**opts, train_missing=True)
    assert calls == [36, 120, 120, 120] * 2
    assert (report, trials) == exp.compare(**opts)
    assert len(trials) == 8
    for run in report["runs"]:
        assert run["summary"] == report["summary"][run["loss"]]
        assert run["summary"]["roles"]["distractor_same_wrong"] == 48
        assert "target_n" not in run["summary"]["train"]
    exp.save(tmp_path / "run", report, trials)
    with pytest.raises(FileExistsError):
        exp.save(tmp_path / "run", report, trials)

    original = exp.load_model

    def mismatch(tok, data, loss, **kwargs):
        model, info = original(tok, data, loss, **kwargs)
        if loss == "ce":
            info["inputs_sha256"] = "0" * 64
        return model, info

    monkeypatch.setattr(exp, "load_model", mismatch)
    with pytest.raises(ValueError, match="matched"):
        exp.compare(**opts)
