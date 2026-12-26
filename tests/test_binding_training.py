"""The saved noisy training inputs must match the clean training split and seed."""
import pytest
import torch

from diffusion.binding import load_data
from diffusion.sft import noomo_tokenizer


def test_binding_records_the_actual_train_only_stream_and_rejects_tampering(tmp_path, monkeypatch):
    from diffusion import binding_training as fit

    tok = noomo_tokenizer()
    data = load_data(tok)
    group = data["train"][1]
    original = fit.train
    calls = []

    def record(model, groups, allowed, **kw):
        assert len(groups) == 1 and groups[0] is group
        assert not set(group.ids).intersection(data["novel"][1].ids)
        calls.append(kw["uniform_loss"])
        return original(model, groups, allowed, **kw)

    monkeypatch.setattr(fit, "train", record)
    args = dict(seed=17, steps=2, directory=tmp_path)
    with pytest.raises(FileNotFoundError):
        fit.load_model(tok, data, "ce", **args)
    left, a = fit.load_model(tok, data, "gidd", train_missing=True, **args)
    right, b = fit.load_model(tok, data, "ce", train_missing=True, **args)
    assert not left.training and not right.training
    assert a["weights_sha256"] != b["weights_sha256"]
    for key in ("inputs_sha256", "initial_sha256", "rng_sha256", "novel_draws", "changed_tokens"):
        assert a[key] == b[key]
    path = tmp_path / b["checkpoint"]
    state = torch.load(path, weights_only=True)
    assert state["train_inputs"].shape == (2, *group.batch.tokens.shape)
    assert torch.equal(state["train_inputs"][:, :, :-2],
                       group.batch.tokens[None, :, :-2].expand(2, -1, -1))
    assert int((state["train_inputs"] != group.batch.tokens).sum()) == b["changed_tokens"]
    assert fit.load_model(tok, data, "ce", train_missing=True, **args)[1] == b
    assert calls == ["gidd", "ce"]
    torch.save({**state, "initial_sha256": None}, path)
    with pytest.raises(ValueError, match="initial"):
        fit.load_model(tok, data, "ce", **args)
    state["train_inputs"][1, 2, -1] += 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="inputs"):
        fit.load_model(tok, data, "ce", **args)
