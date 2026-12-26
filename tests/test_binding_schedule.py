from collections import Counter
from itertools import combinations

import pytest
import torch

from diffusion.binding import build_rows, contrasts, load_data
from diffusion.sft import noomo_tokenizer


def test_cycle_and_common_holdout_are_balanced():
    from diffusion.binding_schedule import design, manifest

    assert manifest() == {
        "fixed": "dc58ac6e5de8fe3cd7141d160e7afa1d68f28415fe3192956ae1b8b0830b0f23",
        "varied": "810dcd19d3529561cde9f941d6f9853129f2b10f4a40684a73ce1c11fcc3e591",
        "held": "f012f84b90d8834f0c7592fc8322520b859c200529ac2c367d5e5a2ff339666a",
    }

    baseline = build_rows()["train"]
    fixed, varied, held = design()
    assert len(fixed) == len(varied) == 6 and fixed == [baseline] * 6
    assert varied[0] == baseline
    for blocks, partners in [(fixed, 1), (varied, 2)]:
        rows = [r for block in blocks for r in block]
        assert all(len(block) == 36 for block in blocks)
        assert Counter(r.query for r in rows) == Counter({q: 36 for q in "ABCDEF"})
        assert Counter(r.chat()["answer"] for r in rows) == Counter({v: 36 for v in "GHIJKL"})
        assert len(set(rows)) == (36 if partners == 1 else 180)
        for r in rows:
            if len(r.order) == 2:
                a = r.chat()["answer"]
                assert len({s.values[s.order.index(s.query) ^ 1] for s in rows
                            if len(s.order) == 2 and s.query == r.query and s.chat()["answer"] == a}) == partners
    assert len(held) == len(set(held)) == 252
    assert [r.family for r in held] == ["AB", "CD", "EF"] * 84
    assert sum(len(r.order) == 1 for r in held) == 36
    used = {tuple(sorted(r.values)) for block in varied for r in block if len(r.order) == 2}
    assert used == {tuple(p) for p in ("GH", "HI", "IJ", "JK", "KL", "GL")}
    reserved = set(combinations("GHIJKL", 2)) - used
    assert Counter(tuple(sorted(r.values)) for r in held if len(r.order) == 2) == {
        pair: 24 for pair in reserved}
    assert len(contrasts(held)["key"]) == 108
    assert len({(r.order, r.values, r.query) for r in held}) == 252


def test_fixed_schedule_matches_training_and_verifies_the_input_trace(tmp_path):
    from diffusion.binding_schedule import datasets, fit
    from diffusion.binding_training import load_model

    tok = noomo_tokenizer()
    train, evaluation = datasets(tok)
    original = load_data(tok)
    assert list(evaluation) == ["common", "held"]
    assert evaluation["common"][0] == original["train"][0]
    assert torch.equal(train["varied"][0].batch.tokens, original["train"][1].batch.tokens)
    opts = dict(seed=17, steps=2, directory=tmp_path, loss="ce")
    ref, info = load_model(tok, original, train_missing=True, **opts)
    with pytest.raises(FileNotFoundError):
        fit(tok, train["fixed"], "fixed", **opts)
    results = {}
    for arm in train:
        model, saved = fit(tok, train[arm], arm, train_missing=True, **opts)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        assert saved["initial_sha256"] == info["initial_sha256"]
        assert saved["rng_sha256"] == info["rng_sha256"]
        assert (saved["weights_sha256"] == info["weights_sha256"]) == (arm == "fixed")
        results[arm] = saved
    assert results["fixed"]["inputs_sha256"] != results["varied"]["inputs_sha256"]
    assert fit(tok, train["varied"], "varied", **opts)[1] == saved
    with pytest.raises(ValueError, match="schedule"):
        fit(tok, train["fixed"], "varied", **opts)
    path = tmp_path / saved["checkpoint"]
    state = torch.load(path, weights_only=True)
    state["train_inputs"][1, 0, -2] += 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="inputs"):
        fit(tok, train["varied"], "varied", **opts)
