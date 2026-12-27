"""Separate the initialization row from the corruption column (ADR-0023)."""
import pytest
import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_schedule import fit
from diffusion.sft import noomo_tokenizer, support
from diffusion.uniform import corrupt_uniform


def test_crossed_inputs_replay_the_column_and_keep_the_row(tmp_path):
    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]

    def train(seed, weight=0, **kwargs):
        return fit(tok, blocks, "varied", seed=seed, loss="ce", directory=tmp_path, steps=2,
                   train_missing=True, route_weight=weight, **kwargs)[1]

    row, column = train(17), train(23)
    # Zero selects its own corruption stream too.
    assert train(17, noise_seed=0)["inputs_sha256"] != row["inputs_sha256"]
    assert train(17, noise_seed=17) == row
    assert "noise_seed" not in torch.load(tmp_path/row["checkpoint"], weights_only=True)["setup"]
    cross = train(17, noise_seed=23)
    route = train(17, 1, noise_seed=23)
    fields = ("initial_sha256", "schedule_sha256", "inputs_sha256", "rng_sha256")
    assert all(cross[k] == route[k] for k in fields)
    assert cross["initial_sha256"] == row["initial_sha256"] != column["initial_sha256"]
    for k in ("inputs_sha256", "rng_sha256"):
        assert cross[k] == column[k] != row[k]
    for k in ("checkpoint", "weights_sha256"):
        assert len({x[k] for x in (row, column, cross, route)}) == 4
    state = torch.load(tmp_path/route["checkpoint"], weights_only=True)
    assert (state["setup"]["seed"], state["setup"]["noise_seed"]) == (17, 23)
    rng = torch.Generator().manual_seed(23)
    expected = torch.stack([corrupt_uniform(*b.batch, support(tok), generator=rng).tokens
                            for b in blocks[:2]])
    assert torch.equal(expected, state["train_inputs"])
    assert torch.equal(rng.get_state(), state["rng"])
    assert train(17, 1, noise_seed=23) == route


def test_crossed_checkpoint_rejects_wrong_noise_even_with_correct_metadata(tmp_path):
    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]
    opts = dict(seed=42, loss="ce", directory=tmp_path, steps=1)
    path = tmp_path/fit(tok, blocks, "varied", **opts, noise_seed=17, train_missing=True)[1]["checkpoint"]
    state = torch.load(path, weights_only=True)
    for key, message in [("setup", "schedule"), ("train_inputs", "training inputs"), ("rng", "RNG")]:
        bad = dict(state)
        bad[key] = dict(state[key], noise_seed=42) if key == "setup" else state[key].clone().zero_()
        torch.save(bad, path)
        with pytest.raises(ValueError, match=message):
            fit(tok, blocks, "varied", noise_seed=17, **opts)


def test_noise_override_is_limited_to_the_varied_ce_design(tmp_path):
    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]
    for loss, arm, noise, choice in [
            ("gptr", "varied", 23, 0), ("gidd", "varied", 23, 0), ("ce", "matched", 23, 0),
            ("ce", "varied", 23, 1), ("ce", "varied", 1.5, 0), ("ce", "varied", True, 0),
            ("ce", "varied", -1, 0)]:
        with pytest.raises(ValueError):
            fit(tok, blocks, arm, seed=17, loss=loss, directory=tmp_path, noise_seed=noise,
                choice_weight=choice)
    with pytest.raises(ValueError):
        fit(tok, blocks[::-1], "varied", seed=17, loss="ce", directory=tmp_path, noise_seed=23)
