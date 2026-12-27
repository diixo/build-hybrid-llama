"""Duration control in ADR-0027. Small real CPU replay plus fixed protocol checks."""
from hashlib import sha256
from io import BytesIO
import math

import pytest
import torch


def test_continuation_matches_short_control_and_exact_adam_resume(tmp_path, monkeypatch):
    from diffusion import binding_schedule as schedule
    from diffusion.binding_control import comparison_data
    from diffusion.memory_order import MICROBATCH_SIZE
    from diffusion.real import _build
    from diffusion.sft import noomo_tokenizer, support
    from diffusion.training import backward_window, weight_digest

    torch.set_num_threads(1)
    tok = noomo_tokenizer()
    allowed = support(tok)
    blocks = comparison_data(tok)[0]["varied"]
    opts = dict(seed=17, noise_seed=23, loss="ce", route_weight=1,
                train_missing=True, directory=tmp_path)
    reference = schedule.fit(tok, blocks, "varied", steps=6, **opts)[1]
    monkeypatch.setattr(schedule, "STEPS", 6)
    snapshots = []

    def capture(state):
        f = BytesIO()
        torch.save(state, f)
        snapshots.append(f.getvalue())

    _, end = schedule.fit(tok, blocks, "varied", steps=12, **opts, midpoint=capture)
    assert len(snapshots) == 1 and end["checkpoint"] != reference["checkpoint"]
    mid = torch.load(BytesIO(snapshots[0]), map_location="cpu", weights_only=True)
    assert mid["weights"] == reference["weights_sha256"] and mid["setup"]["steps"] == 6
    assert {v["step"].item() for v in mid["optimizer"]["state"].values()} == {6}
    f = BytesIO()
    torch.save(mid["train_inputs"], f)
    assert sha256(f.getvalue()).hexdigest() == reference["inputs_sha256"]
    assert sha256(bytes(mid["rng"].tolist())).hexdigest() == reference["rng_sha256"]
    model = _build("uniform_diffusion", tok, allowed, 17)
    model.load_state_dict(mid["model"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    opt.load_state_dict(mid["optimizer"])
    rng = torch.Generator().set_state(mid["rng"])
    for block in blocks:
        opt.zero_grad(set_to_none=True)
        backward_window(model, [block], allowed, rng, MICROBATCH_SIZE, uniform_loss="ce", route=True)
        opt.step()
    final = torch.load(tmp_path/end["checkpoint"], map_location="cpu", weights_only=True)
    assert final["weights"] == end["weights_sha256"] == weight_digest(model)
    assert torch.equal(rng.get_state(), final["rng"])
    for i, v in opt.state_dict()["state"].items():
        assert all(torch.equal(value, final["optimizer"]["state"][i][k]) for k, value in v.items())
    with pytest.raises(ValueError, match="fresh"):
        schedule.fit(tok, blocks, "varied", steps=12, **opts, midpoint=capture)


def test_extended_budget_requires_explicit_supervised_adamw(tmp_path):
    from diffusion.binding_schedule import fit
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer
    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]
    opts = dict(seed=17, noise_seed=23, loss="ce", route_weight=1, steps=996,
                train_missing=True, midpoint=lambda x: None, directory=tmp_path)
    for change in (dict(route_weight=0), dict(muon=True), dict(learning_rate=.0003),
                   dict(steps=498), dict(steps=997), dict(midpoint=None), dict(noise_seed=None)):
        with pytest.raises(ValueError):
            fit(tok, blocks, "varied", **{**opts, **change})
    assert not list(tmp_path.iterdir())


def test_midpoint_checks_each_hash_and_all_prior_cycles():
    from tools.train_duration import check_prefix, controls, CELLS, NEW, WINDOWS
    assert set(CELLS).isdisjoint(NEW) and NEW == ((59, 73), (83, 97), (109, 127))
    assert WINDOWS == (120, 240, 360, 480, 618, 738, 858, 978)
    ref = controls()
    assert len(ref) == 9
    expected, cycles = ref[17, 42]
    assert len(cycles) == 83
    check_prefix(expected, cycles, ref[17, 42])
    for k in ("weights_sha256", "initial_sha256", "schedule_sha256", "inputs_sha256", "rng_sha256"):
        with pytest.raises(ValueError):
            check_prefix({**expected, k: "wrong"}, cycles, ref[17, 42])
    with pytest.raises(ValueError):
        check_prefix(expected, [{**cycles[0], "grad_k": -1}, *cycles[1:]], ref[17, 42])


def test_key_path_uses_displacement_and_mean_norm_over_full_window():
    from tools.train_duration import window
    cycles = [dict(step=6*i, delta_q=.2, delta_k=.1, grad_k=.3, grad_q=.5, peak=i)
              for i in range(1, 41)]
    z = window(cycles, 240, 3.)
    assert z["ratio"] == pytest.approx(.25) and z["peak"] == 40
    assert z["delta_k"] == pytest.approx(.1) and z["grad_q"] == pytest.approx(.5)
    assert window([{**p, "delta_k": 0} for p in cycles], 240, 0.)["ratio"] is None
    for bad in (cycles[:-1], cycles[::-1], cycles + cycles[-1:]):
        with pytest.raises(ValueError):
            window(bad, 240, 0.)
    for bad in (-.01, 12.1, math.nan):
        with pytest.raises(ValueError):
            window(cycles, 240, bad)
