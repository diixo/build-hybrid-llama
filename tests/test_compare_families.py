"""Checks for the paired 996-update verdict and masked single-window identities."""
import torch
import pytest


def test_mask_law_from_independent_enumeration():
    from tools.compare_families import exact_window
    p = torch.tensor([[.6, .5, .3, .9], [.1, .9, .4, .2]], dtype=torch.float64)
    for n in (1, 2, 8):
        first, eos, after_eos, after_first = p.T
        expected = sum(first*eos if i == j else first*after_first if i < j else eos*after_eos
                       for i in range(n) for j in range(n)) / (n*n)
        torch.testing.assert_close(exact_window(p, n), expected)
    for bad in (-.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            exact_window(torch.full((2, 4), bad), 8)


def test_mask_probability_controls_use_only_legal_visible_positions():
    from tools.compare_families import probabilities
    from diffusion.binding_families import build
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer
    tok = noomo_tokenizer()
    model = build("masked", tok, 17)[0].eval()
    group = comparison_data(tok)[1]["held"][1]
    calls = []
    with model.register_forward_pre_hook(lambda m, args: calls.append(args[0].clone())):
        x = group.batch.tokens[-3:]
        v = group.batch.valid[-3:]
        p = probabilities(model, x, v)
    assert len(calls) == 3 and p.shape == (3, 4)
    assert (calls[0][:, -2:] == model.config.mask_token_id).all()
    assert torch.equal(calls[1][:, -2], calls[0][:, -2])
    assert torch.equal(calls[1][:, -1], x[:, -1])
    assert torch.equal(calls[2][:, -1], calls[0][:, -1])
    assert torch.equal(calls[2][:, -2], x[:, -2])
    for i, (j, position) in enumerate([(0, -2), (0, -1), (1, -2), (2, -1)]):
        with torch.no_grad():
            z = model(calls[j], v).logits[:, position].double().masked_fill(~model.allowed_tokens, -torch.inf)
        torch.testing.assert_close(p[:, i], z.softmax(-1)[torch.arange(3), x[:, position]],
                                   atol=1e-8, rtol=1e-5)


def test_registered_grid_and_extras_have_distinct_denominators():
    from tools.compare_families import verdict, ALL, AR
    def counts(k, n):
        return {"four": k, "four_n": n}
    runs = []
    for name in ("uniform", "masked", "gptr", "continuous"):
        for i, (s, noise) in enumerate(AR if name == "gptr" else ALL):
            final = (counts(49 if i < 2 else 48, 54) if name == "gptr"
                     else counts(244 if i < 6 or i >= 9 else 243, 270))
            runs.append(dict(family=name, seed=s, noise_seed=noise,
                             held=dict(final=final)))
    a = verdict(runs)
    assert a["masked"]["grid"]["passed"] == 6 and not a["masked"]["grid"]["goal"]
    assert a["masked"]["extra"]["passed"] == 3 and a["masked"]["extra"]["goal"] is None
    assert a["gptr"]["grid"]["passed"] == 2 and a["gptr"]["grid"]["goal"] is None
    assert a["gptr"]["grid"]["total"] == 146
    runs[12+6]["held"]["final"]["four"] = 244
    assert verdict(runs)["masked"]["grid"]["goal"]
    for bad in (runs[:-1], runs[:-1]+runs[:1]):
        with pytest.raises(ValueError):
            verdict(bad)
    runs[24]["held"]["final"]["four_n"] = 270
    with pytest.raises(ValueError):
        verdict(runs)


def test_frozen_training_metadata_cannot_silently_change():
    from tools.compare_families import check_info
    from tools.trace_decoding import archive

    runs, _ = archive()
    r = runs[17, 23]["final"]
    info = dict(family="masked", seed=17, noise_seed=23, updates=996, rows=996*36,
                route_weight=1, common_sha256=r["initial_sha256"], schedule_sha256=r["schedule_sha256"],
                optimizer="AdamW", learning_rate=.001, objective="masked_ce",
                uniform_inputs_sha256=r["inputs_sha256"], rng_sha256=r["rng_sha256"],
                mask_id=32266, microbatch=4, masked_letters=18000, masked_eos=17990,
                empty_rows=11791, max_active_weight=150.49)
    check_info(info, "masked", (17, 23), runs)
    for bad in [dict(microbatch=8), dict(mask_id=32256), dict(empty_rows=-1), dict(masked_letters=-1),
                dict(masked_eos=35000), dict(max_active_weight=float("inf")), dict(max_active_weight=.42),
                dict(rng_sha256="wrong"), dict(updates=498), dict(rows=35*996)]:
        with pytest.raises(ValueError):
            check_info({**info, **bad}, "masked", (17, 23), runs)
    bad = dict(info, family="continuous", objective="ce", normal_seed=23)
    with pytest.raises(ValueError):
        check_info(bad, "continuous", (17, 23), runs)
