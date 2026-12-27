"""Fixed, CPU-only pilot. Check the parameter partition and update independently."""
import copy
import math

import pytest
import torch


def setup_model():
    from diffusion.real import _build
    from diffusion.sft import noomo_tokenizer, support
    torch.set_num_threads(1)
    tokenizer = noomo_tokenizer()
    return _build("uniform_diffusion", tokenizer, support(tokenizer), 17)


def oracle(x):
    z = x.double()/(x.double().norm()+1e-7)
    for _ in range(5):
        # Right Gram also works for tall matrices. Independent ordering and precision.
        gram = z.T @ z
        z = 3.4445*z - 4.775*z@gram + 2.0315*z@gram@gram
    return 0.2*math.sqrt(max(x.shape))*z


def test_muon_update_polynomial_scale_and_orientation():
    from diffusion.binding_muon import direction
    x = torch.tensor([[1., 0.], [2., 3.], [-3., 2.]])
    for a in (x, x.T, torch.zeros_like(x)):
        assert torch.allclose(direction(a).double(), oracle(a), rtol=3e-5, atol=1e-6)


def test_muon_partition_tied_matrix_and_two_steps_of_split_nesterov():
    from diffusion.binding_muon import Hybrid
    model = setup_model()
    opt = Hybrid(model)
    embed = model.transformer.wte.weight
    assert embed is model.lm_head.weight
    assert len(opt.matrices) == 10 and sum(opt.matrices.values()) == 14
    adam = [p for group in opt.adam.param_groups for p in group["params"]]
    assert {id(p) for p in adam} == {id(p) for p in model.parameters() if p is embed or p.ndim == 1}
    assert len(set(map(id, adam + list(opt.matrices)))) == len(adam)+10 == len(list(model.parameters()))
    weight = model.transformer.h[1].attn.c_attn.weight
    assert opt.matrices[weight] == 3
    exp = weight.detach().double()
    buffer = torch.zeros_like(exp)
    ln = model.transformer.ln_f.weight
    old_ln = ln.detach().clone().requires_grad_()
    control = torch.optim.AdamW([old_ln], lr=.001, weight_decay=0.)
    rng = torch.Generator().manual_seed(14)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        assert all(p.grad is None for p in model.parameters())
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        weight.grad.normal_(generator=rng)
        ln.grad.normal_(generator=rng)
        old_ln.grad = ln.grad.clone()
        control.step()
        grad = weight.grad.double()
        buffer = .95*buffer + .05*grad
        h = .05*grad + .95*buffer
        exp -= .001*torch.cat([oracle(z) for z in h.chunk(3)])
        opt.step()
        assert torch.equal(ln, old_ln)
        assert torch.equal(grad, weight.grad.double())
        assert (weight.double()-exp).abs().max() < 2e-7
    model.lm_head.weight = torch.nn.Parameter(embed.detach().clone())
    with pytest.raises(ValueError):
        Hybrid(model)


def test_hybrid_cannot_reuse_adam_checkpoint_or_other_designs(tmp_path):
    from diffusion.binding_control import comparison_data
    from diffusion.binding_schedule import fit
    from diffusion.sft import noomo_tokenizer
    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]
    kwargs = dict(seed=23, noise_seed=17, loss="ce", route_weight=1,
                  steps=2, directory=tmp_path, train_missing=True)
    adam = fit(tok, blocks, "varied", **kwargs)[1]
    alt = fit(tok, blocks, "varied", **kwargs, muon=True)[1]
    for key in adam:
        assert (alt[key] != adam[key]) == (key in ("checkpoint", "weights_sha256"))
    assert fit(tok, blocks, "varied", **kwargs, muon=True)[1] == alt
    for bad in [dict(route_weight=0), dict(learning_rate=.0003), dict(loss="gidd")]:
        with pytest.raises(ValueError):
            fit(tok, blocks, "varied", muon=True, **{**kwargs, **bad})
    (tmp_path/alt["checkpoint"]).write_bytes((tmp_path/adam["checkpoint"]).read_bytes())
    with pytest.raises(ValueError, match="schedule"):
        fit(tok, blocks, "varied", **kwargs, muon=True)


def test_optimizers_are_paired_with_ce_and_adam_and_honor_single_losses():
    from tools.compare_muon import analyze
    from tools.trace_routing import archive
    rows = [copy.deepcopy(old) for old, _ in archive().values()]
    for row in rows:
        for s in row["summary"].values():
            s["counts"]["four"] += 1
    out = analyze(rows)
    assert out["strict"] and out["vs_ce"]["adamw"] == {"primary": 2, "magnitude": 2}
    assert out["vs_ce"]["hybrid"]["magnitude"] == 2
    assert all(d["held"]["four"] == 1 for d in out["deltas"])
    rows[-1]["summary"]["common"]["counts"]["single"] -= 1
    assert not analyze(rows)["strict"]
    for bad in (rows[:-1], rows + rows[:1], rows[1:] + rows[-1:]):
        with pytest.raises(ValueError):
            analyze(bad)


def test_comparison_rejects_a_mislabeled_adam_model_and_changed_inputs(monkeypatch):
    from tools import compare_muon as tool
    old = tool.archive()[(23, 42)][0]
    _, traces = tool.reference()
    info = {k: v for k, v in old.items() if k.endswith("sha256") or k == "checkpoint"}
    info["weights_sha256"] = "new"

    def load(tok, blocks, arm, **opts):
        assert arm == "varied" and opts["seed"] == 23 and opts["noise_seed"] == 42
        assert opts["muon"] is True and opts["loss"] == "ce" and opts["route_weight"] == 1
        assert opts["directory"] == tool.DIRECTORY and opts["train_missing"]
        return "new", info

    def measure(model, allowed, evaluation, method, seed):
        assert (model, method, seed) == ("new", "ce_route", 23)
        return old["summary"], traces[method, seed]

    monkeypatch.setattr(tool, "fit", load)
    monkeypatch.setattr(tool, "measure", measure)
    monkeypatch.setattr(tool, "weight_digest", str)
    with pytest.raises(ValueError, match="hybrid"):
        tool.compare((23, 42))
    info["checkpoint"] = "varied-ce-route-23-noise-42-muon-v1.pt"
    row, samples = tool.compare((23, 42))
    assert row["weights_sha256"] == "new" and row["noise_seed"] == 42
    assert samples == [dict(t, noise_seed=42) for t in traces["ce_route", 23]]
    info["inputs_sha256"] = "wrong"
    with pytest.raises(ValueError, match="inputs_sha256"):
        tool.compare((23, 42))
