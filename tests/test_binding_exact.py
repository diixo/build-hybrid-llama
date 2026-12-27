"""Exact two-target expectation for S06. Real logits and routing for each input."""
import itertools
import math

import pytest
import torch
from torch.nn import functional as F

from diffusion.binding_control import comparison_data
from diffusion.binding_families import build
from diffusion.data import AnswerBatch
from diffusion.sft import noomo_tokenizer
from diffusion.training import weight_digest


def example(indices=None):
    torch.set_num_threads(1)
    tok = noomo_tokenizer()
    model, _ = build("masked", tok, 17)
    batch = comparison_data(tok)[0]["varied"][2].batch
    if indices is not None:
        batch = AnswerBatch(*(v[indices] for v in batch))
    return model, batch


def test_integrated_routing_probabilities_use_truncated_time():
    from diffusion.binding_exact import BRANCHES
    a = 1 / (1 + math.exp(9))
    # Integrate with a three-point Simpson rule. All probabilities are quadratic.
    weights = {}
    for bits in itertools.product((False, True), repeat=2):
        def p(t):
            return math.prod(t if b else 1-t for b in bits)
        weights[bits] = (p(a) + 4*p(.5) + p(1-a)) / 6
    assert len(BRANCHES) == len(weights)
    assert dict(BRANCHES) == pytest.approx(weights, rel=0, abs=1e-15)


def test_exact_backward_matches_four_distinct_inputs_and_partial_microbatch():
    from diffusion.binding_exact import backward_exact
    from diffusion.binding_routing import forward_scores
    from diffusion.binding_schedule import design
    indices = [0, 12, 2, 17, 25, 3, 31]
    model, batch = example(indices)
    original = AnswerBatch(*(v.clone() for v in batch))
    x, valid, _ = batch
    mask_id = model.config.mask_token_id
    cases = [design()[1][2][i] for i in indices]
    paired = [i for i, case in enumerate(cases) if len(case.order) == 2]
    fields = torch.tensor([cases[i].order.index(cases[i].query) for i in paired])
    # Independent mean by target, and E[p(mask)] via Var(t).
    both = .25 + math.tanh(4.5)**2 / 12
    token, field = 0., 0.
    for state in range(4):
        noisy = x.clone()
        selected = [j for j in range(2) if (state >> j) & 1]
        for col in selected:
            noisy[:, 18+col] = mask_id
        logits, scores = forward_scores(model, noisy, valid)
        for col in selected:
            z = logits[:, col]
            target = x[:, 18+col]
            token = token + (z[:, model.allowed_tokens].logsumexp(1)
                             - z.gather(1, target[:, None]).squeeze(1)).sum() / (4*len(x))
        p = both if state in (0, 3) else .5-both
        field = field + p*F.cross_entropy(scores[paired][:, [4, 8]], fields, reduction="sum") / (2*len(x))
    expected = torch.autograd.grad(token+field, tuple(model.parameters()))
    before, rng = weight_digest(model), torch.get_rng_state()
    seen = []
    with model.register_forward_pre_hook(lambda m, args: seen.append(args[0].clone())):
        actual = backward_exact(model, batch)
    assert actual == pytest.approx((token.item(), field.item()), rel=2e-6, abs=1e-7)
    assert len(seen) == 8 and sum(map(len, seen)) == 4*len(x)
    for start, group in [(0, seen[:4]), (4, seen[4:])]:
        for noisy in group:
            clean = x[start:start+4]
            assert torch.equal(noisy[:, :18], clean[:, :18])
            assert ((noisy[:, -2:] == mask_id) | (noisy[:, -2:] == clean[:, -2:])).all()
        code = torch.stack([2*(v[:, -2] == mask_id) + (v[:, -1] == mask_id) for v in group])
        assert torch.equal(code.sort(dim=0).values, torch.arange(4)[:, None].expand_as(code))
    for p, grad in zip(model.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, grad, atol=1e-6, rtol=2e-5)
    assert model.transformer.wte.weight.grad[mask_id].norm() > 0
    assert model.transformer.h[1].attn.c_attn.weight.grad.norm() > 0
    assert torch.equal(rng, torch.get_rng_state()) and weight_digest(model) == before
    for tensor, old in zip(batch, original, strict=True):
        assert torch.equal(tensor, old)


def test_empty_mask_has_field_gradient_only_on_two_fact_rows(monkeypatch):
    from diffusion import binding_exact as exact
    from diffusion import binding_routing as route
    model, batch = example([1, 12, 15])
    # Isolate the clean-input field branch. The vocabulary loss cannot depend on this probe.
    probe = torch.tensor(0., requires_grad=True)
    forward = route.forward_scores

    def inject(model, x, valid):
        logits, scores = forward(model, x, valid)
        if not (x == model.config.mask_token_id).any():
            scores = torch.zeros_like(scores)
            scores[1, 4] = probe
        return logits, scores

    monkeypatch.setattr(route, "forward_scores", inject)
    exact.backward_exact(model, batch)
    assert abs(probe.grad.item()) == pytest.approx((.25+math.tanh(4.5)**2/12) / 12, rel=1e-6)
    model.zero_grad(set_to_none=True)
    _, singles = example([0, 1, 2])
    _, field = exact.backward_exact(model, singles)
    assert field == 0


@pytest.mark.parametrize("bad", ["prefix", "short", "invalid", "mask", "forbidden", "wrong_family"])
def test_invalid_window_cannot_enter_exact_objective(bad):
    from diffusion.binding_exact import backward_exact
    model, batch = example([0, 12])
    if bad == "prefix":
        batch.eligible[:, 1] = True
    if bad == "short":
        batch.eligible[0, -1] = False
    if bad == "invalid":
        batch.valid[0, -2] = False
    if bad == "mask":
        batch.tokens[0, 6] = model.config.mask_token_id
    if bad == "forbidden":
        batch.tokens[0, -2] = model.config.pad_token_id
    if bad == "wrong_family":
        model, _ = build("continuous", noomo_tokenizer(), 17)
    with pytest.raises(ValueError):
        backward_exact(model, batch)
    assert all(p.grad is None for p in model.parameters())


def test_old_training_path_agrees_on_all_parameters_without_advancing_weights_or_rng():
    from tools.verify_exact import compare_block
    model, batch = example()
    original, rng = weight_digest(model), torch.get_rng_state()
    audit = compare_block(model, batch)
    assert audit["parameters"] == sum(p.numel() for p in model.parameters())
    assert audit["tensors"] == len(list(model.parameters()))
    assert audit["loss"] == pytest.approx(audit["reference"], abs=1e-6, rel=2e-6)
    assert 0 <= audit["max_ratio"] <= 1 and audit["max_abs"] >= 0
    assert audit["calls"] == 36 and audit["token_fp64"] == pytest.approx(audit["token"], rel=2e-6)
    assert weight_digest(model) == original and torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None for p in model.parameters())


def test_audit_rejects_gradient_error_even_with_equal_value(monkeypatch):
    from tools import verify_exact as check
    model, batch = example([0, 15, 17])
    real = check.backward_exact

    def tamper(model, batch):
        result = real(model, batch)
        model.transformer.wte.weight.grad[-1, 0] += .001
        return result

    monkeypatch.setattr(check, "backward_exact", tamper)
    with pytest.raises(AssertionError, match="transformer.wte.weight"):
        check.compare_block(model, batch)


def test_confident_predictions_keep_the_training_path_vocabulary_reduction(monkeypatch):
    from diffusion import binding_routing as route
    from diffusion.binding_exact import backward_exact
    from diffusion.objective import masked_loss
    model, batch = example([0, 12, 17, 31])
    x, valid, eligible = batch
    # With a large logit gap, 2-D and 3-D inputs can give different FP32 CE values.
    targets = x[:, -2:]
    logits = torch.zeros(len(x), 2, len(model.allowed_tokens))
    logits.scatter_(2, targets[..., None], 17.)
    logits.requires_grad_()
    def confident(model, inputs, valid):
        return logits, logits.new_zeros(len(x), 20)
    monkeypatch.setattr(route, "forward_scores", confident)
    # For constant logits, the linear loss at t=1 equals its integrated value.
    expected = masked_loss(logits, targets, eligible[:, -2:], eligible[:, -2:],
                           torch.ones(len(x), 1), model.allowed_tokens)
    want, = torch.autograd.grad(expected, logits)
    actual, _ = backward_exact(model, batch)
    assert expected.item() > 1e-4
    assert actual == pytest.approx(expected.item(), abs=1e-7)
    torch.testing.assert_close(logits.grad, want, atol=1e-7, rtol=1e-5)


def test_roundoff_probe_uses_the_same_logits_and_excludes_forbidden_columns():
    from tools.verify_exact import reduction_probe
    # 32k classes, with two forbidden columns whose huge logits must be ignored.
    x = torch.zeros(3, 2, 32259)
    target = torch.tensor([[0, 1], [1, 2], [2, 3]])
    x.scatter_(2, target[..., None], 17.)
    x[..., -2:] = 100.
    allowed = torch.arange(x.size(-1)) < 32257
    alternate, precise = reduction_probe(x, target, allowed)
    assert precise == pytest.approx(6*math.log1p(32256*math.exp(-17)), abs=1e-12)
    assert math.isfinite(alternate)
    assert torch.equal(x[..., -2:], torch.full_like(x[..., -2:], 100.))


def test_unchanged_mask_sampler_uses_the_reference_time_interval():
    from diffusion.binding_families import paired_draw
    from diffusion.sft import support
    model, batch = example()
    draw, _ = paired_draw(batch, support(noomo_tokenizer()), torch.Generator().manual_seed(23))
    rng = torch.Generator().manual_seed(23)
    t = .5 + math.tanh(4.5)*(torch.rand((len(batch.tokens), 1), generator=rng)-.5)
    torch.testing.assert_close(draw.times, t, atol=1e-7, rtol=0)
    want = (torch.rand(batch.tokens.shape, generator=rng) < draw.times) & batch.eligible
    assert torch.equal(want, draw.hidden)
    assert torch.equal(draw.tokens, batch.tokens.masked_fill(want, model.config.mask_token_id))


def test_saved_audit_covers_every_initialization_and_checkpoint_in_the_original_report():
    from hashlib import sha256
    import json
    from pathlib import Path

    from tools.verify_exact import SOURCE_SHA
    root = Path(__file__).resolve().parents[1] / "docs/experiments"
    raw = (root / "binding-families-v1/report.json").read_bytes().replace(b"\r\n", b"\n")
    # Pin this published snapshot only. Independent reruns can have different FP32 rounding.
    saved = (root / "binding-exact-v1/report.json").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(saved).hexdigest() == "8bb9371c8d5c6e1fdf2009d2c9236d13679cdaa4808539e62fc9c183d4b9ccfc"
    report = json.loads(saved)
    assert report["source_sha256"] == SOURCE_SHA == sha256(raw).hexdigest()
    assert (report["gradient_atol"], report["gradient_rtol"]) == (1e-6, 2e-5)
    expected = {}
    for row in json.loads(raw)["runs"]:
        if row["family"] == "masked":
            seed = row["seed"]
            expected[seed, None] = row["initial_sha256"]
            expected[seed, row["noise_seed"]] = row["weights_sha256"]
    assert len(report["results"]) == len(expected) == 18
    for state in report["results"]:
        assert state["weights_sha256"] == expected.pop((state["seed"], state["noise_seed"]))
        assert len(state["blocks"]) == 6
        for b in state["blocks"]:
            assert (b["tensors"], b["parameters"], b["calls"]) == (20, 2_196_992, 36)
            assert all(math.isfinite(b[k]) and b[k] >= 0 for k in
                       ("token", "field", "reference", "token_fp64", "token_strided", "max_abs"))
            assert b["loss"] == b["token"] + b["field"]
            assert math.isclose(b["loss"], b["reference"], abs_tol=1e-6, rel_tol=2e-6)
            assert 0 <= b["max_ratio"] <= 1
    assert not expected
